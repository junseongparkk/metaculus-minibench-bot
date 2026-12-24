#!/usr/bin/env python3
"""Offline unit tests for the zero-cost forecasting bot scaffold.

Pure Python 3 standard library only. No network, no tokens, no external calls.

Run:
    python3 test_bot_scaffold.py

Exits 0 only when every test passes (prints "100% PASS").
"""

from __future__ import annotations

import bisect
import json
import math
import os
import random
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import aggregate as agg  # noqa: E402
import budget_gate as bg  # noqa: E402
import guardrails as gr  # noqa: E402


# ===========================================================================
# 1. Binary guardrail
# ===========================================================================


class TestBinaryGuardrail(unittest.TestCase):
    def test_logit_sigmoid_roundtrip_and_stability(self):
        for p in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
            self.assertAlmostEqual(gr.sigmoid(gr.logit(p)), p, places=9)
        self.assertEqual(gr.sigmoid(0.0), 0.5)
        self.assertEqual(gr.sigmoid(1000.0), 1.0)
        self.assertEqual(gr.sigmoid(-1000.0), 0.0)
        # 0 and 1 are clipped internally, never crash
        self.assertTrue(math.isfinite(gr.logit(0.0)))
        self.assertTrue(math.isfinite(gr.logit(1.0)))

    def test_shrink_only_matches_formula(self):
        for p in (0.1, 0.25, 0.5, 0.75, 0.9):
            out, audit = gr.guard_binary(p)
            expected = gr.sigmoid(gr.LAMBDA_BINARY * gr.logit(p))
            self.assertAlmostEqual(out, expected, places=12)
            self.assertEqual(audit["raw"], p)
            self.assertEqual(audit["lambda"], 0.90)
            self.assertFalse(audit["base_rate_cap"])
            self.assertEqual(audit["final"], out)
        self.assertAlmostEqual(gr.guard_binary(0.5)[0], 0.5, places=12)

    def test_shrinkage_moves_toward_half(self):
        for p in (0.55, 0.6, 0.7, 0.8, 0.9, 0.95):
            out, _ = gr.guard_binary(p)
            self.assertLess(out, p)
            self.assertGreater(out, 0.5)
        for p in (0.45, 0.4, 0.3, 0.2, 0.1, 0.05):
            out, _ = gr.guard_binary(p)
            self.assertGreater(out, p)
            self.assertLess(out, 0.5)

    def test_clamp_never_leaves_003_097(self):
        # 0.99 -> shrunk 0.9843 -> clamped 0.97 ; 0.999 -> clamped 0.97
        self.assertEqual(gr.guard_binary(0.99)[0], 0.97)
        self.assertEqual(gr.guard_binary(0.999)[0], 0.97)
        self.assertEqual(gr.guard_binary(1.0)[0], 0.97)
        self.assertEqual(gr.guard_binary(0.0)[0], 0.03)
        self.assertEqual(gr.guard_binary(0.001)[0], 0.03)
        self.assertEqual(gr.guard_binary(1e-12)[0], 0.03)
        for i in range(0, 1001):
            out, _ = gr.guard_binary(i / 1000.0)
            self.assertGreaterEqual(out, 0.03)
            self.assertLessEqual(out, 0.97)

    def test_base_rate_anchor_cap_upper(self):
        out, audit = gr.guard_binary(0.99, p0=0.5)
        self.assertTrue(audit["base_rate_cap"])
        self.assertAlmostEqual(out, gr.sigmoid(2.5), places=10)
        self.assertAlmostEqual(out, 0.92414182, places=6)

    def test_base_rate_anchor_cap_lower(self):
        out, audit = gr.guard_binary(0.01, p0=0.9)
        self.assertTrue(audit["base_rate_cap"])
        self.assertAlmostEqual(out, gr.sigmoid(gr.logit(0.9) - 2.5), places=10)
        self.assertLess(out, 0.5)

    def test_base_rate_anchor_not_triggered_within_delta(self):
        out, audit = gr.guard_binary(0.6, p0=0.5)
        self.assertFalse(audit["base_rate_cap"])
        self.assertAlmostEqual(out, gr.sigmoid(0.9 * gr.logit(0.6)), places=12)
        # a raw probability within 2.5 logits of p0 escapes the anchor cap
        # (p0c = 0.03 has logit -3.476; raw 0.25 shrinks to logit -0.989 -> dev 2.487)
        out2, audit2 = gr.guard_binary(0.25, p0=0.03)
        self.assertFalse(audit2["base_rate_cap"])
        self.assertAlmostEqual(out2, gr.sigmoid(0.9 * gr.logit(0.25)), places=12)

    def test_base_rate_anchor_invariant_over_grid(self):
        for i in range(0, 101, 4):
            p = i / 100.0
            for p0 in (0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99):
                out, _ = gr.guard_binary(p, p0=p0)
                self.assertGreaterEqual(out, 0.03)
                self.assertLessEqual(out, 0.97)
                p0c = min(max(p0, 0.03), 0.97)
                self.assertLessEqual(
                    abs(gr.logit(out) - gr.logit(p0c)), 2.5 + 1e-9,
                    f"anchor violated for p={p}, p0={p0}, out={out}",
                )

    def test_guard_is_monotone_in_p(self):
        prev = -1.0
        for i in range(0, 201):
            out, _ = gr.guard_binary(i / 200.0, p0=0.5)
            self.assertGreaterEqual(out + 1e-12, prev)
            prev = out

    def test_invalid_inputs_raise(self):
        for bad in (float("nan"), float("inf"), -0.1, 1.1, True, "0.5", None):
            with self.assertRaises(ValueError):
                gr.guard_binary(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gr.guard_binary(0.5, p0=-0.01)
        with self.assertRaises(ValueError):
            gr.guard_binary(0.5, p0=1.2)
        with self.assertRaises(ValueError):
            gr.guard_binary(0.5, lam=0.0)
        with self.assertRaises(ValueError):
            gr.guard_binary(0.5, lam=1.5)
        with self.assertRaises(ValueError):
            gr.guard_binary(0.5, lo=0.5, hi=0.4)
        with self.assertRaises(ValueError):
            gr.guard_binary(0.5, max_dev=-1.0)

    def test_validate_binary(self):
        ok, reasons = gr.validate_binary(0.5)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])
        ok, _ = gr.validate_binary(0.03)
        self.assertTrue(ok)
        ok, _ = gr.validate_binary(0.97)
        self.assertTrue(ok)
        ok, reasons = gr.validate_binary(0.99)
        self.assertFalse(ok)
        self.assertTrue(reasons)
        ok, reasons = gr.validate_binary(0.0299)
        self.assertFalse(ok)
        ok, reasons = gr.validate_binary(float("nan"))
        self.assertFalse(ok)


# ===========================================================================
# 2. Extreme-value log-score asymmetry protection
# ===========================================================================


class TestLogScoreAsymmetryProtection(unittest.TestCase):
    @staticmethod
    def _expected_log_score(q: float, true_p: float) -> float:
        return true_p * math.log(q) + (1.0 - true_p) * math.log(1.0 - q)

    def test_worst_case_log_loss_bounded_by_clamp(self):
        worst_allowed = math.log(0.03)  # -3.5066 for a confidently wrong call
        for raw in (0.9, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9999):
            q, _ = gr.guard_binary(raw)
            self.assertGreaterEqual(math.log(1.0 - q), worst_allowed - 1e-12)
            self.assertGreaterEqual(math.log(q), math.log(0.03) - 1e-12)
        # the unguarded extremes are dramatically worse
        self.assertLess(math.log(0.01), worst_allowed - 0.5)      # 99% wrong
        self.assertLess(math.log(0.001), worst_allowed - 1.0)     # 99.9% wrong
        self.assertLess(math.log(0.0001), worst_allowed - 1.5)    # 99.99% wrong

    def test_asymmetry_gap_in_peer_points(self):
        # 97% wrong costs ln(0.03) = -3.507 ; 99% wrong costs ln(0.01) = -4.605
        gap = math.log(0.03) - math.log(0.01)
        self.assertAlmostEqual(gap, math.log(3.0), places=12)
        self.assertAlmostEqual(100.0 * gap, 109.861, places=2)
        # 97% right earns ln(0.97) = -0.030: the payoff is wildly asymmetric
        self.assertAlmostEqual(math.log(0.97), -0.030459, places=5)
        self.assertGreater(abs(math.log(0.03)) / abs(math.log(0.97)), 100.0)

    def test_expected_log_score_at_true_90_percent(self):
        true_p = 0.90
        expected = self._expected_log_score
        # raw 99% is over-confident: expected score is much worse than 90%
        self.assertLess(expected(0.99, true_p), expected(0.90, true_p) - 0.1)
        # guard on a 99% raw call (p0=0.5) pulls it to ~0.924 and recovers most of the loss
        guarded, _ = gr.guard_binary(0.99, p0=0.5)
        self.assertGreater(expected(guarded, true_p), expected(0.99, true_p) + 0.1)
        # guard barely touches a well-calibrated 90% call
        guarded_90, _ = gr.guard_binary(0.90)
        self.assertGreater(expected(guarded_90, true_p), expected(0.90, true_p) - 0.01)
        # and the guarded 90% still beats an over-confident 97%
        self.assertGreater(expected(guarded_90, true_p), expected(0.97, true_p))

    def test_guard_improves_expected_score_when_overconfident(self):
        expected = self._expected_log_score
        for true_p in (0.6, 0.7, 0.8, 0.9):
            for raw in (0.95, 0.99, 0.999):
                q, _ = gr.guard_binary(raw, p0=0.5)
                self.assertGreater(expected(q, true_p), expected(raw, true_p))

    def test_log_score_table(self):
        # numbers quoted in the architecture doc
        self.assertAlmostEqual(math.log(0.97), -0.030459, places=6)
        self.assertAlmostEqual(math.log(0.03), -3.506558, places=6)
        self.assertAlmostEqual(math.log(0.01), -4.605170, places=6)
        self.assertAlmostEqual(math.log(0.001), -6.907755, places=6)
        self.assertAlmostEqual(math.log(0.90), -0.105361, places=6)
        self.assertAlmostEqual(math.log(0.10), -2.302585, places=6)


# ===========================================================================
# 3. Multiple-choice guardrail
# ===========================================================================


class TestMultipleChoiceGuardrail(unittest.TestCase):
    def test_smoothing_formula(self):
        probs = [0.5, 0.3, 0.2]
        q, audit = gr.guard_mc(probs)
        for p, x in zip(probs, q):
            self.assertAlmostEqual(x, 0.95 * p + 0.05 / 3, places=12)
        self.assertFalse(audit["uniformized"])
        self.assertAlmostEqual(audit["after_smoothing"][0], 0.95 * 0.5 + 0.05 / 3, places=12)

    def test_uniform_stays_uniform(self):
        q, _ = gr.guard_mc([0.25, 0.25, 0.25, 0.25])
        for x in q:
            self.assertAlmostEqual(x, 0.25, places=12)

    def test_extreme_two_option_capped_at_097(self):
        q, _ = gr.guard_mc([1.0, 0.0])
        self.assertAlmostEqual(q[0], 0.97, places=12)
        self.assertAlmostEqual(q[1], 0.03, places=12)
        q2, _ = gr.guard_mc([0.999, 0.001])
        self.assertAlmostEqual(q2[0], 0.97, places=12)
        self.assertAlmostEqual(q2[1], 0.03, places=12)
        q3, _ = gr.guard_mc([0.0, 1.0])
        self.assertAlmostEqual(q3[0], 0.03, places=12)
        self.assertAlmostEqual(q3[1], 0.97, places=12)

    def test_floor_kicks_in_and_renormalizes(self):
        # K=10, one certain option: smoothing gives [0.955, 0.005 x 9];
        # the nine small options are floored to 0.01 each, option 0 absorbs the rest.
        q, _ = gr.guard_mc([1.0] + [0.0] * 9)
        self.assertAlmostEqual(sum(q), 1.0, places=12)
        self.assertAlmostEqual(q[0], 0.91, places=12)
        for x in q[1:]:
            self.assertAlmostEqual(x, 0.01, places=12)

    def test_floor_infeasible_k100_uniformizes(self):
        q, audit = gr.guard_mc([1.0] + [0.0] * 99)
        self.assertTrue(audit["uniformized"])
        self.assertEqual(len(q), 100)
        for x in q:
            self.assertAlmostEqual(x, 0.01, places=12)
        ok, reasons = gr.validate_mc(q)
        self.assertTrue(ok, reasons)

    def test_high_k_floor_and_cap_property(self):
        rng = random.Random(20261228)
        for k in (2, 3, 4, 5, 7, 10, 20, 50, 99, 100):
            for _ in range(30):
                probs = [rng.random() ** 3 for _ in range(k)]
                q, _ = gr.guard_mc(probs)
                self.assertAlmostEqual(sum(q), 1.0, places=9)
                eff_floor = min(0.01, 1.0 / k)
                self.assertGreaterEqual(min(q), eff_floor - 1e-12)
                self.assertLessEqual(max(q), 0.97 + 1e-9)
                ok, reasons = gr.validate_mc(q)
                self.assertTrue(ok, f"k={k}: {reasons}")

    def test_permutation_invariance(self):
        probs = [0.5, 0.3, 0.2]
        order = [2, 0, 1]
        qa, _ = gr.guard_mc(probs)
        qb, _ = gr.guard_mc([probs[i] for i in order])
        for new_i, old_i in enumerate(order):
            self.assertAlmostEqual(qb[new_i], qa[old_i], places=12)

    def test_unnormalized_input_is_normalized(self):
        q, _ = gr.guard_mc([2.0, 2.0])
        self.assertAlmostEqual(q[0], 0.5, places=12)
        self.assertAlmostEqual(q[1], 0.5, places=12)
        q2, _ = gr.guard_mc([2.0, 6.0])  # raw weights normalized to 0.25 / 0.75
        self.assertAlmostEqual(q2[0], 0.95 * 0.25 + 0.05 / 2, places=12)
        self.assertAlmostEqual(q2[1], 0.95 * 0.75 + 0.05 / 2, places=12)

    def test_all_zero_falls_back_to_uniform(self):
        q, audit = gr.guard_mc([0.0, 0.0, 0.0])
        for x in q:
            self.assertAlmostEqual(x, 1.0 / 3.0, places=12)
        self.assertFalse(audit["uniformized"])
        self.assertAlmostEqual(sum(q), 1.0, places=12)

    def test_single_option(self):
        q, _ = gr.guard_mc([1.0])
        self.assertEqual(q, [1.0])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            gr.guard_mc([])
        with self.assertRaises(ValueError):
            gr.guard_mc([0.5, -0.1])
        with self.assertRaises(ValueError):
            gr.guard_mc([0.5, "x"])
        with self.assertRaises(ValueError):
            gr.guard_mc([float("nan"), 0.5])
        with self.assertRaises(ValueError):
            gr.guard_mc([0.5, 0.5], floor=1.5)
        with self.assertRaises(ValueError):
            gr.guard_mc([0.5, 0.5], eps=1.5)
        with self.assertRaises(ValueError):
            gr.guard_mc([0.5, 0.5], hi=0.4)  # hi * K < 1 is infeasible

    def test_validate_mc(self):
        ok, _ = gr.validate_mc([0.5, 0.5])
        self.assertTrue(ok)
        ok, reasons = gr.validate_mc([0.99, 0.01])
        self.assertFalse(ok)
        self.assertTrue(any("above cap" in r for r in reasons))
        ok, reasons = gr.validate_mc([0.02, 0.0, 0.98])
        self.assertFalse(ok)
        ok, reasons = gr.validate_mc([0.5, 0.4])
        self.assertFalse(ok)
        self.assertTrue(any("sum" in r for r in reasons))
        ok, reasons = gr.validate_mc([0.5, float("nan")])
        self.assertFalse(ok)


# ===========================================================================
# 4. Numeric guardrails: widening, CDF monotonicity, max bin <= 0.2
# ===========================================================================


class TestNumericGuardrails(unittest.TestCase):
    def test_widen_about_median(self):
        pairs = [(10, 80.0), (50, 100.0), (90, 120.0)]
        out = gr.widen_percentiles(pairs, w=1.25)
        self.assertEqual(out, [(10.0, 75.0), (50.0, 100.0), (90.0, 125.0)])

    def test_widen_uses_40_60_midpoint(self):
        pairs = [(10, 10.0), (40, 40.0), (60, 60.0), (90, 90.0)]
        out = gr.widen_percentiles(pairs, w=1.25)
        self.assertEqual(dict(out), {10.0: 0.0, 40.0: 37.5, 60.0: 62.5, 90.0: 100.0})

    def test_widen_fallback_median(self):
        out = gr.widen_percentiles([(10, 1.0), (90, 5.0)], w=1.25)
        # sorted values [1, 5] -> index 1 -> median 5.0
        self.assertEqual(dict(out), {10.0: 0.0, 90.0: 5.0})

    def test_widen_clips_to_bounds(self):
        out = gr.widen_percentiles(
            [(10, 5.0), (50, 50.0), (90, 95.0)], w=1.25, lower=0.0, upper=100.0
        )
        self.assertEqual(dict(out), {10.0: 0.0, 50.0: 50.0, 90.0: 100.0})

    def test_widen_monotonic_repair(self):
        out = gr.widen_percentiles([(10, 5.0), (50, 5.0), (90, 4.0)])
        self.assertEqual([v for _, v in out], [5.0, 5.0, 5.0])
        out2 = gr.widen_percentiles([(90, 120.0), (10, 80.0), (50, 100.0)])
        self.assertEqual([p for p, _ in out2], [10.0, 50.0, 90.0])

    def test_widen_validation(self):
        with self.assertRaises(ValueError):
            gr.widen_percentiles([])
        with self.assertRaises(ValueError):
            gr.widen_percentiles([(10, float("nan")), (50, 1.0)])
        with self.assertRaises(ValueError):
            gr.widen_percentiles([(10, 1.0), (50, 2.0)], w=0.0)
        with self.assertRaises(ValueError):
            gr.widen_percentiles([(10, 1.0), (10, 2.0)])
        with self.assertRaises(ValueError):
            gr.widen_percentiles([(0, 1.0), (50, 2.0)])
        with self.assertRaises(ValueError):
            gr.widen_percentiles([(50, 1.0)], lower=10.0, upper=5.0)

    def test_cdf_grid_shape_monotone_and_anchors(self):
        pairs = [(10, 20.0), (50, 50.0), (90, 80.0)]
        cdf = gr.cdf_from_percentiles(pairs, 0.0, 100.0, n_bins=200, tail_mass=0.01)
        self.assertEqual(len(cdf), 201)
        self.assertAlmostEqual(cdf[0], 0.01, places=12)
        self.assertAlmostEqual(cdf[-1], 0.99, places=12)
        for i in range(200):
            self.assertLessEqual(cdf[i], cdf[i + 1] + 1e-12)
        self.assertAlmostEqual(cdf[40], 0.10, places=9)   # x = 20, P10 anchor
        self.assertAlmostEqual(cdf[100], 0.50, places=9)  # x = 50, P50 anchor
        self.assertAlmostEqual(cdf[160], 0.90, places=9)  # x = 80, P90 anchor

    def test_cdf_clips_values_to_bounds(self):
        pairs = [(10, -20.0), (50, 50.0), (90, 130.0)]
        cdf = gr.cdf_from_percentiles(pairs, 0.0, 100.0, n_bins=200, tail_mass=0.01)
        self.assertGreaterEqual(cdf[0], 0.01 - 1e-12)
        self.assertLessEqual(cdf[-1], 0.99 + 1e-12)
        self.assertAlmostEqual(cdf[-1], 0.99, places=12)
        for i in range(200):
            self.assertLessEqual(cdf[i], cdf[i + 1] + 1e-12)

    def test_cdf_steep_cluster_exceeds_cap_then_standardizes(self):
        pairs = [(10, 49.9), (50, 50.0), (90, 50.1)]
        raw = gr.cdf_from_percentiles(pairs, 0.0, 100.0, n_bins=200, tail_mass=0.01)
        raw_max = max(raw[i + 1] - raw[i] for i in range(200))
        self.assertGreater(raw_max, 0.2)
        std = gr.standardize_cdf(raw, max_step=0.20)
        self.assertEqual(len(std), 201)
        self.assertAlmostEqual(std[0], 0.01, places=12)
        self.assertAlmostEqual(std[-1], 0.99, places=12)
        self.assertLessEqual(max(std[i + 1] - std[i] for i in range(200)), 0.2 + 1e-9)
        for i in range(200):
            self.assertLessEqual(std[i], std[i + 1] + 1e-12)
        self.assertAlmostEqual(sum(std[i + 1] - std[i] for i in range(200)), 0.98, places=9)
        ok, reasons = gr.validate_numeric(std, max_step=0.20, tail_mass=0.01)
        self.assertTrue(ok, reasons)

    def test_standardize_preserves_endpoints_and_mass(self):
        cdf = [0.01, 0.01, 0.90, 0.99]
        std = gr.standardize_cdf(cdf, max_step=0.5)
        self.assertAlmostEqual(std[0], 0.01, places=12)
        self.assertAlmostEqual(std[-1], 0.99, places=12)
        self.assertLessEqual(max(std[i + 1] - std[i] for i in range(3)), 0.5 + 1e-9)
        self.assertAlmostEqual(sum(std[i + 1] - std[i] for i in range(3)), 0.98, places=12)
        self.assertEqual(std, [0.01, 0.40, 0.90, 0.99])

    def test_standardize_monotone_inside_is_noop(self):
        cdf = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        std = gr.standardize_cdf(cdf, max_step=0.2)
        for a, b in zip(cdf, std):
            self.assertAlmostEqual(a, b, places=12)

    def test_standardize_infeasible_and_invalid(self):
        with self.assertRaises(gr.GuardrailError):
            gr.standardize_cdf([0.0, 1.0], max_step=0.2)  # 1 bin cannot hold 1.0
        with self.assertRaises(gr.GuardrailError):
            gr.standardize_cdf([0.5, 0.4, 0.6])  # non-monotone
        with self.assertRaises(gr.GuardrailError):
            gr.standardize_cdf([0.0, 0.5, 1.5])  # out of [0, 1]
        with self.assertRaises(ValueError):
            gr.standardize_cdf([0.0, 1.0], max_step=0.0)
        with self.assertRaises(ValueError):
            gr.standardize_cdf([0.0])
        out = gr.standardize_cdf([0.0, 1.0], max_step=1.0)
        self.assertEqual(out, [0.0, 1.0])

    def test_guard_numeric_pipeline_widening_and_validation(self):
        pairs = [(10, 45.0), (50, 50.0), (90, 55.0)]
        res = gr.guard_numeric(pairs, 0.0, 100.0)
        self.assertEqual(len(res["cdf"]), 201)
        widened = {int(p): v for p, v in res["percentiles"]}
        self.assertAlmostEqual(widened[10], 43.75, places=9)
        self.assertAlmostEqual(widened[50], 50.0, places=9)
        self.assertAlmostEqual(widened[90], 56.25, places=9)
        ok, reasons = gr.validate_numeric(res["cdf"], max_step=0.20, tail_mass=0.01)
        self.assertTrue(ok, reasons)
        self.assertLessEqual(res["audit"]["max_step_after"], 0.2 + 1e-9)
        # edge mass: at least 0.5% - 1% outside each bound
        self.assertGreaterEqual(res["cdf"][0], 0.005)
        self.assertGreaterEqual(1.0 - res["cdf"][-1], 0.005)
        # final percentiles from the standardized CDF are ordered and in bounds
        fp = res["final_percentiles"]
        self.assertEqual([p for p, _ in fp], [10.0, 20.0, 40.0, 60.0, 80.0, 90.0])
        vals = [v for _, v in fp]
        self.assertEqual(vals, sorted(vals))
        for v in vals:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 100.0)

    def test_guard_numeric_triggers_standardization_for_tight_cluster(self):
        pairs = [(10, 49.9), (50, 50.0), (90, 50.1)]
        res = gr.guard_numeric(pairs, 0.0, 100.0)
        self.assertGreater(res["audit"]["max_step_before_standardize"], 0.2)
        self.assertTrue(res["audit"]["standardized"])
        self.assertLessEqual(res["audit"]["max_step_after"], 0.2 + 1e-9)
        ok, reasons = gr.validate_numeric(res["cdf"])
        self.assertTrue(ok, reasons)

    def test_guard_numeric_clips_out_of_bound_percentiles(self):
        pairs = [(10, -20.0), (50, 50.0), (90, 130.0)]
        res = gr.guard_numeric(pairs, 0.0, 100.0)
        widened = {int(p): v for p, v in res["percentiles"]}
        self.assertEqual(widened[10], 0.0)
        self.assertEqual(widened[90], 100.0)
        self.assertGreaterEqual(res["cdf"][0], 0.005)
        for _, v in res["final_percentiles"]:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 100.0)

    def test_roundtrip_percentiles_fine_grid(self):
        pairs = [(10, 20.0), (50, 50.0), (90, 80.0)]
        cdf = gr.cdf_from_percentiles(pairs, 0.0, 100.0, n_bins=2000, tail_mass=0.01)
        back = {int(p): val for p, val in gr.cdf_to_percentiles(cdf, 0.0, 100.0, percentiles=(10, 50, 90))}
        step = 100.0 / 2000
        for pct, v in pairs:
            self.assertAlmostEqual(back[pct], v, delta=step + 1e-6)

    def test_cdf_to_percentiles_edges_and_validation(self):
        cdf = [0.01, 0.5, 0.99]
        pct = {int(p): v for p, v in gr.cdf_to_percentiles(cdf, 0.0, 10.0, percentiles=(1, 50, 99))}
        self.assertEqual(pct[1], 0.0)
        self.assertAlmostEqual(pct[50], 5.0, places=12)
        self.assertEqual(pct[99], 10.0)
        with self.assertRaises(ValueError):
            gr.cdf_to_percentiles([0.5, 0.4], 0.0, 10.0)
        with self.assertRaises(ValueError):
            gr.cdf_to_percentiles(cdf, 10.0, 0.0)
        with self.assertRaises(ValueError):
            gr.guard_numeric([(50, 5.0)], 0.0, 100.0, w=0.0)

    def test_validate_numeric_failures(self):
        good = gr.cdf_from_percentiles([(10, 20.0), (50, 50.0), (90, 80.0)], 0.0, 100.0)
        ok, _ = gr.validate_numeric(good)
        self.assertTrue(ok)
        bad = list(good)
        bad[5] = 0.45  # breaks monotonicity
        ok, reasons = gr.validate_numeric(bad)
        self.assertFalse(ok)
        self.assertTrue(any("monotone" in r for r in reasons))
        ok, reasons = gr.validate_numeric([0.0, 0.5, 1.0])
        self.assertFalse(ok)
        self.assertTrue(any("max single-bin" in r for r in reasons))
        bad3 = list(good)
        bad3[3] = float("nan")
        ok, reasons = gr.validate_numeric(bad3)
        self.assertFalse(ok)
        no_tail = gr.cdf_from_percentiles([(10, 20.0), (50, 50.0), (90, 80.0)], 0.0, 100.0, tail_mass=0.0)
        ok, reasons = gr.validate_numeric(no_tail, tail_mass=0.01)
        self.assertFalse(ok)
        self.assertTrue(any("mass" in r for r in reasons))
        ok, reasons = gr.validate_numeric([0.01])
        self.assertFalse(ok)


# ===========================================================================
# 5. Discrete guardrail
# ===========================================================================


class TestDiscreteGuardrail(unittest.TestCase):
    def test_two_category_edge_cap(self):
        q, _ = gr.guard_discrete([1.0, 0.0])
        self.assertAlmostEqual(q[0], 0.97, places=12)
        self.assertAlmostEqual(q[1], 0.03, places=12)

    def test_smoothing_matches_formula(self):
        q, _ = gr.guard_discrete([0.96, 0.02, 0.02])
        self.assertAlmostEqual(q[0], 0.95 * 0.96 + 0.05 / 3, places=12)
        self.assertAlmostEqual(q[1], 0.95 * 0.02 + 0.05 / 3, places=12)
        self.assertAlmostEqual(q[2], 0.95 * 0.02 + 0.05 / 3, places=12)

    def test_edge_minimum_002_enforced(self):
        # after smoothing the last category would be 0.01725 (< 0.02) -> lifted to 0.02
        q, _ = gr.guard_discrete([0.9, 0.09, 0.005, 0.005])
        self.assertAlmostEqual(q[-1], 0.02, places=12)
        self.assertAlmostEqual(sum(q), 1.0, places=12)
        self.assertGreaterEqual(q[0], 0.02)
        ok, reasons = gr.validate_discrete(q)
        self.assertTrue(ok, reasons)

    def test_property_random_pmfs(self):
        rng = random.Random(7)
        for k in (2, 3, 4, 5, 6, 8, 12):
            for _ in range(30):
                probs = [rng.random() ** 4 for _ in range(k)]
                q, _ = gr.guard_discrete(probs)
                self.assertAlmostEqual(sum(q), 1.0, places=9)
                self.assertGreaterEqual(min(q), min(0.01, 1.0 / k) - 1e-12)
                self.assertGreaterEqual(q[0], min(0.02, 1.0 / k) - 1e-12)
                self.assertGreaterEqual(q[-1], min(0.02, 1.0 / k) - 1e-12)
                self.assertLessEqual(max(q), 0.97 + 1e-9)
                ok, reasons = gr.validate_discrete(q)
                self.assertTrue(ok, f"k={k}: {reasons}")

    def test_single_category(self):
        q, _ = gr.guard_discrete([1.0])
        self.assertEqual(q, [1.0])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            gr.guard_discrete([])
        with self.assertRaises(ValueError):
            gr.guard_discrete([0.5, -0.1])
        with self.assertRaises(ValueError):
            gr.guard_discrete([float("nan"), 0.5])
        with self.assertRaises(ValueError):
            gr.guard_discrete([0.5, 0.5], edge_min=1.5)

    def test_validate_discrete(self):
        ok, _ = gr.validate_discrete([0.5, 0.5])
        self.assertTrue(ok)
        ok, reasons = gr.validate_discrete([0.98, 0.02])
        self.assertFalse(ok)  # 0.98 > 0.97
        ok, reasons = gr.validate_discrete([0.6, 0.39, 0.01])
        self.assertFalse(ok)
        self.assertTrue(any("edge" in r for r in reasons))


# ===========================================================================
# 5b. Scaled discrete CDF guardrail (Metaculus type "discrete")
# ===========================================================================


class TestDiscreteCdfGuardrail(unittest.TestCase):
    """Live-shaped scaled discrete questions: q47484 (closed, 16 outcomes) and
    q45708 (open, 71 outcomes)."""

    Q47484 = dict(
        lower=-0.5, upper=15.5, count=16, nominal_min=0.0, nominal_max=15.0,
        open_lower=False, open_upper=False,
    )
    Q45708 = dict(
        lower=0.095, upper=0.805, count=71, nominal_min=0.1, nominal_max=0.8,
        open_lower=True, open_upper=True,
    )
    PCTS = (10, 20, 40, 60, 80, 90)

    @staticmethod
    def _pairs(values):
        return list(zip(TestDiscreteCdfGuardrail.PCTS, values))

    def _guard(self, spec, values, **over):
        kw = dict(spec)
        kw.update(over)
        return gr.guard_discrete_cdf(
            self._pairs(values),
            lower=kw["lower"],
            upper=kw["upper"],
            inbound_outcome_count=kw["count"],
            nominal_min=kw["nominal_min"],
            nominal_max=kw["nominal_max"],
            open_lower_bound=kw["open_lower"],
            open_upper_bound=kw["open_upper"],
        )

    def test_step_cap_helpers(self):
        self.assertAlmostEqual(gr.discrete_min_step(16), 0.01 / 16, places=15)
        self.assertAlmostEqual(gr.discrete_min_step(200), 0.00005, places=15)
        self.assertAlmostEqual(gr.discrete_api_max_step(16), gr.API_MAX_CDF_STEP, places=12)
        self.assertAlmostEqual(gr.discrete_api_max_step(71), 0.2 * 200.0 / 71, places=12)
        self.assertAlmostEqual(gr.discrete_api_max_step(200), 0.20, places=12)
        self.assertAlmostEqual(gr.discrete_api_max_step(400), 0.10, places=12)
        self.assertAlmostEqual(gr.discrete_api_max_step(1), 1.0, places=12)
        self.assertAlmostEqual(gr.discrete_max_step(16), 0.20, places=12)
        self.assertAlmostEqual(gr.discrete_max_step(71), 0.20, places=12)
        self.assertAlmostEqual(gr.discrete_max_step(400), 0.10, places=12)
        # small counts cannot fit under 0.20 -> relax to the API ceiling
        self.assertAlmostEqual(gr.discrete_max_step(2), gr.API_MAX_CDF_STEP, places=12)
        self.assertAlmostEqual(gr.discrete_max_step(4), gr.API_MAX_CDF_STEP, places=12)
        self.assertAlmostEqual(gr.discrete_max_step(5), 0.20, places=12)
        self.assertEqual(gr.discrete_max_step(1), 1.0)
        with self.assertRaises(ValueError):
            gr.discrete_min_step(0)
        with self.assertRaises(ValueError):
            gr.discrete_min_step(True)
        with self.assertRaises(ValueError):
            gr.discrete_max_step(16, preferred=0.0)

    def test_guard_live_q47484_closed_bounds(self):
        res = self._guard(self.Q47484, [8.0, 10.0, 12.0, 13.0, 14.0, 15.0])
        cdf = res["cdf"]
        self.assertEqual(len(cdf), 17)
        self.assertEqual(cdf[0], 0.0)
        self.assertEqual(cdf[-1], 1.0)
        steps = [cdf[i + 1] - cdf[i] for i in range(16)]
        self.assertAlmostEqual(sum(steps), 1.0, places=12)
        self.assertGreaterEqual(min(steps), 0.01 / 16 - 1e-9)
        self.assertLessEqual(max(steps), 0.20 + 1e-9)
        ok, reasons = gr.validate_discrete_cdf(cdf, 16, False, False)
        self.assertTrue(ok, reasons)
        self.assertEqual(res["audit"]["inbound_outcome_count"], 16)
        self.assertEqual(res["audit"]["n_bins"], 16)
        self.assertAlmostEqual(res["audit"]["min_step_limit"], 0.01 / 16, places=15)
        self.assertAlmostEqual(res["audit"]["max_step_limit"], 0.20, places=12)

    def test_guard_live_q45708_open_bounds(self):
        res = self._guard(self.Q45708, [0.30, 0.40, 0.50, 0.55, 0.60, 0.70])
        cdf = res["cdf"]
        self.assertEqual(len(cdf), 72)
        self.assertGreaterEqual(cdf[0], 0.001 - 1e-9)
        self.assertLessEqual(cdf[-1], 0.999 + 1e-9)
        steps = [cdf[i + 1] - cdf[i] for i in range(71)]
        self.assertGreaterEqual(min(steps), 0.01 / 71 - 1e-9)
        self.assertLessEqual(max(steps), 0.20 + 1e-9)
        ok, reasons = gr.validate_discrete_cdf(cdf, 71, True, True)
        self.assertTrue(ok, reasons)

    def test_guard_extreme_narrow_percentiles_are_standardized(self):
        # all percentiles collapse onto one bucket -> max step cap must engage
        res = self._guard(self.Q47484, [0.0, 0.0, 0.5, 1.0, 1.0, 2.0])
        cdf = res["cdf"]
        steps = [cdf[i + 1] - cdf[i] for i in range(16)]
        self.assertLessEqual(max(steps), 0.20 + 1e-9)
        self.assertGreaterEqual(min(steps), 0.01 / 16 - 1e-9)
        self.assertTrue(res["audit"]["standardized"])
        ok, reasons = gr.validate_discrete_cdf(cdf, 16, False, False)
        self.assertTrue(ok, reasons)

    def test_guard_out_of_bounds_percentiles_are_clipped(self):
        res = self._guard(self.Q47484, [-50.0, -10.0, 0.0, 20.0, 99.0, 1000.0])
        cdf = res["cdf"]
        self.assertEqual(cdf[0], 0.0)
        self.assertEqual(cdf[-1], 1.0)
        ok, reasons = gr.validate_discrete_cdf(cdf, 16, False, False)
        self.assertTrue(ok, reasons)

    def test_property_random_discrete_guards(self):
        rng = random.Random(11)
        for spec in (self.Q47484, self.Q45708):
            for _ in range(15):
                vals = sorted(rng.uniform(spec["nominal_min"], spec["nominal_max"]) for _ in range(6))
                res = self._guard(spec, vals)
                cdf = res["cdf"]
                count = spec["count"]
                self.assertEqual(len(cdf), count + 1)
                for i in range(count):
                    self.assertLessEqual(cdf[i], cdf[i + 1] + 1e-12)
                ok, reasons = gr.validate_discrete_cdf(
                    cdf, count, spec["open_lower"], spec["open_upper"]
                )
                self.assertTrue(ok, f"{spec['count']}: {reasons}")
                self.assertAlmostEqual(cdf[-1] - cdf[0] > 0.9, True)

    def test_validate_discrete_cdf_rejections(self):
        good = self._guard(self.Q47484, [8.0, 10.0, 12.0, 13.0, 14.0, 15.0])["cdf"]
        ok, _ = gr.validate_discrete_cdf(good, 16, False, False)
        self.assertTrue(ok)
        # wrong length
        ok, reasons = gr.validate_discrete_cdf(good[:16], 16, False, False)
        self.assertFalse(ok)
        self.assertTrue(any("17 points" in r for r in reasons))
        # non-monotone
        bad = list(good)
        bad[5], bad[6] = bad[6], bad[5]
        ok, reasons = gr.validate_discrete_cdf(bad, 16, False, False)
        self.assertFalse(ok)
        self.assertTrue(any("monotone" in r for r in reasons))
        # zero step -> below 0.01 / count minimum
        flat = [0.0, 0.0] + [0.06 + i * 0.06 for i in range(15)]
        flat[-1] = 1.0
        ok, reasons = gr.validate_discrete_cdf(flat, 16, False, False)
        self.assertFalse(ok)
        self.assertTrue(any("below the minimum" in r for r in reasons))
        # first step 0.25 > 0.20 cap (remaining 15 steps of 0.05)
        hot = [0.0, 0.25] + [0.30 + i * 0.05 for i in range(15)]
        self.assertEqual(len(hot), 17)
        self.assertAlmostEqual(hot[-1], 1.0, places=12)
        ok, reasons = gr.validate_discrete_cdf(hot, 16, False, False)
        self.assertFalse(ok)
        self.assertTrue(any("exceeds max_step" in r for r in reasons))
        # endpoint rules
        opened = [0.005] + good[1:-1] + [0.995]
        ok, reasons = gr.validate_discrete_cdf(opened, 16, False, False)
        self.assertFalse(ok)
        self.assertTrue(any("closed lower bound" in r for r in reasons))
        self.assertTrue(any("closed upper bound" in r for r in reasons))
        ok, reasons = gr.validate_discrete_cdf(good, 16, True, True)
        self.assertFalse(ok)
        self.assertTrue(any("open lower bound" in r for r in reasons))
        self.assertTrue(any("open upper bound" in r for r in reasons))
        # nan / out of range
        nan_cdf = list(good)
        nan_cdf[3] = float("nan")
        ok, reasons = gr.validate_discrete_cdf(nan_cdf, 16, False, False)
        self.assertFalse(ok)
        self.assertTrue(any("not a finite number" in r for r in reasons))

    def test_guard_rejects_invalid_geometry(self):
        pairs = self._pairs([8.0, 10.0, 12.0, 13.0, 14.0, 15.0])
        with self.assertRaises(ValueError):
            gr.guard_discrete_cdf(pairs, lower=1.0, upper=1.0, inbound_outcome_count=16)
        with self.assertRaises(ValueError):
            gr.guard_discrete_cdf(pairs, lower=0.0, upper=1.0, inbound_outcome_count=0)
        with self.assertRaises(ValueError):
            gr.guard_discrete_cdf(
                pairs, lower=0.0, upper=1.0, inbound_outcome_count=16,
                nominal_min=5.0, nominal_max=1.0,
            )
        with self.assertRaises(ValueError):
            gr.guard_discrete_cdf(pairs, lower=0.0, upper=1.0, inbound_outcome_count=16, w=0.0)

    @staticmethod
    def _log_grid(lo, hi, zero_point, count):
        ratio = (hi - zero_point) / (lo - zero_point)
        grid = [zero_point + (lo - zero_point) * (ratio ** (j / count)) for j in range(count + 1)]
        grid[0] = lo
        grid[-1] = hi
        return grid

    @staticmethod
    def _cdf_at_nominal(cdf, grid, value):
        if value <= grid[0]:
            return cdf[0]
        if value >= grid[-1]:
            return cdf[-1]
        j = bisect.bisect_right(grid, value) - 1
        frac = (value - grid[j]) / (grid[j + 1] - grid[j])
        return cdf[j] + (cdf[j + 1] - cdf[j]) * frac

    def test_log_grid_maps_percentiles_through_internal_coordinates(self):
        lo, hi, count = 1.0, 1000.0, 16
        grid = self._log_grid(lo, hi, 0.0, count)
        self.assertEqual(len(grid), 17)
        self.assertEqual(grid[0], 1.0)
        self.assertEqual(grid[-1], 1000.0)
        pairs = self._pairs([10.0, 20.0, 100.0, 200.0, 400.0, 600.0])
        raw = gr.cdf_from_percentiles(pairs, lo, hi, n_bins=count, grid=grid)
        self.assertEqual(len(raw), 17)
        # P40 = 100 sits at log-internal u = log(100)/log(1000) = 2/3, so the
        # grid-sampled CDF read at 100 must land near 0.40 (within one bin).
        self.assertAlmostEqual(self._cdf_at_nominal(raw, grid, 100.0), 0.40, delta=1.0 / count)
        # The uniform-grid CDF read on the same log grid is far off (about 0.88).
        linear = gr.cdf_from_percentiles(pairs, lo, hi, n_bins=count)
        self.assertGreater(self._cdf_at_nominal(linear, grid, 100.0), 0.75)

    def test_guard_discrete_cdf_with_log_grid_validates_and_inverts(self):
        lo, hi, count = 1.0, 1000.0, 16
        grid = self._log_grid(lo, hi, 0.0, count)
        pairs = self._pairs([10.0, 20.0, 100.0, 200.0, 400.0, 600.0])
        res = gr.guard_discrete_cdf(
            pairs,
            lower=lo,
            upper=hi,
            inbound_outcome_count=count,
            nominal_min=lo,
            nominal_max=hi,
            open_lower_bound=False,
            open_upper_bound=False,
            grid=grid,
        )
        cdf = res["cdf"]
        self.assertEqual(len(cdf), 17)
        self.assertEqual(cdf[0], 0.0)
        self.assertEqual(cdf[-1], 1.0)
        self.assertTrue(res["audit"]["log_scale"])
        ok, reasons = gr.validate_discrete_cdf(cdf, count, False, False)
        self.assertTrue(ok, reasons)
        steps = [cdf[i + 1] - cdf[i] for i in range(count)]
        self.assertGreaterEqual(min(steps), 0.01 / count - 1e-9)
        self.assertLessEqual(max(steps), 0.20 + 1e-9)
        # Reported percentiles are nominal values that read back to their own
        # CDF level on the log grid (grid inversion is consistent).
        for pct, val in res["final_percentiles"]:
            self.assertGreaterEqual(val, lo)
            self.assertLessEqual(val, hi)
            self.assertAlmostEqual(self._cdf_at_nominal(cdf, grid, val), pct / 100.0, places=6)
        # The 50th percentile stays in log space (well below the linear midpoint).
        med = dict(gr.cdf_to_percentiles(cdf, lo, hi, percentiles=(50,), grid=grid))[50.0]
        self.assertGreater(med, lo)
        self.assertLess(med, 400.0)

    def test_property_log_grid_discrete_guards(self):
        rng = random.Random(23)
        lo, hi, count = 1.0, 1000000.0, 20
        grid = self._log_grid(lo, hi, 0.0, count)
        for _ in range(10):
            vals = sorted(10 ** rng.uniform(0.0, 6.0) for _ in range(6))
            res = gr.guard_discrete_cdf(
                self._pairs(vals),
                lower=lo,
                upper=hi,
                inbound_outcome_count=count,
                nominal_min=lo,
                nominal_max=hi,
                open_lower_bound=False,
                open_upper_bound=False,
                grid=grid,
            )
            ok, reasons = gr.validate_discrete_cdf(res["cdf"], count, False, False)
            self.assertTrue(ok, reasons)
            self.assertTrue(res["audit"]["log_scale"])

    def test_guard_numeric_with_log_grid(self):
        lo, hi = 200.0, 100000000.0
        grid = self._log_grid(lo, hi, 0.0, 200)
        pairs = self._pairs([1000.0, 3000.0, 10000.0, 50000.0, 500000.0, 2000000.0])
        raw = gr.cdf_from_percentiles(pairs, lo, hi, n_bins=200, grid=grid)
        self.assertAlmostEqual(self._cdf_at_nominal(raw, grid, 10000.0), 0.40, delta=0.02)
        res = gr.guard_numeric(pairs, lo, hi, grid=grid)
        self.assertEqual(len(res["cdf"]), 201)
        ok, reasons = gr.validate_numeric(res["cdf"])
        self.assertTrue(ok, reasons)
        self.assertTrue(res["audit"]["log_scale"])
        cdf = res["cdf"]
        for pct, val in res["final_percentiles"]:
            self.assertGreaterEqual(val, lo)
            self.assertLessEqual(val, hi)
            target = pct / 100.0
            if target <= cdf[0]:
                self.assertEqual(val, lo)
            elif target >= cdf[-1]:
                self.assertEqual(val, hi)
            else:
                self.assertAlmostEqual(self._cdf_at_nominal(cdf, grid, val), target, places=6)
        # Linear path on the same data has no log_scale audit entry.
        self.assertFalse(gr.guard_numeric(pairs, lo, hi)["audit"].get("log_scale", False))

    def test_grid_validation_rejects_bad_grids(self):
        lo, hi, count = 1.0, 1000.0, 16
        grid = self._log_grid(lo, hi, 0.0, count)
        pairs = self._pairs([10.0, 20.0, 100.0, 200.0, 400.0, 600.0])
        with self.assertRaises(ValueError):
            gr.cdf_from_percentiles(pairs, lo, hi, n_bins=count, grid=grid[:16])
        dup = list(grid)
        dup[5] = dup[4]
        with self.assertRaises(ValueError):
            gr.cdf_from_percentiles(pairs, lo, hi, n_bins=count, grid=dup)
        bad_end = list(grid)
        bad_end[-1] = 2000.0
        with self.assertRaises(ValueError):
            gr.cdf_from_percentiles(pairs, lo, hi, n_bins=count, grid=bad_end)
        bad_nan = list(grid)
        bad_nan[3] = float("nan")
        with self.assertRaises(ValueError):
            gr.guard_discrete_cdf(pairs, lower=lo, upper=hi, inbound_outcome_count=count, grid=bad_nan)
        with self.assertRaises(ValueError):
            gr.cdf_to_percentiles([i / count for i in range(count + 1)], lo, hi, grid=grid[:16])


# ===========================================================================
# 6. Aggregation
# ===========================================================================


class TestBinaryAggregation(unittest.TestCase):
    def test_linear_pool(self):
        self.assertAlmostEqual(agg.aggregate_binary([0.2, 0.8]), 0.5, places=12)
        self.assertAlmostEqual(agg.aggregate_binary([0.1, 0.2, 0.3]), 0.2, places=12)
        self.assertAlmostEqual(agg.linear_pool([0.9]), 0.9, places=12)

    def test_log_pool_formula(self):
        self.assertAlmostEqual(agg.aggregate_binary([0.5, 0.5], method="log"), 0.5, places=12)
        self.assertAlmostEqual(agg.aggregate_binary([0.9, 0.9], method="log"), 0.9, places=12)
        expected = gr.sigmoid((gr.logit(0.8) + gr.logit(0.6)) / 2.0)
        self.assertAlmostEqual(agg.log_pool([0.8, 0.6]), expected, places=12)
        self.assertAlmostEqual(agg.log_pool([0.2, 0.8]), 0.5, places=12)
        # distinct from the linear pool when models disagree moderately
        self.assertNotAlmostEqual(agg.log_pool([0.6, 0.9]), 0.75, places=3)

    def test_log_pool_handles_extremes(self):
        self.assertAlmostEqual(agg.log_pool([0.0, 1.0]), 0.5, places=9)
        out = agg.log_pool([0.0, 0.0])
        self.assertGreaterEqual(out, 0.0)
        self.assertLess(out, 1e-9)
        out2 = agg.log_pool([1.0, 1.0])
        self.assertGreater(out2, 1.0 - 1e-9)
        self.assertLessEqual(out2, 1.0)

    def test_median_pool(self):
        self.assertAlmostEqual(agg.aggregate_binary([0.1, 0.5, 0.9], method="median"), 0.5, places=12)
        self.assertAlmostEqual(agg.aggregate_binary([0.2, 0.4], method="median"), 0.3, places=12)
        self.assertAlmostEqual(agg.median_pool([0.9, 0.1]), 0.5, places=12)

    def test_binary_aggregation_invalid(self):
        with self.assertRaises(ValueError):
            agg.aggregate_binary([])
        with self.assertRaises(ValueError):
            agg.aggregate_binary([0.5, float("nan")])
        with self.assertRaises(ValueError):
            agg.aggregate_binary([0.5, 1.5])
        with self.assertRaises(ValueError):
            agg.aggregate_binary([0.5, 0.5], method="bogus")
        with self.assertRaises(ValueError):
            agg.log_pool([0.5], eps=0.0)


class TestVectorAggregation(unittest.TestCase):
    def test_linear_pool(self):
        lin = agg.aggregate_mc([[0.9, 0.1], [0.8, 0.2]], method="linear")
        self.assertAlmostEqual(lin[0], 0.85, places=12)
        self.assertAlmostEqual(lin[1], 0.15, places=12)

    def test_log_pool_normalized_geometric_mean(self):
        lg = agg.aggregate_mc([[0.9, 0.1], [0.8, 0.2]], method="log")
        g0 = math.sqrt(0.9 * 0.8)
        g1 = math.sqrt(0.1 * 0.2)
        s = g0 + g1
        self.assertAlmostEqual(lg[0], g0 / s, places=12)
        self.assertAlmostEqual(lg[1], g1 / s, places=12)
        self.assertAlmostEqual(sum(lg), 1.0, places=12)
        # log pool is sharper than the linear pool when the options are aligned
        self.assertGreater(lg[0], 0.85)

    def test_median_pool(self):
        med = agg.aggregate_mc([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4]], method="median")
        self.assertAlmostEqual(med[0], 0.8, places=12)
        self.assertAlmostEqual(med[1], 0.2, places=12)

    def test_identical_and_unnormalized(self):
        same = agg.aggregate_mc([[0.2, 0.3, 0.5]] * 3, method="log")
        for a, b in zip(same, [0.2, 0.3, 0.5]):
            self.assertAlmostEqual(a, b, places=12)
        lin = agg.aggregate_mc([[2.0, 2.0], [0.1, 0.1]], method="linear")
        self.assertAlmostEqual(lin[0], 0.5, places=12)
        self.assertAlmostEqual(lin[1], 0.5, places=12)

    def test_log_pool_handles_zeros(self):
        z = agg.aggregate_mc([[1.0, 0.0], [0.5, 0.5]], method="log")
        self.assertAlmostEqual(sum(z), 1.0, places=12)
        self.assertTrue(all(math.isfinite(x) and x > 0.0 for x in z))

    def test_vector_aggregation_invalid(self):
        with self.assertRaises(ValueError):
            agg.aggregate_mc([])
        with self.assertRaises(ValueError):
            agg.aggregate_mc([[0.5, 0.5], [0.2, 0.3, 0.5]])
        with self.assertRaises(ValueError):
            agg.aggregate_mc([[0.5, 0.5], [0.5, -0.1]])
        with self.assertRaises(ValueError):
            agg.aggregate_mc([[0.5, 0.5]], method="bogus")
        with self.assertRaises(ValueError):
            agg.aggregate_mc([[float("nan"), 1.0]])


class TestNumericAggregation(unittest.TestCase):
    def test_aggregate_cdf_mean_and_median(self):
        g1 = [0.0, 0.2, 0.6, 1.0]
        g2 = [0.0, 0.4, 0.8, 1.0]
        avg = agg.aggregate_cdf([g1, g2])
        for a, b in zip(avg, [0.0, 0.3, 0.7, 1.0]):
            self.assertAlmostEqual(a, b, places=12)
        med = agg.aggregate_cdf([g1, g2, [0.0, 0.6, 0.7, 1.0]], method="median")
        for a, b in zip(med, [0.0, 0.4, 0.7, 1.0]):
            self.assertAlmostEqual(a, b, places=12)

    def test_aggregate_cdf_invalid(self):
        with self.assertRaises(ValueError):
            agg.aggregate_cdf([])
        with self.assertRaises(ValueError):
            agg.aggregate_cdf([[0.0, 0.5, 1.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            agg.aggregate_cdf([[0.0, 0.7, 0.5, 1.0]])  # non-monotone
        with self.assertRaises(ValueError):
            agg.aggregate_cdf([[0.0, 0.5, 1.0]], method="bogus")

    def test_aggregate_numeric_pipeline(self):
        m1 = [(10, 20.0), (50, 50.0), (90, 80.0)]
        m2 = [(10, 30.0), (50, 60.0), (90, 90.0)]
        res = agg.aggregate_numeric([m1, m2], 0.0, 100.0, n_bins=200)
        self.assertEqual(len(res["cdf"]), 201)
        self.assertEqual(res["distributions"], 2)
        pct = {int(p): v for p, v in res["percentiles"]}
        self.assertEqual([p for p, _ in res["percentiles"]], [10.0, 20.0, 40.0, 60.0, 80.0, 90.0])
        for p in (10, 40, 60, 90):
            self.assertGreaterEqual(pct[p], 20.0 - 1e-9)
            self.assertLessEqual(pct[p], 90.0 + 1e-9)
        vals = [v for _, v in res["percentiles"]]
        self.assertEqual(vals, sorted(vals))
        for i in range(200):
            self.assertLessEqual(res["cdf"][i], res["cdf"][i + 1] + 1e-12)
        self.assertAlmostEqual(res["cdf"][0], 0.01, places=12)
        self.assertAlmostEqual(res["cdf"][-1], 0.99, places=12)

    def test_aggregate_numeric_identical_inputs(self):
        m1 = [(10, 20.0), (50, 50.0), (90, 80.0)]
        same = agg.aggregate_numeric([m1, m1], 0.0, 100.0, percentiles=(10, 50, 90))
        same_pct = {int(p): v for p, v in same["percentiles"]}
        for p, v in m1:
            self.assertAlmostEqual(same_pct[p], v, delta=0.5)

    def test_aggregate_numeric_median(self):
        m1 = [(50, 40.0)]
        m2 = [(50, 50.0)]
        m3 = [(50, 60.0)]
        res = agg.aggregate_numeric([m1, m2, m3], 0.0, 100.0, method="median", percentiles=(10, 50, 90))
        res_pct = {int(p): v for p, v in res["percentiles"]}
        self.assertAlmostEqual(res_pct[50], 50.0, delta=0.5)

    def test_aggregate_numeric_invalid(self):
        with self.assertRaises(ValueError):
            agg.aggregate_numeric([], 0.0, 100.0)
        with self.assertRaises(ValueError):
            agg.aggregate_numeric([[(50, 5.0)]], 0.0, 100.0, method="bogus")


# ===========================================================================
# 7. Budget gate: tiers, overspend prevention, strict $0 enforcement
# ===========================================================================


class TestBudgetGateTiers(unittest.TestCase):
    def test_tier_boundaries(self):
        cases = [
            (100.0, "B"),
            (20.0, "B"),
            (19.999999, "A"),
            (10.0, "A"),
            (9.99, "A2"),
            (3.0, "A2"),
            (2.999, "C"),
            (0.5, "C"),
            (0.499, "C_NO_RESEARCH"),
            (0.0, "C_NO_RESEARCH"),
            (-1.0, "C_NO_RESEARCH"),
            (None, "C"),
        ]
        for rem, expected in cases:
            gate = bg.BudgetGate(rem)
            self.assertEqual(gate.tier, expected, f"remaining={rem}")

    def test_tier_for_limit_function(self):
        self.assertEqual(bg.tier_for_limit(25.0), "B")
        self.assertEqual(bg.tier_for_limit(5.0), "A2")
        self.assertEqual(bg.tier_for_limit(None), "C")
        self.assertEqual(bg.tier_for_limit(6.0, {"a2_min": 5.0, "c_min": 1.0}), "A2")
        with self.assertRaises(ValueError):
            bg.tier_for_limit(5.0, {"b_min": 5.0, "a_min": 10.0})  # wrong ordering

    def test_plans_per_tier(self):
        pB = bg.BudgetGate(50.0).plan
        self.assertEqual(
            (pB.tier, pB.n_models, pB.allow_critic, pB.allow_research, pB.free_only, pB.allow_paid),
            ("B", 3, False, True, False, True),
        )
        pBc = bg.BudgetGate(50.0).plan_question(want_critic=True)
        self.assertTrue(pBc.allow_critic)
        # critic only for tier B, even when requested
        self.assertFalse(bg.BudgetGate(15.0).plan_question(want_critic=True).allow_critic)
        pA = bg.BudgetGate(15.0).plan
        self.assertEqual((pA.tier, pA.n_models, pA.allow_critic), ("A", 3, False))
        self.assertTrue(pA.allow_paid)
        pA2 = bg.BudgetGate(5.0).plan
        self.assertEqual((pA2.tier, pA2.n_models, pA2.allow_paid), ("A2", 2, True))
        pC = bg.BudgetGate(1.0).plan
        self.assertEqual((pC.tier, pC.n_models, pC.free_only, pC.allow_paid, pC.allow_research),
                         ("C", 1, True, False, True))
        pCN = bg.BudgetGate(0.1).plan
        self.assertEqual((pCN.tier, pCN.n_models, pCN.free_only, pCN.allow_research),
                         ("C_NO_RESEARCH", 1, True, False))
        pUnknown = bg.BudgetGate(None).plan
        self.assertEqual((pUnknown.tier, pUnknown.free_only, pUnknown.allow_paid), ("C", True, False))

    def test_plan_for_tier_unknown_raises(self):
        with self.assertRaises(ValueError):
            bg.plan_for_tier("Z")

    def test_init_validation(self):
        with self.assertRaises(ValueError):
            bg.BudgetGate(float("nan"))
        with self.assertRaises(ValueError):
            bg.BudgetGate(float("inf"))
        with self.assertRaises(ValueError):
            bg.BudgetGate(10.0, thresholds={"b_min": 5.0, "a_min": 10.0})
        with self.assertRaises(ValueError):
            bg.BudgetGate(10.0, thresholds={"nope": 1.0})
        with self.assertRaises(ValueError):
            bg.BudgetGate(10.0, question_cap_usd=0.0)
        with self.assertRaises(ValueError):
            bg.BudgetGate(10.0, session_cap_usd=-1.0)


class TestBudgetGateSpending(unittest.TestCase):
    def test_charge_and_tier_downgrade_sequence(self):
        gate = bg.BudgetGate(25.0, question_cap_usd=None)
        self.assertEqual(gate.tier, "B")
        gate.charge(1.0, label="p0")
        self.assertEqual(gate.tier, "B")
        self.assertAlmostEqual(gate.limit_remaining, 24.0, places=12)
        gate.charge(5.0)  # -> 19.0 -> tier A
        self.assertEqual(gate.tier, "A")
        gate.charge(9.0)  # -> 10.0 -> still A (boundary)
        self.assertEqual(gate.tier, "A")
        gate.charge(7.5)  # -> 2.5 -> tier C
        self.assertEqual(gate.tier, "C")
        self.assertEqual(len(gate.tier_changes), 2)
        self.assertEqual(
            [(c["from"], c["to"]) for c in gate.tier_changes], [("B", "A"), ("A", "C")]
        )
        self.assertAlmostEqual(gate.spent_usd, 22.5, places=12)
        # tier C is free-only: any paid charge is refused atomically
        with self.assertRaises(bg.BudgetGateError):
            gate.charge(0.01)
        self.assertAlmostEqual(gate.limit_remaining, 2.5, places=12)
        self.assertAlmostEqual(gate.spent_usd, 22.5, places=12)
        self.assertEqual(len(gate.history), 4)
        # a zero-cost call is always allowed
        gate.charge(0.0)
        self.assertAlmostEqual(gate.limit_remaining, 2.5, places=12)
        self.assertEqual(len(gate.history), 4)

    def test_exact_boundary_charge_to_zero(self):
        gate = bg.BudgetGate(3.0, question_cap_usd=None)
        self.assertEqual(gate.tier, "A2")
        gate.charge(3.0)
        self.assertEqual(gate.limit_remaining, 0.0)
        self.assertEqual(gate.tier, "C_NO_RESEARCH")
        self.assertFalse(gate.can_spend(0.0001))
        with self.assertRaises(bg.BudgetGateError):
            gate.charge(0.0001)
        self.assertTrue(gate.can_spend(0.0))

    def test_overspend_blocked_atomically(self):
        gate = bg.BudgetGate(10.0, question_cap_usd=None)
        self.assertEqual(gate.tier, "A")
        with self.assertRaises(bg.BudgetGateError):
            gate.charge(10.01)
        self.assertAlmostEqual(gate.limit_remaining, 10.0, places=12)
        self.assertAlmostEqual(gate.spent_usd, 0.0, places=12)
        self.assertEqual(gate.history, [])
        # 10.00 exactly is allowed
        gate.charge(10.0)
        self.assertAlmostEqual(gate.limit_remaining, 0.0, places=12)
        self.assertEqual(gate.spent_usd, 10.0)

    def test_unknown_balance_blocks_paid_spend(self):
        gate = bg.BudgetGate(None, question_cap_usd=None)
        self.assertEqual(gate.tier, "C")
        self.assertFalse(gate.plan.allow_paid)
        with self.assertRaises(bg.BudgetGateError):
            gate.charge(0.01)
        gate.charge(0.0)  # free call ok
        self.assertIsNone(gate.limit_remaining)
        # learning a positive balance unlocks paid tiers
        gate.refresh(25.0)
        self.assertEqual(gate.tier, "B")
        gate.charge(0.5)
        self.assertAlmostEqual(gate.limit_remaining, 24.5, places=12)

    def test_free_only_tiers_block_paid_spend(self):
        gate = bg.BudgetGate(1.0, question_cap_usd=None)  # tier C
        with self.assertRaises(bg.BudgetGateError):
            gate.charge(0.001)
        gate2 = bg.BudgetGate(0.1, question_cap_usd=None)  # C_NO_RESEARCH
        with self.assertRaises(bg.BudgetGateError):
            gate2.charge(0.001)

    def test_session_cap(self):
        gate = bg.BudgetGate(100.0, question_cap_usd=None, session_cap_usd=0.5)
        gate.charge(0.3)
        gate.charge(0.2)  # exactly at the cap is allowed
        with self.assertRaises(bg.BudgetGateError):
            gate.charge(0.01)
        self.assertAlmostEqual(gate.spent_usd, 0.5, places=12)
        self.assertAlmostEqual(gate.limit_remaining, 99.5, places=12)

    def test_question_cap_resets_each_question(self):
        gate = bg.BudgetGate(100.0, question_cap_usd=0.5)
        gate.begin_question()
        gate.charge(0.3)
        with self.assertRaises(bg.BudgetGateError):
            gate.charge(0.25)
        gate.charge(0.2)  # total 0.5 allowed
        self.assertEqual(gate.questions, 1)
        with self.assertRaises(bg.BudgetGateError):
            gate.charge(0.01)
        gate.begin_question()  # resets the per-question counter
        self.assertEqual(gate.questions, 2)
        gate.charge(0.45)
        self.assertAlmostEqual(gate.question_spent_usd, 0.45, places=12)

    def test_invalid_charge_amounts(self):
        gate = bg.BudgetGate(10.0)
        for bad in (-0.01, float("nan"), float("inf"), True, "1"):
            with self.assertRaises(ValueError):
                gate.charge(bad)  # type: ignore[arg-type]
        self.assertAlmostEqual(gate.limit_remaining, 10.0, places=12)

    def test_refresh_from_openrouter_key_payload(self):
        gate = bg.BudgetGate(100.0)
        plan = gate.update_from_openrouter_key_payload({"data": {"limit_remaining": 12.34}})
        self.assertAlmostEqual(gate.limit_remaining, 12.34, places=12)
        self.assertEqual(plan.tier, "A")
        plan = gate.update_from_openrouter_key_payload({"data": {"limit_remaining": None}})
        self.assertIsNone(gate.limit_remaining)
        self.assertEqual(plan.tier, "C")
        plan = gate.update_from_openrouter_key_payload(None)
        self.assertEqual(plan.tier, "C")
        plan = gate.update_from_openrouter_key_payload({"data": {}})
        self.assertEqual(plan.tier, "C")
        plan = gate.update_from_openrouter_key_payload({"data": {"limit_remaining": -0.4}})
        self.assertEqual(gate.limit_remaining, 0.0)
        self.assertEqual(plan.tier, "C_NO_RESEARCH")
        plan = gate.update_from_openrouter_key_payload({"limit_remaining": 25})
        self.assertAlmostEqual(gate.limit_remaining, 25.0, places=12)
        self.assertEqual(plan.tier, "B")

    def test_authorize_rules(self):
        gateB = bg.BudgetGate(100.0)
        gateB.authorize("prediction", model="openrouter/openai/gpt-x", est_usd=0.03)
        gateB.authorize("critic", model="openrouter/anthropic/claude-y", est_usd=0.04)
        gateB.authorize("parser", model="openrouter/openai/gpt-x", est_usd=0.005)
        gateB.authorize("base_rate", model="openrouter/openai/gpt-x", est_usd=0.005)
        gateB.authorize("research")
        # free model passes at any paid tier and needs no budget
        gateB.authorize("prediction", model="openrouter/openai/gpt-x:free", est_usd=0.0)

        gateA = bg.BudgetGate(15.0)  # tier A: no critic
        gateA.authorize("prediction", model="openrouter/openai/gpt-x", est_usd=0.03)
        with self.assertRaises(bg.BudgetGateError):
            gateA.authorize("critic", model="openrouter/anthropic/claude-y", est_usd=0.04)
        with self.assertRaises(bg.BudgetGateError):
            gateA.authorize("prediction", model="openrouter/openai/gpt-x", est_usd=20.0)

        gateC = bg.BudgetGate(1.0)  # tier C: free-only
        with self.assertRaises(bg.BudgetGateError):
            gateC.authorize("prediction", model="openrouter/openai/gpt-x", est_usd=0.03)
        gateC.authorize("prediction", model="openrouter/openai/gpt-x:free", est_usd=0.0)
        gateC.authorize("research")
        with self.assertRaises(bg.BudgetGateError):
            gateC.authorize("critic", model="openrouter/openai/gpt-x:free")

        gateCN = bg.BudgetGate(0.1)  # tier C_NO_RESEARCH: research skipped
        with self.assertRaises(bg.BudgetGateError):
            gateCN.authorize("research")
        gateCN.authorize("prediction", model="openrouter/openai/gpt-x:free", est_usd=0.0)

        gateU = bg.BudgetGate(None)  # unknown balance: free-only
        with self.assertRaises(bg.BudgetGateError):
            gateU.authorize("prediction", model="openrouter/openai/gpt-x", est_usd=0.01)
        gateU.authorize("prediction", model="openrouter/openai/gpt-oss:free", est_usd=0.0)

        with self.assertRaises(ValueError):
            gateB.authorize("bogus_kind", model="openrouter/x/y")
        with self.assertRaises(ValueError):
            gateB.authorize("prediction", model=None, est_usd=0.01)
        with self.assertRaises(ValueError):
            gateB.authorize("prediction", model="", est_usd=0.01)

    def test_snapshot_is_json_serializable(self):
        gate = bg.BudgetGate(12.0, session_cap_usd=1.0, question_cap_usd=0.5)
        gate.begin_question()
        gate.charge(0.25, label="p0")
        snap = gate.snapshot()
        blob = json.dumps(snap)
        self.assertIn('"tier": "A"', blob)
        self.assertAlmostEqual(snap["limit_remaining"], 11.75, places=12)
        self.assertAlmostEqual(snap["spent_usd"], 0.25, places=12)
        self.assertEqual(snap["questions"], 1)
        self.assertEqual(snap["plan"]["tier"], "A")
        self.assertTrue(snap["paid_spend_in_session"])
        # a fresh, uncharged gate reports no paid spend
        fresh = bg.BudgetGate(12.0).snapshot()
        self.assertFalse(fresh["paid_spend_in_session"])


class TestZeroWonEnvAndFreeModels(unittest.TestCase):
    def test_is_free_model(self):
        self.assertTrue(bg.is_free_model("openrouter/openai/gpt-oss-120b:free"))
        self.assertTrue(bg.is_free_model("meta-llama/llama-3.3-70b-instruct:free"))
        self.assertFalse(bg.is_free_model("openrouter/openai/gpt-5.6-sol"))
        self.assertFalse(bg.is_free_model("openrouter/openai/gpt-5:online"))
        self.assertFalse(bg.is_free_model(":free"))
        self.assertFalse(bg.is_free_model(""))
        self.assertFalse(bg.is_free_model(None))
        self.assertFalse(bg.is_free_model(123))

    def test_env_audit_allowed_only(self):
        env = {
            "METACULUS_TOKEN": "x",
            "OPENROUTER_API_KEY": "x",
            "ASKNEWS_CLIENT_ID": "x",
            "ASKNEWS_SECRET": "x",
            "PATH": "/usr/bin",
        }
        res = bg.audit_env_vars(env)
        self.assertTrue(res["ok"])
        self.assertEqual(res["violations"], [])
        self.assertEqual(
            res["allowed_present"],
            ["ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "METACULUS_TOKEN", "OPENROUTER_API_KEY"],
        )

    def test_env_audit_flags_personal_paid_keys(self):
        for name in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "PERPLEXITY_API_KEY",
            "EXA_API_KEY",
            "TAVILY_API_KEY",
            "SERPAPI_API_KEY",
        ):
            res = bg.audit_env_vars({"METACULUS_TOKEN": "x", name: "sk-test"})
            self.assertFalse(res["ok"], name)
            self.assertIn(name, res["violations"])

    def test_env_audit_empty_values_ignored(self):
        res = bg.audit_env_vars({"OPENAI_API_KEY": "", "METACULUS_TOKEN": "x"})
        self.assertTrue(res["ok"])

    def test_env_audit_names_iterable_and_generic_tokens(self):
        res = bg.audit_env_vars(["METACULUS_TOKEN", "MY_CUSTOM_TOKEN", "PATH"])
        self.assertFalse(res["ok"])
        self.assertEqual(res["violations"], ["MY_CUSTOM_TOKEN"])


# ===========================================================================
# Entry point: print a clear PASS summary and exit code
# ===========================================================================


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    total = result.testsRun
    failed = len(result.failures) + len(result.errors)
    skipped = len(result.skipped)
    passed = total - failed - skipped
    print()
    print(f"tests run: {total} | passed: {passed} | failed: {failed} | skipped: {skipped}")
    if result.wasSuccessful() and total > 0 and failed == 0 and skipped == 0:
        print(f"100% PASS ({passed}/{total})")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
