#!/usr/bin/env python3
"""Offline unit tests for calibration_750.py and its optional main.py wiring.

Pure Python 3 standard library only. No network, no tokens, no external calls.

Run:
    python3 test_calibration_750.py

Exits 0 only when every test passes (prints "100% PASS").
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import adapters as ad  # noqa: E402
import budget_gate as bg  # noqa: E402
import calibration_750 as c750  # noqa: E402
import guardrails as gr  # noqa: E402
import main as mm  # noqa: E402

FIXTURE = mm.DEFAULT_FIXTURE_PATH
BINARY_IDS = (47101, 47102)
OTHER_IDS = (47103, 47104, 47105, 47106)


# ===========================================================================
# Helpers
# ===========================================================================


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def logit_of(p):
    return math.log(p / (1.0 - p))


def expected_ridge(base_rate, evidence):
    return sigmoid(-1.227 + 0.484 * logit_of(base_rate) + 0.992 * logit_of(evidence))


def expected_platt(p, a=1.246, b=-0.25):
    return sigmoid(a * logit_of(p) + b)


def expected_full(evidence, base_rate, cap=0.02):
    p = expected_ridge(base_rate, evidence)
    p = expected_platt(p)
    return min(max(p, cap), 1.0 - cap)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def fixture_questions_by_id():
    loaded = mm.load_fixture(FIXTURE)
    return {q["id"]: q for q in loaded["questions"]}


class NoForecastLLM(mm.DryRunLLM):
    """Dry-run stand-in that returns unparseable text for the configured calls."""

    def __init__(self, bad_model=None, bad_kind="prediction"):
        super().__init__()
        self.bad_model = bad_model
        self.bad_kind = bad_kind

    def respond(self, *, kind, question, model, sample=0):
        if kind == self.bad_kind and (self.bad_model is None or model == self.bad_model):
            return "I am not sure, maybe somewhere in the middle."
        return super().respond(kind=kind, question=question, model=model, sample=sample)


def direct_adapters(limit=25.0):
    gate = bg.BudgetGate(limit_remaining_usd=limit, question_cap_usd=1.0, session_cap_usd=2.0)
    metaculus = ad.MetaculusAdapter(dry_run=True)
    openrouter = ad.OpenRouterAdapter(dry_run=True, free_only=True, gate=gate)
    asknews = ad.AskNewsAdapter(dry_run=True, gate=gate)
    return gate, metaculus, openrouter, asknews


class StubLiveOpenRouter:
    """Minimal live-shaped OpenRouter stub: p0 = 40%, every forecast = 40%."""

    def __init__(self, gate):
        self.gate = gate
        self.dry_run = False
        self.calls = []

    def chat_completion(
        self,
        model,
        messages,
        *,
        temperature=0.3,
        max_tokens=None,
        gate=None,
        kind="prediction",
        est_usd=0.0,
        **kwargs,
    ):
        self.calls.append({"model": model, "kind": kind})
        (gate or self.gate).authorize(kind, model=model, est_usd=0.0)
        if kind == "base_rate":
            content = json.dumps({"reference_class": "ref", "p0_percent": 40, "reasoning": "x"})
        else:
            content = "Probability: 40%"
        return {
            "dry_run": False,
            "content": content,
            "finish_reason": "stop",
            "model": model,
            "cost_usd": 0.0,
            "usage": {},
        }


class RecordingMetaculus:
    """Live-shaped Metaculus stub that records the submitted forecast values."""

    def __init__(self):
        self.submitted = []

    def submit_forecast(self, question, forecast, **kwargs):
        self.submitted.append({"question_id": question.get("id"), "forecast": forecast, "kwargs": kwargs})
        return {"dry_run": False, "status": 201}


class _TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmp.name
        self.out = os.path.join(self.tmpdir, "report.jsonl")

    def tearDown(self):
        self._tmp.cleanup()

    def run_pipeline(self, argv):
        args = mm.build_parser().parse_args(argv)
        return mm.run_pipeline(args, env={})


# ===========================================================================
# 1. Fitted constants (750 layer)
# ===========================================================================


class TestFittedConstants(unittest.TestCase):
    def test_ridge_coefficients_match_fitted_values(self):
        self.assertEqual(c750.RIDGE_INTERCEPT, -1.227)
        self.assertEqual(c750.RIDGE_BETA_BASE_RATE, 0.484)
        self.assertEqual(c750.RIDGE_BETA_EVIDENCE, 0.992)
        self.assertEqual(c750.RIDGE_L2, 1.0)
        self.assertEqual(c750.RIDGE_FIT_N, 2050)

    def test_platt_fitted_values_and_bounds(self):
        self.assertEqual(c750.PLATT_A_FITTED, 1.246)
        self.assertEqual(c750.PLATT_B_FITTED, -0.25)
        self.assertEqual((c750.PLATT_A_MIN, c750.PLATT_A_MAX), (0.7, 1.3))
        self.assertEqual((c750.PLATT_B_MIN, c750.PLATT_B_MAX), (-0.25, 0.25))
        self.assertEqual(c750.PLATT_FIT_L2, 1e-3)
        self.assertEqual(c750.PLATT_UNCONSTRAINED_B, -1.250)

    def test_extremal_caps(self):
        self.assertEqual(c750.CAP_CONSERVATIVE, 0.02)
        self.assertEqual(c750.CAP_STRESS, 0.05)
        self.assertEqual(c750.DEFAULT_EXTREMAL_CAP, 0.02)

    def test_fitted_platt_params_lie_inside_bounds(self):
        a_c, b_c = c750.clip_platt_params(c750.PLATT_A_FITTED, c750.PLATT_B_FITTED)
        self.assertEqual(a_c, 1.246)
        self.assertEqual(b_c, -0.25)  # fitted b sits exactly on the lower bound
        self.assertLessEqual(c750.PLATT_A_MIN, a_c)
        self.assertLessEqual(a_c, c750.PLATT_A_MAX)


# ===========================================================================
# 2. Ridge logistic blend
# ===========================================================================


class TestRidgeBlend(unittest.TestCase):
    def test_formula_matches_manual_computation(self):
        for br, ev in ((0.45, 0.2031), (0.8, 0.36), (0.3, 0.7), (0.02, 0.98), (0.65, 0.1)):
            got = c750.ridge_blend(br, ev)
            self.assertAlmostEqual(got, expected_ridge(br, ev), places=12)

    def test_neutral_inputs_hit_intercept_only(self):
        got = c750.ridge_blend(0.5, 0.5)
        self.assertAlmostEqual(got, sigmoid(-1.227), places=12)
        self.assertAlmostEqual(got, 0.226707, places=5)

    def test_evidence_weight_exceeds_base_rate_weight(self):
        # 0.992 > 0.484: same logit shift from evidence moves the output more.
        shift = logit_of(0.8) - logit_of(0.5)
        d_ev = abs(c750.ridge_blend(0.5, sigmoid(shift)) - c750.ridge_blend(0.5, 0.5))
        d_br = abs(c750.ridge_blend(sigmoid(shift), 0.5) - c750.ridge_blend(0.5, 0.5))
        self.assertGreater(d_ev, d_br)

    def test_monotone_increasing_in_evidence(self):
        grid = [i / 100.0 for i in range(0, 101)]
        for br in (0.05, 0.25, 0.5, 0.75, 0.95):
            vals = [c750.ridge_blend(br, ev) for ev in grid]
            for i in range(1, len(vals)):
                self.assertGreaterEqual(vals[i], vals[i - 1])

    def test_monotone_increasing_in_base_rate(self):
        grid = [i / 100.0 for i in range(0, 101)]
        for ev in (0.05, 0.25, 0.5, 0.75, 0.95):
            vals = [c750.ridge_blend(br, ev) for br in grid]
            for i in range(1, len(vals)):
                self.assertGreaterEqual(vals[i], vals[i - 1])

    def test_output_stays_in_unit_interval(self):
        for br in (0.0, 0.001, 0.5, 0.999, 1.0):
            for ev in (0.0, 0.001, 0.5, 0.999, 1.0):
                out = c750.ridge_blend(br, ev)
                self.assertTrue(math.isfinite(out))
                self.assertGreaterEqual(out, 0.0)
                self.assertLessEqual(out, 1.0)

    def test_edge_zero_and_one_are_clipped_symmetrically(self):
        self.assertAlmostEqual(c750.ridge_blend(0.5, 0.0), c750.ridge_blend(0.5, gr.EPS), places=12)
        self.assertAlmostEqual(c750.ridge_blend(0.5, 1.0), c750.ridge_blend(0.5, 1.0 - gr.EPS), places=12)
        self.assertLess(c750.ridge_blend(0.5, 0.0), c750.ridge_blend(0.5, 0.001))
        self.assertGreater(c750.ridge_blend(0.5, 1.0), c750.ridge_blend(0.5, 0.999))
        self.assertAlmostEqual(
            c750.ridge_blend(0.0, 0.5), c750.ridge_blend(gr.EPS, 0.5), places=12
        )
        self.assertAlmostEqual(
            c750.ridge_blend(1.0, 0.5), c750.ridge_blend(1.0 - gr.EPS, 0.5), places=12
        )

    def test_nan_and_inf_are_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                c750.ridge_blend(bad, 0.5)
            with self.assertRaises(ValueError):
                c750.ridge_blend(0.5, bad)

    def test_out_of_range_and_wrong_type_are_rejected(self):
        for bad in (-0.01, 1.01, "0.5", None, True, [0.5]):
            with self.assertRaises(ValueError):
                c750.ridge_blend(bad, 0.5)
            with self.assertRaises(ValueError):
                c750.ridge_blend(0.5, bad)

    def test_custom_coefficients_are_honoured(self):
        got = c750.ridge_blend(0.3, 0.7, intercept=0.0, beta_base_rate=1.0, beta_evidence=1.0)
        self.assertAlmostEqual(got, sigmoid(logit_of(0.3) + logit_of(0.7)), places=12)

    def test_non_finite_coefficients_are_rejected(self):
        with self.assertRaises(ValueError):
            c750.ridge_blend(0.5, 0.5, intercept=float("nan"))
        with self.assertRaises(ValueError):
            c750.ridge_blend(0.5, 0.5, beta_evidence="x")


# ===========================================================================
# 3. Bounded Platt calibration
# ===========================================================================


class TestBoundedPlatt(unittest.TestCase):
    def test_formula_matches_manual_computation(self):
        for p in (0.05, 0.2, 0.37, 0.5, 0.64, 0.9, 0.98):
            got = c750.platt_calibrate(p)
            self.assertAlmostEqual(got, expected_platt(p), places=12)

    def test_half_maps_to_sigmoid_of_b(self):
        self.assertAlmostEqual(c750.platt_calibrate(0.5), sigmoid(-0.25), places=12)

    def test_a_is_clipped_to_bounds(self):
        self.assertAlmostEqual(c750.platt_calibrate(0.9, a=2.0), c750.platt_calibrate(0.9, a=1.3), places=12)
        self.assertAlmostEqual(c750.platt_calibrate(0.9, a=0.1), c750.platt_calibrate(0.9, a=0.7), places=12)
        self.assertAlmostEqual(c750.platt_calibrate(0.1, a=9.9), c750.platt_calibrate(0.1, a=1.3), places=12)

    def test_b_is_clipped_to_bounds(self):
        self.assertAlmostEqual(c750.platt_calibrate(0.9, b=1.0), c750.platt_calibrate(0.9, b=0.25), places=12)
        self.assertAlmostEqual(c750.platt_calibrate(0.9, b=-1.0), c750.platt_calibrate(0.9, b=-0.25), places=12)
        # the fitted -0.25 is on the bound: passing -1.250 must equal passing -0.25
        self.assertAlmostEqual(
            c750.platt_calibrate(0.3, c750.PLATT_A_FITTED, c750.PLATT_UNCONSTRAINED_B),
            c750.platt_calibrate(0.3, c750.PLATT_A_FITTED, c750.PLATT_B_MIN),
            places=12,
        )

    def test_monotone_increasing_in_p(self):
        grid = [i / 200.0 for i in range(0, 201)]
        for a in (0.7, 1.0, 1.246, 1.3):
            for b in (-0.25, 0.0, 0.25):
                vals = [c750.platt_calibrate(p, a=a, b=b) for p in grid]
                for i in range(1, len(vals)):
                    self.assertGreaterEqual(vals[i], vals[i - 1])

    def test_output_stays_in_unit_interval_and_handles_edges(self):
        for p in (0.0, 1.0, 0.001, 0.999):
            out = c750.platt_calibrate(p)
            self.assertTrue(math.isfinite(out))
            self.assertGreaterEqual(out, 0.0)
            self.assertLessEqual(out, 1.0)
        self.assertLess(c750.platt_calibrate(0.0), c750.platt_calibrate(0.001))
        self.assertGreater(c750.platt_calibrate(1.0), c750.platt_calibrate(0.999))

    def test_invalid_inputs_are_rejected(self):
        for bad in (float("nan"), float("inf"), -0.1, 1.1, "0.5", True, None):
            with self.assertRaises(ValueError):
                c750.platt_calibrate(bad)
        with self.assertRaises(ValueError):
            c750.platt_calibrate(0.5, a=float("nan"))
        with self.assertRaises(ValueError):
            c750.platt_calibrate(0.5, b="x")

    def test_bounds_validation(self):
        with self.assertRaises(ValueError):
            c750.clip_platt_params(1.0, 0.0, a_bounds=(1.3, 0.7))
        with self.assertRaises(ValueError):
            c750.clip_platt_params(1.0, 0.0, a_bounds=(0.0, 1.3))
        with self.assertRaises(ValueError):
            c750.clip_platt_params(1.0, 0.0, b_bounds=(0.3, -0.3))
        with self.assertRaises(ValueError):
            c750.clip_platt_params(1.0, 0.0, a_bounds=(0.7,))
        with self.assertRaises(ValueError):
            c750.clip_platt_params(1.0, 0.0, b_bounds="bad")

    def test_clip_platt_params_returns_bounded_tuple(self):
        self.assertEqual(c750.clip_platt_params(5.0, -5.0), (1.3, -0.25))
        self.assertEqual(c750.clip_platt_params(1.0, 0.1), (1.0, 0.1))


# ===========================================================================
# 4. Extremal cap
# ===========================================================================


class TestExtremalCap(unittest.TestCase):
    def test_conservative_cap_clips_to_002_098(self):
        self.assertEqual(c750.extremal_cap(0.001), 0.02)
        self.assertEqual(c750.extremal_cap(0.98), 0.98)
        self.assertEqual(c750.extremal_cap(0.999), 0.98)
        self.assertEqual(c750.extremal_cap(0.5), 0.5)
        self.assertEqual(c750.extremal_cap(0.0), 0.02)
        self.assertEqual(c750.extremal_cap(1.0), 0.98)

    def test_stress_cap_clips_to_005_095(self):
        self.assertEqual(c750.extremal_cap(0.01, cap=0.05), 0.05)
        self.assertEqual(c750.extremal_cap(0.99, cap=0.05), 0.95)
        self.assertEqual(c750.extremal_cap(0.5, cap=0.05), 0.5)

    def test_cap_validation(self):
        for bad in (0.0, 0.5, 0.6, -0.02, float("nan"), float("inf"), "0.02", True):
            with self.assertRaises(ValueError):
                c750.validate_cap(bad)
            with self.assertRaises(ValueError):
                c750.extremal_cap(0.5, cap=bad)

    def test_invalid_probability_is_rejected(self):
        for bad in (float("nan"), -0.01, 1.01, "0.5", None):
            with self.assertRaises(ValueError):
                c750.extremal_cap(bad)

    def test_resolve_cap_aliases(self):
        self.assertEqual(c750.resolve_cap("conservative"), 0.02)
        self.assertEqual(c750.resolve_cap("default"), 0.02)
        self.assertEqual(c750.resolve_cap("stress"), 0.05)
        self.assertEqual(c750.resolve_cap("overconfidence"), 0.05)
        self.assertEqual(c750.resolve_cap("0.02"), 0.02)
        self.assertEqual(c750.resolve_cap("0.05"), 0.05)
        self.assertEqual(c750.resolve_cap("0.03"), 0.03)
        self.assertEqual(c750.resolve_cap(0.04), 0.04)
        self.assertEqual(c750.resolve_cap(" Stress "), 0.05)
        for bad in ("nope", "0", "0.5", "nan", 0.0, 0.5):
            with self.assertRaises(ValueError):
                c750.resolve_cap(bad)


# ===========================================================================
# 5. Full calibrate_750 pipeline
# ===========================================================================


class TestCalibrate750(unittest.TestCase):
    def test_matches_manual_composition(self):
        for ev, br in ((0.2031, 0.45), (0.36, 0.8), (0.9, 0.2), (0.05, 0.7), (0.5, 0.5)):
            final, audit = c750.calibrate_750(ev, br)
            self.assertAlmostEqual(audit["blended"], expected_ridge(br, ev), places=12)
            self.assertAlmostEqual(audit["after_platt"], expected_platt(audit["blended"]), places=12)
            self.assertAlmostEqual(final, expected_full(ev, br, cap=0.02), places=12)
            self.assertEqual(audit["final"], final)

    def test_audit_structure_and_constants(self):
        final, audit = c750.calibrate_750(0.3, 0.6)
        self.assertEqual(audit["layer"], c750.LAYER_NAME)
        self.assertEqual(audit["evidence"], 0.3)
        self.assertEqual(audit["base_rate"], 0.6)
        self.assertEqual(audit["ridge"]["intercept"], -1.227)
        self.assertEqual(audit["ridge"]["beta_base_rate"], 0.484)
        self.assertEqual(audit["ridge"]["beta_evidence"], 0.992)
        self.assertEqual(audit["ridge"]["l2"], 1.0)
        self.assertEqual(audit["ridge"]["fit_n"], 2050)
        self.assertEqual(audit["platt"]["a"], 1.246)
        self.assertEqual(audit["platt"]["b"], -0.25)
        self.assertEqual(audit["platt"]["a_bounds"], [0.7, 1.3])
        self.assertEqual(audit["platt"]["b_bounds"], [-0.25, 0.25])
        self.assertEqual(audit["cap"], 0.02)
        self.assertEqual(audit["final"], final)
        # audit must be JSON serializable (it lands in the JSONL report)
        self.assertIsInstance(json.loads(json.dumps(audit)), dict)

    def test_output_is_bounded_by_cap(self):
        grid = [i / 20.0 for i in range(0, 21)]
        for cap in (0.02, 0.05):
            for ev in grid:
                for br in grid:
                    final, _ = c750.calibrate_750(ev, br, cap=cap)
                    self.assertGreaterEqual(final, cap - 1e-15)
                    self.assertLessEqual(final, 1.0 - cap + 1e-15)

    def test_extreme_inputs_hit_the_cap(self):
        lo, _ = c750.calibrate_750(0.0, 0.5)
        hi, _ = c750.calibrate_750(1.0, 0.5)
        self.assertEqual(lo, 0.02)
        self.assertEqual(hi, 0.98)
        lo_s, _ = c750.calibrate_750(0.0, 0.5, cap=0.05)
        hi_s, _ = c750.calibrate_750(1.0, 0.5, cap=0.05)
        self.assertEqual(lo_s, 0.05)
        self.assertEqual(hi_s, 0.95)

    def test_stress_cap_pulls_extremes_inward(self):
        # same evidence/base_rate where the conservative cap binds at 0.98
        cons, _ = c750.calibrate_750(1.0, 0.99, cap=0.02)
        stress, _ = c750.calibrate_750(1.0, 0.99, cap=0.05)
        self.assertEqual(cons, 0.98)
        self.assertEqual(stress, 0.95)
        cons_lo, _ = c750.calibrate_750(0.0, 0.01, cap=0.02)
        stress_lo, _ = c750.calibrate_750(0.0, 0.01, cap=0.05)
        self.assertEqual(cons_lo, 0.02)
        self.assertEqual(stress_lo, 0.05)

    def test_monotone_increasing_in_evidence_and_base_rate(self):
        grid = [i / 100.0 for i in range(0, 101)]
        for br in (0.1, 0.5, 0.9):
            vals = [c750.calibrate_750(ev, br)[0] for ev in grid]
            for i in range(1, len(vals)):
                self.assertGreaterEqual(vals[i], vals[i - 1])
        for ev in (0.1, 0.5, 0.9):
            vals = [c750.calibrate_750(ev, br)[0] for br in grid]
            for i in range(1, len(vals)):
                self.assertGreaterEqual(vals[i], vals[i - 1])

    def test_use_platt_false_is_ridge_blend_plus_cap(self):
        final, audit = c750.calibrate_750(0.3, 0.6, use_platt=False)
        blended = expected_ridge(0.6, 0.3)
        self.assertIsNone(audit["platt"])
        self.assertEqual(audit["after_platt"], blended)
        self.assertEqual(audit["final"], min(max(blended, 0.02), 0.98))
        self.assertEqual(final, audit["final"])

    def test_custom_platt_params_are_clipped_in_audit(self):
        final, audit = c750.calibrate_750(0.5, 0.5, platt_a=3.0, platt_b=-2.0)
        self.assertEqual(audit["platt"]["a"], 1.3)
        self.assertEqual(audit["platt"]["b"], -0.25)
        self.assertAlmostEqual(audit["after_platt"], expected_platt(audit["blended"], a=1.3, b=-0.25), places=12)
        self.assertEqual(final, min(max(audit["after_platt"], 0.02), 0.98))

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            c750.calibrate_750(float("nan"), 0.5)
        with self.assertRaises(ValueError):
            c750.calibrate_750(0.5, float("nan"))
        with self.assertRaises(ValueError):
            c750.calibrate_750(1.5, 0.5)
        with self.assertRaises(ValueError):
            c750.calibrate_750(0.5, -0.1)
        with self.assertRaises(ValueError):
            c750.calibrate_750(0.5, 0.5, cap=0.5)
        with self.assertRaises(ValueError):
            c750.calibrate_750(True, 0.5)

    def test_fixture_example_numbers(self):
        # Dry-run fixture binary 47101: p0=0.45, guarded ensemble=0.203146.
        final, audit = c750.calibrate_750(0.2031459694324653, 0.45)
        self.assertAlmostEqual(audit["blended"], 0.064168, places=5)
        self.assertAlmostEqual(audit["after_platt"], 0.026878, places=5)
        self.assertAlmostEqual(final, 0.026878, places=5)


# ===========================================================================
# 6. Config toggle
# ===========================================================================


class TestCalibration750Config(unittest.TestCase):
    def test_default_is_off_and_conservative(self):
        cfg = c750.Calibration750Config()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.cap, 0.02)
        self.assertTrue(cfg.use_platt)
        self.assertEqual(cfg.to_dict(), {"enabled": False, "cap": 0.02, "use_platt": True})

    def test_stress_config_and_roundtrip(self):
        cfg = c750.Calibration750Config(enabled=True, cap=0.05, use_platt=True)
        data = cfg.to_dict()
        self.assertEqual(data, {"enabled": True, "cap": 0.05, "use_platt": True})
        self.assertEqual(c750.Calibration750Config.from_dict(data), cfg)

    def test_invalid_config_values_raise(self):
        with self.assertRaises(ValueError):
            c750.Calibration750Config(cap=0.0)
        with self.assertRaises(ValueError):
            c750.Calibration750Config(cap=0.5)
        with self.assertRaises(ValueError):
            c750.Calibration750Config(cap=float("nan"))
        with self.assertRaises(ValueError):
            c750.Calibration750Config(enabled="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            c750.Calibration750Config(use_platt=1)  # type: ignore[arg-type]

    def test_config_is_immutable(self):
        cfg = c750.Calibration750Config()
        with self.assertRaises(Exception):
            cfg.enabled = True  # type: ignore[misc]


# ===========================================================================
# 7. main.py integration (optional layer, default off, backward compatible)
# ===========================================================================


class TestMainIntegration(_TempDirCase):
    def test_parser_defaults_keep_layer_off(self):
        args = mm.build_parser().parse_args([])
        self.assertFalse(args.calibration_750)
        self.assertEqual(args.calibration_750_cap, 0.02)

    def test_parser_accepts_flag_and_caps(self):
        args = mm.build_parser().parse_args(["--calibration-750", "--calibration-750-cap", "0.05"])
        self.assertTrue(args.calibration_750)
        self.assertEqual(args.calibration_750_cap, 0.05)
        stress = mm.build_parser().parse_args(["--calibration-750", "--calibration-750-cap", "stress"])
        self.assertEqual(stress.calibration_750_cap, 0.05)
        cons = mm.build_parser().parse_args(["--calibration-750", "--calibration-750-cap", "conservative"])
        self.assertEqual(cons.calibration_750_cap, 0.02)

    def test_parser_rejects_invalid_caps(self):
        for bad in ("0", "-0.01", "0.5", "1.0", "abc", "nan"):
            with self.assertRaises(SystemExit):
                mm.build_parser().parse_args(["--calibration-750", "--calibration-750-cap", bad])

    def test_default_pipeline_unchanged_and_records_layer_off(self):
        outcome = self.run_pipeline(["--out", self.out])
        records = read_jsonl(self.out)
        self.assertEqual(outcome["summary"]["calibration_750"], {"enabled": False, "cap": 0.02, "use_platt": True})
        binaries = [r for r in records if r["type"] == "binary"]
        self.assertEqual([r["question_id"] for r in binaries], list(BINARY_IDS))
        for r in binaries:
            self.assertIsNone(r["calibration_750"])
            # default: payload is exactly the guardrail output (backward compatible)
            self.assertEqual(r["payload"]["probability_yes"], r["guardrail"]["final"])
        for r in records:
            if r["type"] != "binary":
                self.assertIsNone(r["calibration_750"])

    def test_flag_applies_750_layer_to_binary_only(self):
        base_out = os.path.join(self.tmpdir, "base.jsonl")
        cal_out = os.path.join(self.tmpdir, "cal.jsonl")
        base_outcome = self.run_pipeline(["--out", base_out])
        cal_outcome = self.run_pipeline(["--calibration-750", "--out", cal_out])
        self.assertEqual(cal_outcome["summary"]["calibration_750"], {"enabled": True, "cap": 0.02, "use_platt": True})
        base_records = {r["question_id"]: r for r in read_jsonl(base_out)}
        cal_records = {r["question_id"]: r for r in read_jsonl(cal_out)}

        for qid in BINARY_IDS:
            b, c = base_records[qid], cal_records[qid]
            cal = c["calibration_750"]
            self.assertIsInstance(cal, dict)
            self.assertTrue(cal["enabled"])
            self.assertTrue(cal["applied"])
            self.assertEqual(cal["evidence"], b["guardrail"]["final"])
            self.assertEqual(cal["base_rate"], b["p0"])
            self.assertEqual(cal["baseline_guardrail_final"], b["guardrail"]["final"])
            expected, _ = c750.calibrate_750(b["guardrail"]["final"], b["p0"], cap=0.02)
            self.assertAlmostEqual(cal["final"], expected, places=12)
            self.assertAlmostEqual(c["payload"]["probability_yes"], expected, places=12)
            self.assertAlmostEqual(c["payload"]["probability_yes"], cal["final"], places=12)
            self.assertTrue(c["validation"]["ok"])
            # guardrail baseline is preserved untouched for the shadow comparison
            self.assertEqual(c["guardrail"], b["guardrail"])
            self.assertEqual(c["aggregate"], b["aggregate"])

        for qid in OTHER_IDS:
            self.assertIsNone(cal_records[qid]["calibration_750"])
            self.assertEqual(cal_records[qid]["payload"], base_records[qid]["payload"])
            self.assertEqual(cal_records[qid]["guardrail"], base_records[qid]["guardrail"])

        self.assertEqual(cal_outcome["summary"]["validated_payloads"], 6)
        self.assertEqual(cal_outcome["summary"]["submitted"], 0)
        self.assertEqual(
            cal_outcome["summary"]["request_counts"], base_outcome["summary"]["request_counts"]
        )
        # the two binary values actually changed under the layer
        for qid in BINARY_IDS:
            self.assertNotAlmostEqual(
                cal_records[qid]["payload"]["probability_yes"],
                base_records[qid]["payload"]["probability_yes"],
                places=6,
            )

    def test_stress_cap_run_bounds_and_values(self):
        cal_out = os.path.join(self.tmpdir, "cal_stress.jsonl")
        self.run_pipeline(["--calibration-750", "--calibration-750-cap", "0.05", "--out", cal_out])
        records = read_jsonl(cal_out)
        for r in records:
            if r["type"] == "binary":
                p = r["payload"]["probability_yes"]
                self.assertGreaterEqual(p, 0.05)
                self.assertLessEqual(p, 0.95)
                self.assertEqual(r["calibration_750"]["cap"], 0.05)
                expected, _ = c750.calibrate_750(r["guardrail"]["final"], r["p0"], cap=0.05)
                self.assertAlmostEqual(p, expected, places=12)
        # fixture 47101: after_platt 0.0650 stays inside the cap bounds after
        # the P-1 roster change (slot 1 = nvidia/nemotron-3.5-super-vl:free,
        # 2026-12-24); the dry-run forecasts are model-name hashed, so this
        # anchor value is the deterministic 0.05-cap result for the new roster.
        rec = [r for r in records if r["question_id"] == 47101][0]
        self.assertAlmostEqual(rec["payload"]["probability_yes"], 0.06501369317183237, places=12)
        self.assertAlmostEqual(rec["calibration_750"]["after_platt"], 0.06501369317183237, places=12)

    def test_cap_without_flag_does_not_enable_layer(self):
        base_out = os.path.join(self.tmpdir, "base.jsonl")
        cap_out = os.path.join(self.tmpdir, "cap_only.jsonl")
        self.run_pipeline(["--out", base_out])
        outcome = self.run_pipeline(["--calibration-750-cap", "0.05", "--out", cap_out])
        self.assertEqual(outcome["summary"]["calibration_750"], {"enabled": False, "cap": 0.05, "use_platt": True})
        base_records = read_jsonl(base_out)
        cap_records = read_jsonl(cap_out)
        for b, c in zip(base_records, cap_records):
            self.assertIsNone(c["calibration_750"])
            self.assertEqual(c["payload"], b["payload"])

    def test_missing_base_rate_skips_layer_and_keeps_guardrail_value(self):
        gate, metaculus, openrouter, asknews = direct_adapters(25.0)
        question = fixture_questions_by_id()[47101]
        record = mm.process_question(
            question,
            run_id="testrun",
            dry_run=True,
            as_of="2026-12-28",
            research_hint="brief",
            gate=gate,
            metaculus=metaculus,
            openrouter=openrouter,
            asknews=asknews,
            dry_llm=NoForecastLLM(bad_kind="base_rate"),
            cal_750=c750.Calibration750Config(enabled=True),
        )
        self.assertIsNone(record["p0"])
        self.assertFalse(record["skipped"])
        cal = record["calibration_750"]
        self.assertIsInstance(cal, dict)
        self.assertTrue(cal["enabled"])
        self.assertFalse(cal["applied"])
        self.assertEqual(cal["reason"], "base_rate_missing")
        self.assertEqual(cal["cap"], 0.02)
        self.assertEqual(record["payload"]["probability_yes"], record["guardrail"]["final"])
        self.assertEqual(cal["final"], record["guardrail"]["final"])
        self.assertTrue(record["validation"]["ok"])

    def test_process_question_default_is_backward_compatible(self):
        gate, metaculus, openrouter, asknews = direct_adapters(25.0)
        question = fixture_questions_by_id()[47101]
        kwargs = dict(
            run_id="testrun",
            dry_run=True,
            as_of="2026-12-28",
            research_hint="brief",
            gate=gate,
            metaculus=metaculus,
            openrouter=openrouter,
            asknews=asknews,
            dry_llm=mm.DryRunLLM(),
        )
        rec_default = mm.process_question(question, **kwargs)
        rec_disabled = mm.process_question(
            question, cal_750=c750.Calibration750Config(enabled=False), **kwargs
        )
        self.assertIsNone(rec_default["calibration_750"])
        self.assertEqual(rec_default["payload"], rec_disabled["payload"])
        self.assertEqual(rec_default["guardrail"], rec_disabled["guardrail"])

    def test_comment_includes_750_line_only_when_enabled(self):
        cal_out = os.path.join(self.tmpdir, "cal.jsonl")
        base_out = os.path.join(self.tmpdir, "base.jsonl")
        self.run_pipeline(["--calibration-750", "--out", cal_out])
        self.run_pipeline(["--out", base_out])
        cal_records = read_jsonl(cal_out)
        base_records = read_jsonl(base_out)
        question = fixture_questions_by_id()[47101]
        cal_rec = [r for r in cal_records if r["question_id"] == 47101][0]
        base_rec = [r for r in base_records if r["question_id"] == 47101][0]
        cal_comment = mm.build_comment(cal_rec, question)
        base_comment = mm.build_comment(base_rec, question)
        self.assertIn("750 calibration:", cal_comment)
        self.assertIn("platt=(a=1.246, b=-0.25)", cal_comment)
        self.assertIn("cap=0.02", cal_comment)
        self.assertNotIn("750 calibration", base_comment)
        # non-binary comments are unaffected
        mc_question = fixture_questions_by_id()[47103]
        mc_cal = [r for r in cal_records if r["question_id"] == 47103][0]
        mc_base = [r for r in base_records if r["question_id"] == 47103][0]
        self.assertEqual(mm.build_comment(mc_cal, mc_question), mm.build_comment(mc_base, mc_question))
        # skipped layer line
        skipped_rec = dict(cal_rec)
        skipped_rec["calibration_750"] = {
            "enabled": True,
            "applied": False,
            "reason": "base_rate_missing",
            "final": cal_rec["guardrail"]["final"],
        }
        self.assertIn("750 calibration: skipped (reason=base_rate_missing)", mm.build_comment(skipped_rec, question))

    def test_report_json_roundtrip_keeps_calibration_audit(self):
        cal_out = os.path.join(self.tmpdir, "cal.jsonl")
        self.run_pipeline(["--calibration-750", "--out", cal_out])
        with open(cal_out, "r", encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh if line.strip()]
        rec = [r for r in lines if r["type"] == "binary"][0]
        cal = rec["calibration_750"]
        for key in ("layer", "evidence", "base_rate", "ridge", "blended", "platt", "after_platt", "cap", "final"):
            self.assertIn(key, cal)
        self.assertEqual(cal["platt"]["a"], 1.246)
        self.assertEqual(cal["platt"]["b"], -0.25)

    def test_live_path_submits_the_calibrated_probability(self):
        question = fixture_questions_by_id()[47101]

        def run(enabled):
            gate = bg.BudgetGate(limit_remaining_usd=None)  # tier C: 1 forecaster, 1 base-rate call
            openrouter = StubLiveOpenRouter(gate)
            metaculus = RecordingMetaculus()
            record = mm.process_question(
                question,
                run_id="live750",
                dry_run=False,
                as_of="2026-12-28",
                research_hint=None,
                gate=gate,
                metaculus=metaculus,
                openrouter=openrouter,
                asknews=ad.AskNewsAdapter(dry_run=True, gate=gate),
                dry_llm=mm.DryRunLLM(),
                cal_750=c750.Calibration750Config(enabled=enabled),
            )
            return record, metaculus

        base_rec, base_met = run(False)
        cal_rec, cal_met = run(True)
        self.assertTrue(base_rec["submitted"])
        self.assertTrue(cal_rec["submitted"])
        self.assertEqual(len(base_met.submitted), 1)
        self.assertEqual(len(cal_met.submitted), 1)

        baseline_value = base_met.submitted[0]["forecast"]
        self.assertEqual(baseline_value, base_rec["guardrail"]["final"])
        self.assertIsNone(base_rec["calibration_750"])

        expected, _ = c750.calibrate_750(baseline_value, 0.4, cap=0.02)
        self.assertAlmostEqual(cal_met.submitted[0]["forecast"], expected, places=12)
        self.assertAlmostEqual(cal_rec["payload"]["probability_yes"], expected, places=12)
        self.assertAlmostEqual(cal_rec["calibration_750"]["final"], expected, places=12)
        self.assertEqual(cal_rec["calibration_750"]["baseline_guardrail_final"], baseline_value)
        # the private comment passed to submit_forecast carries the 750 line
        comment = cal_met.submitted[0]["kwargs"].get("comment") or ""
        self.assertIn("750 calibration:", comment)
        self.assertNotIn("750 calibration", base_met.submitted[0]["kwargs"].get("comment") or "")
        # the submitted value is still a valid Metaculus binary payload
        ok, reasons = ad.validate_forecast_payload(cal_rec["payload"], question)
        self.assertTrue(ok, reasons)


# ===========================================================================
# 8. File hygiene
# ===========================================================================


class TestCalibration750Hygiene(unittest.TestCase):
    def test_files_are_ascii_only(self):
        for name in ("calibration_750.py", "test_calibration_750.py"):
            with open(os.path.join(_HERE, name), "r", encoding="utf-8") as fh:
                text = fh.read()
            bad = [(i, ch) for i, ch in enumerate(text) if ord(ch) > 127]
            self.assertEqual(bad, [], f"{name} contains non-ASCII characters: {bad[:5]}")

    def test_calibration_module_imports_only_stdlib_and_guardrails(self):
        with open(os.path.join(_HERE, "calibration_750.py"), "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        allowed = {"__future__", "math", "dataclasses", "typing", "guardrails"}
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module.split(".")[0])
        self.assertEqual(imported - allowed, set())

    def test_public_api_present(self):
        for attr in (
            "ridge_blend",
            "platt_calibrate",
            "extremal_cap",
            "calibrate_750",
            "clip_platt_params",
            "validate_cap",
            "resolve_cap",
            "Calibration750Config",
        ):
            self.assertTrue(hasattr(c750, attr), attr)
        for attr in ("cal750", "DEFAULT_CALIBRATION_750_CAP", "DEFAULT_CALIBRATION_750_ENABLED"):
            self.assertTrue(hasattr(mm, attr), attr)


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
