#!/usr/bin/env python3
"""Offline unit tests for the robust v2 aggregation candidates (aggregate.py / main.py).

Pure Python 3 standard library. No network, no tokens, no external calls.

Run:
    python3 test_ensemble_v2.py

Exits 0 only when every test passes (prints "100% PASS").
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import aggregate as agg  # noqa: E402
import guardrails as gr  # noqa: E402
import main as mm  # noqa: E402

PCTS = (10.0, 20.0, 40.0, 60.0, 80.0, 90.0)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_records(argv):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "report.jsonl")
        args = mm.build_parser().parse_args(list(argv) + ["--out", out])
        outcome = mm.run_pipeline(args, env={})
        records = read_jsonl(out) if os.path.exists(out) else outcome["records"]
    return outcome, records


class TestTrimmedLogPool(unittest.TestCase):
    def test_drops_runaway(self):
        p, audit = agg.trimmed_log_pool([0.99, 0.20, 0.20])
        self.assertAlmostEqual(p, 0.20, places=9)
        self.assertEqual(audit["dropped"], [0])

    def test_consistent_models_match_log_pool(self):
        preds = [0.20, 0.25, 0.30]
        p, audit = agg.trimmed_log_pool(preds)
        self.assertEqual(audit["dropped"], [])
        self.assertAlmostEqual(p, agg.log_pool(preds), places=12)

    def test_small_n(self):
        self.assertAlmostEqual(agg.trimmed_log_pool([0.2, 0.8])[0], 0.5, places=12)
        self.assertAlmostEqual(agg.trimmed_log_pool([0.3])[0], 0.3, places=12)
        with self.assertRaises(ValueError):
            agg.trimmed_log_pool([])


class TestAdaptiveBinaryPool(unittest.TestCase):
    def test_single_model_shrinks(self):
        p, audit = agg.adaptive_binary_pool([0.95])
        self.assertEqual(audit["path"], "single")
        self.assertAlmostEqual(p, gr.sigmoid(agg.SINGLE_MODEL_SHRINK * gr.logit(0.95)), places=12)

    def test_two_model_conflict(self):
        _, audit = agg.adaptive_binary_pool([0.05, 0.95])
        self.assertEqual(audit["shrink"], agg.CONFLICT_SHRINK)
        _, audit2 = agg.adaptive_binary_pool([0.45, 0.60])
        self.assertEqual(audit2["shrink"], 1.0)

    def test_three_model_disagreement(self):
        _, a1 = agg.adaptive_binary_pool([0.30, 0.32, 0.34])
        _, a2 = agg.adaptive_binary_pool([0.10, 0.30, 0.55])
        self.assertEqual(a1["shrink"], 1.0)
        self.assertLess(a2["shrink"], 1.0)
        p, a3 = agg.adaptive_binary_pool([0.99, 0.20, 0.20])
        self.assertEqual(a3["dropped"], [0])
        self.assertAlmostEqual(p, 0.20, places=9)

    def test_candidates_record(self):
        c = agg.binary_candidates([0.99, 0.20, 0.20])
        for key in ("linear", "median", "log", "trimmed_log", "adaptive", "logit_sd", "n"):
            self.assertIn(key, c)
        self.assertEqual(c["n"], 3)
        self.assertAlmostEqual(c["median"], 0.20, places=12)
        self.assertAlmostEqual(c["adaptive"], 0.20, places=12)


class TestRobustNumericPool(unittest.TestCase):
    @staticmethod
    def _fc(med, width):
        sig = width / (2.0 * 1.2815515655446004)
        return [(p, med + statistics_normal_inv(p / 100.0) * sig) for p in PCTS]

    def test_drops_far_median_model(self):
        fc = [self._fc(50, 20), self._fc(52, 20), self._fc(300, 14)]
        out = agg.robust_numeric_pool(fc, 0.0, 400.0, trim_mult=1.0, w=1.25)
        self.assertEqual(out["dropped"], [2])
        self.assertEqual(out["audit"]["trim"]["kept"], [0, 1])
        ok, reasons = gr.validate_numeric(out["cdf"])
        self.assertTrue(ok, reasons)
        self.assertEqual(len(out["cdf"]), 201)

    def test_no_trim_when_consistent(self):
        fc = [self._fc(48, 20), self._fc(52, 20), self._fc(50, 22)]
        out = agg.robust_numeric_pool(fc, 0.0, 100.0, trim_mult=1.0, w=1.25)
        self.assertEqual(out["dropped"], [])
        res = agg.aggregate_numeric(fc, 0.0, 100.0, method="mean")
        ref = gr.guard_numeric(res["percentiles"], 0.0, 100.0, w=1.25)
        for a, b in zip(out["cdf"], ref["cdf"]):
            self.assertAlmostEqual(a, b, places=12)

    def test_two_models_never_trim(self):
        out = agg.robust_numeric_pool([self._fc(50, 20), self._fc(80, 20)], 0.0, 100.0)
        self.assertEqual(out["dropped"], [])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            agg.robust_numeric_pool([], 0.0, 100.0)


def statistics_normal_inv(p):
    """Standard normal inverse CDF (Acklam-free: bisection on erf, stdlib only)."""
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class TestMainWiring(unittest.TestCase):
    def test_default_unchanged_and_shadow_candidates_recorded(self):
        outcome, records = run_records([])
        self.assertEqual(outcome["summary"]["binary_aggregate"], "linear")
        self.assertEqual(outcome["summary"]["numeric_aggregate"], "mean")
        binary = [r for r in records if r["type"] == "binary"]
        self.assertTrue(binary)
        for rec in binary:
            self.assertEqual(rec["aggregate"]["method"], "linear")
            self.assertIn("candidates", rec["aggregate"])
            for key in ("linear", "median", "log", "trimmed_log", "adaptive"):
                self.assertIn(key, rec["aggregate"]["candidates"])
            self.assertTrue(rec["validation"]["ok"])

    def test_adaptive_flag_changes_only_binary_payload(self):
        _, base = run_records([])
        _, adapt = run_records(["--binary-aggregate", "adaptive"])
        base_by_id = {r["question_id"]: r for r in base}
        adapt_by_id = {r["question_id"]: r for r in adapt}
        changed_binary = 0
        for qid, b in base_by_id.items():
            a = adapt_by_id[qid]
            if b["type"] == "binary":
                self.assertEqual(a["aggregate"]["method"], "adaptive")
                if a["payload"]["probability_yes"] != b["payload"]["probability_yes"]:
                    changed_binary += 1
                self.assertTrue(a["validation"]["ok"])
            else:
                self.assertEqual(a["payload"], b["payload"])
        self.assertGreater(changed_binary, 0)

    def test_median_and_log_flags(self):
        for method in ("median", "log", "trimmed_log"):
            _, records = run_records(["--binary-aggregate", method])
            binary = [r for r in records if r["type"] == "binary"]
            self.assertTrue(all(r["aggregate"]["method"] == method for r in binary), method)
            self.assertTrue(all(r["validation"]["ok"] for r in binary), method)

    def test_robust_numeric_flag(self):
        _, records = run_records(["--numeric-aggregate", "robust_mean"])
        numeric = [r for r in records if r["type"] == "numeric"]
        self.assertTrue(numeric)
        for rec in numeric:
            self.assertEqual(rec["aggregate"]["method"], "robust_mean")
            self.assertIn("trim", rec["aggregate"])
            self.assertTrue(rec["validation"]["ok"])

    def test_comma_separator_numeric_parsing(self):
        text = "P10: 1,000\nP20: 2,000\nP40: 4,000\nP60: 6,000\nP80: 8,000\nP90: 10,000"
        pairs = mm.parse_percentile_response(text)
        self.assertEqual([v for _, v in pairs], [1000.0, 2000.0, 4000.0, 6000.0, 8000.0, 10000.0])
        mixed = "P10: 12,345.6\nP20: 20000\nP40: 25000\nP60: 30000\nP80: 35000\nP90: 40000"
        self.assertAlmostEqual(mm.parse_percentile_response(mixed)[0][1], 12345.6, places=9)
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_percentile_response(text.replace("P10: 1,000", "P10: 1e3"))

    def test_unknown_method_rejected_by_cli(self):
        with self.assertRaises(SystemExit):
            mm.build_parser().parse_args(["--binary-aggregate", "bogus"])


class TestModuleHygiene(unittest.TestCase):
    def test_new_files_ascii(self):
        for name in ("aggregate.py", "main.py", "test_ensemble_v2.py"):
            with open(os.path.join(_HERE, name), "r", encoding="utf-8") as fh:
                text = fh.read()
            bad = [(i, ch) for i, ch in enumerate(text) if ord(ch) > 127]
            self.assertEqual(bad, [], f"{name}: {bad[:5]}")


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
