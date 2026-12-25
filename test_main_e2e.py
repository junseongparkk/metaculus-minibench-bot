#!/usr/bin/env python3
"""Offline end-to-end tests for main.py and the 6-question mock fixture.

Pure Python 3 standard library only. No network, no tokens, no external calls:
every test runs against the mock fixture and the adapters' dry-run mode.

Run:
    python3 test_main_e2e.py

Exits 0 only when every test passes (prints "100% PASS").
"""

from __future__ import annotations

import ast
import bisect
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import adapters as ad  # noqa: E402
import budget_gate as bg  # noqa: E402
import guardrails as gr  # noqa: E402
import main as mm  # noqa: E402

FIXTURE = mm.DEFAULT_FIXTURE_PATH
EXPECTED_IDS = [47101, 47102, 47103, 47104, 47105, 47106]
EXPECTED_TYPES = {
    47101: "binary",
    47102: "binary",
    47103: "multiple_choice",
    47104: "multiple_choice",
    47105: "numeric",
    47106: "numeric",
}


# ===========================================================================
# Helpers
# ===========================================================================


def load_fixture_payload():
    with open(FIXTURE, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fixture_questions_by_id():
    loaded = mm.load_fixture(FIXTURE)
    return {q["id"]: q for q in loaded["questions"]}


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_cli(argv, env=None):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        rc = mm.main(argv, env=env)
    return rc, stdout.getvalue(), stderr.getvalue()


def run_pipeline_for(argv, env=None):
    args = mm.build_parser().parse_args(argv)
    return mm.run_pipeline(args, env)


def write_mutated_fixture(directory, mutate, name="fixture.json"):
    payload = load_fixture_payload()
    mutate(payload)
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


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


class _TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmp.name
        self.out = os.path.join(self.tmpdir, "report.jsonl")

    def tearDown(self):
        self._tmp.cleanup()


# ===========================================================================
# 1. Fixture integrity
# ===========================================================================


class TestFixtureIntegrity(unittest.TestCase):
    def test_fixture_file_exists_and_is_ascii_only(self):
        self.assertTrue(os.path.isfile(FIXTURE), FIXTURE)
        with open(FIXTURE, "rb") as fh:
            raw = fh.read()
        bad = [(i, b) for i, b in enumerate(raw) if b > 127]
        self.assertEqual(bad, [], f"fixture contains non-ASCII bytes: {bad[:5]}")
        self.assertIsInstance(json.loads(raw.decode("utf-8")), dict)

    def test_fixture_has_six_questions_two_per_type(self):
        loaded = mm.load_fixture(FIXTURE)
        questions = loaded["questions"]
        self.assertEqual(len(questions), 6)
        self.assertEqual([q["id"] for q in questions], EXPECTED_IDS)
        types = [q["type"] for q in questions]
        self.assertEqual(types.count("binary"), 2)
        self.assertEqual(types.count("multiple_choice"), 2)
        self.assertEqual(types.count("numeric"), 2)
        self.assertEqual(load_fixture_payload()["count"], 6)
        self.assertEqual(len(load_fixture_payload()["results"]), 6)

    def test_fixture_questions_pass_adapter_schema_validation(self):
        loaded = mm.load_fixture(FIXTURE)
        for question in loaded["questions"]:
            ok, reasons = ad.validate_question_payload(question, require_open=True)
            self.assertTrue(ok, f"{question['id']}: {reasons}")
            self.assertEqual(question["status"], "open")
            self.assertEqual(question["type"], EXPECTED_TYPES[question["id"]])

    def test_fixture_shapes_by_type(self):
        questions = fixture_questions_by_id()
        for qid in (47103, 47104):
            q = questions[qid]
            self.assertEqual(q["type"], "multiple_choice")
            self.assertGreaterEqual(len(q["options"]), 2)
            self.assertEqual(len(set(q["options"])), len(q["options"]))
        q_open = questions[47105]
        self.assertEqual((q_open["range_min"], q_open["range_max"]), (5000.0, 9000.0))
        self.assertTrue(q_open["open_lower_bound"])
        self.assertTrue(q_open["open_upper_bound"])
        q_closed = questions[47106]
        self.assertEqual((q_closed["range_min"], q_closed["range_max"]), (0.0, 30.0))
        self.assertFalse(q_closed["open_lower_bound"])
        self.assertTrue(q_closed["open_upper_bound"])

    def test_fixture_meta_and_research_blocks(self):
        loaded = mm.load_fixture(FIXTURE)
        self.assertEqual(loaded["meta"]["as_of"], "2026-12-28")
        self.assertEqual(loaded["meta"]["limit_remaining_usd"], 25.0)
        self.assertEqual(sorted(loaded["mock_research"].keys()), EXPECTED_IDS)
        for qid, brief in loaded["mock_research"].items():
            self.assertTrue(brief.startswith("Mock AskNews brief:"), (qid, brief[:40]))
            self.assertGreater(len(brief), 50)

    def test_fixture_posts_keep_post_and_question_ids_separate(self):
        loaded = mm.load_fixture(FIXTURE)
        for question in loaded["questions"]:
            self.assertIsInstance(question["post_id"], int)
            self.assertNotEqual(question["post_id"], question["id"])
            self.assertTrue(question["page_url"].startswith("https://www.metaculus.com/questions/"))

    def test_load_fixture_uses_adapter_flatten_path(self):
        payload = load_fixture_payload()
        via_adapter = []
        for post in payload["results"]:
            via_adapter.extend(ad.flatten_post_questions(post))
        loaded = mm.load_fixture(FIXTURE)
        self.assertEqual([q["id"] for q in loaded["questions"]], [q["id"] for q in via_adapter])
        self.assertEqual(loaded["questions"][0], via_adapter[0])

    def test_load_fixture_rejects_bad_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad1 = os.path.join(tmp, "b1.json")
            with open(bad1, "w", encoding="utf-8") as fh:
                json.dump({"results": "nope"}, fh)
            with self.assertRaises(ValueError):
                mm.load_fixture(bad1)
            bad2 = os.path.join(tmp, "b2.json")
            with open(bad2, "w", encoding="utf-8") as fh:
                json.dump([1, 2, 3], fh)
            with self.assertRaises(ValueError):
                mm.load_fixture(bad2)
            bad3 = os.path.join(tmp, "b3.json")
            with open(bad3, "w", encoding="utf-8") as fh:
                json.dump({"results": [], "mock_limit_remaining_usd": "lots"}, fh)
            with self.assertRaises(ValueError):
                mm.load_fixture(bad3)


# ===========================================================================
# 2. Response parsers and the deterministic dry-run responder
# ===========================================================================


class TestResponseParsers(unittest.TestCase):
    def test_parse_probability_last_match(self):
        text = "First thought: Probability: 30%\nReconsidering.\nProbability: 64.5%"
        self.assertAlmostEqual(mm.parse_probability_response(text), 0.645, places=12)

    def test_parse_probability_accepts_edges_and_rejects_garbage(self):
        self.assertEqual(mm.parse_probability_response("Probability: 0%"), 0.0)
        self.assertEqual(mm.parse_probability_response("Probability: 100%"), 1.0)
        for bad in ("no number here", "", "Probability: 120%", "Probability: -5%", "Probability: 1.2e2%"):
            with self.assertRaises(mm.ResponseParseError):
                mm.parse_probability_response(bad)

    def test_parse_category_response_all_options(self):
        text = "Scenario notes.\nAlpha: 52.5%\n- Beta: 28%\n\"Gamma\": 12%\nDelta: 7.5%"
        out = mm.parse_category_response(text, ["Alpha", "Beta", "Gamma", "Delta"])
        self.assertEqual(list(out.keys()), ["Alpha", "Beta", "Gamma", "Delta"])
        self.assertAlmostEqual(sum(out.values()), 1.0, places=12)

    def test_parse_category_response_failures(self):
        text = "Alpha: 60%\nBeta: 40%\n"
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_category_response(text, ["Alpha", "Beta", "Gamma"])
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_category_response("Alpha: 150%\nBeta: -50%", ["Alpha", "Beta"])
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_category_response("Alpha: 0%\nBeta: 0%", ["Alpha", "Beta"])
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_category_response(text, [])

    def test_parse_category_response_inline_fallback(self):
        text = "My answer is Alpha: 70%, Beta: 30%."
        out = mm.parse_category_response(text, ["Alpha", "Beta"])
        self.assertAlmostEqual(out["Alpha"], 0.70)
        self.assertAlmostEqual(out["Beta"], 0.30)
        # 'None: 40%' must not be read as the option 'One'
        out = mm.parse_category_response("None: 40%, One: 60%", ["One"])
        self.assertAlmostEqual(out["One"], 0.60)

    def test_parse_percentile_response_valid(self):
        text = "P10: 320\nP20: 380\nP40: 470\nP60: 520\nP80: 610\nP90: 700"
        pairs = mm.parse_percentile_response(text)
        self.assertEqual([p for p, _ in pairs], [10.0, 20.0, 40.0, 60.0, 80.0, 90.0])
        self.assertEqual([v for _, v in pairs], [320.0, 380.0, 470.0, 520.0, 610.0, 700.0])

    def test_parse_percentile_response_accepts_flat_values_and_negatives(self):
        text = "P10: -3.5\nP20: -2\nP40: 0\nP60: 0\nP80: 1.25\nP90: 4"
        pairs = mm.parse_percentile_response(text)
        self.assertEqual([v for _, v in pairs], [-3.5, -2.0, 0.0, 0.0, 1.25, 4.0])

    def test_parse_percentile_response_failures(self):
        good = "P10: 1\nP20: 2\nP40: 3\nP60: 4\nP80: 5\nP90: 6"
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_percentile_response(good.replace("P90: 6", ""))
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_percentile_response("P10: 6\nP20: 2\nP40: 3\nP60: 4\nP80: 5\nP90: 7")
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_percentile_response(good.replace("P10: 1", "P10: 1e2"))
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_percentile_response("")

    def test_parse_base_rate_response(self):
        parsed = mm.parse_base_rate_response(
            'Some preamble text. {"reference_class": "rate decisions", "p0_percent": 35, "reasoning": "base"}'
        )
        self.assertEqual(parsed["p0"], 0.35)
        self.assertEqual(parsed["reference_class"], "rate decisions")
        self.assertEqual(parsed["reasoning"], "base")
        edge = mm.parse_base_rate_response('{"p0_percent": 100}')
        self.assertEqual(edge["p0"], 1.0)
        for bad in ("no json", '{"reasoning": "x"}', '{"p0_percent": 120}', '{"p0_percent": "35"}', ""):
            with self.assertRaises(mm.ResponseParseError):
                mm.parse_base_rate_response(bad)

    def test_parse_forecast_response_dispatch(self):
        questions = fixture_questions_by_id()
        self.assertAlmostEqual(
            mm.parse_forecast_response(questions[47101], "Probability: 40%"), 0.4
        )
        cat = mm.parse_forecast_response(questions[47103], "NVIDIA: 50%\nApple: 30%\nMicrosoft: 10%\nAlphabet: 5%\nOther: 5%")
        self.assertEqual(set(cat.keys()), set(questions[47103]["options"]))
        pairs = mm.parse_forecast_response(
            questions[47105], "P10: 1\nP20: 2\nP40: 3\nP60: 4\nP80: 5\nP90: 6"
        )
        self.assertEqual(len(pairs), 6)
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_forecast_response({"id": 1, "type": "date"}, "x")

    def test_dry_run_llm_is_deterministic_and_seed_sensitive(self):
        llm = mm.DryRunLLM()
        questions = fixture_questions_by_id()
        q = questions[47101]
        model = mm.DEFAULT_FORECASTER_MODELS[0]
        a = llm.respond(kind="prediction", question=q, model=model)
        b = mm.DryRunLLM().respond(kind="prediction", question=q, model=model)
        c = llm.respond(kind="prediction", question=q, model=mm.DEFAULT_FORECASTER_MODELS[1])
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        d = llm.respond(kind="prediction", question=questions[47102], model=model)
        self.assertNotEqual(a, d)

    def test_dry_run_llm_outputs_parse_for_every_fixture_question_and_model(self):
        llm = mm.DryRunLLM()
        questions = fixture_questions_by_id()
        for qid, question in questions.items():
            for model in mm.DEFAULT_FORECASTER_MODELS:
                text = llm.respond(kind="prediction", question=question, model=model)
                parsed = mm.parse_forecast_response(question, text)
                if EXPECTED_TYPES[qid] == "binary":
                    self.assertGreaterEqual(parsed, 0.01)
                    self.assertLessEqual(parsed, 0.99)
                    self.assertIn("Probability:", text)
                elif EXPECTED_TYPES[qid] == "multiple_choice":
                    self.assertEqual(set(parsed.keys()), set(question["options"]))
                    self.assertAlmostEqual(sum(parsed.values()), 1.0, delta=0.01)
                else:
                    values = [v for _, v in parsed]
                    self.assertEqual(values, sorted(values))
                    self.assertGreaterEqual(values[0], question["range_min"])
                    self.assertLessEqual(values[-1], question["range_max"])
            if EXPECTED_TYPES[qid] == "binary":
                br = mm.parse_base_rate_response(
                    llm.respond(kind="base_rate", question=question, model=mm.DEFAULT_FORECASTER_MODELS[0])
                )
                self.assertGreaterEqual(br["p0"], 0.15)
                self.assertLessEqual(br["p0"], 0.85)


# ===========================================================================
# 3. Prompt builders
# ===========================================================================


class TestPromptBuilders(unittest.TestCase):
    def test_base_rate_messages(self):
        questions = fixture_questions_by_id()
        messages = mm.build_base_rate_messages(questions[47101])
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("BEFORE seeing any news", messages[1]["content"])
        self.assertIn(questions[47101]["title"], messages[1]["content"])
        self.assertIn("p0_percent", messages[1]["content"])
        self.assertIn("Do NOT use any recent news", messages[1]["content"])

    def test_forecast_messages_binary_with_p0_and_brief(self):
        questions = fixture_questions_by_id()
        messages = mm.build_forecast_messages(
            questions[47101],
            research_brief="Mock brief text",
            p0=0.29,
            p0_reason="rate decisions",
            as_of="2026-12-28",
        )
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        user = messages[1]["content"]
        self.assertIn("professional forecaster interviewing for a job", user)
        self.assertIn("these criteria have NOT yet been satisfied", user)
        self.assertIn("Mock brief text", user)
        self.assertIn("P0 = 29.0%", user)
        self.assertIn("rate decisions", user)
        self.assertIn("Today is 2026-12-28", user)
        self.assertIn("about 18 days", user)
        self.assertIn("Probability: ZZ%", user)

    def test_forecast_messages_mc_lists_every_option(self):
        questions = fixture_questions_by_id()
        user = mm.build_forecast_messages(questions[47104], research_brief="brief")[1]["content"]
        for option in questions[47104]["options"]:
            self.assertIn(f"{option}: <number>%", user)
        self.assertIn("EVERY option", user)
        self.assertNotIn("P0 =", user)

    def test_forecast_messages_numeric_instructions(self):
        questions = fixture_questions_by_id()
        user = mm.build_forecast_messages(questions[47106], research_brief="brief")[1]["content"]
        for pct in (10, 20, 40, 60, 80, 90):
            self.assertIn(f"P{pct}: <value>", user)
        self.assertIn("'launches'", user)
        self.assertIn("scientific notation", user)

    def test_forecast_messages_missing_optional_fields(self):
        question = {"id": 1, "type": "binary", "title": "T", "resolution_criteria": "R"}
        user = mm.build_forecast_messages(question)[1]["content"]
        self.assertIn("Fine print: (none)", user)
        self.assertIn("No research brief was provided.", user)
        self.assertIn("Today is 2026-12-28", user)


# ===========================================================================
# 4. Full dry-run end-to-end
# ===========================================================================


class TestDryRunEndToEnd(_TempDirCase):
    def _run_default(self):
        rc, out, err = run_cli(["--dry-run", "--fixture", FIXTURE, "--out", self.out], env={})
        self.assertEqual(rc, 0, err)
        self.assertIn("mode=dry_run", out)
        self.assertIn("dry-run: 0 forecast POSTs sent", out)
        return read_jsonl(self.out)

    def test_dry_run_writes_six_records_and_is_byte_deterministic(self):
        records = self._run_default()
        self.assertEqual(len(records), 6)
        self.assertEqual([r["question_id"] for r in records], EXPECTED_IDS)

        out2 = os.path.join(self.tmpdir, "report2.jsonl")
        rc2, _, _ = run_cli(["--dry-run", "--fixture", FIXTURE, "--out", out2], env={})
        self.assertEqual(rc2, 0)
        with open(self.out, "rb") as fh1, open(out2, "rb") as fh2:
            self.assertEqual(fh1.read(), fh2.read())

        for record, qid in zip(records, EXPECTED_IDS):
            self.assertEqual(record["type"], EXPECTED_TYPES[qid])
            self.assertTrue(record["dry_run"])
            self.assertIs(record["submitted"], False)
            self.assertIsNone(record["submit_http"])
            self.assertIsNone(record["error"])
            self.assertIs(record["skipped"], False)
            self.assertTrue(record["validation"]["ok"])
            self.assertEqual(record["validation"]["reasons"], [])
            self.assertEqual(record["tier"], "B")
            self.assertEqual(len(record["models"]), 3)
            self.assertTrue(all(m["ok"] for m in record["models"]))
            self.assertEqual([m["name"] for m in record["models"]], list(mm.DEFAULT_FORECASTER_MODELS))
            self.assertIsNotNone(record["guardrail"])
            self.assertIsNotNone(record["aggregate"])
            self.assertIsNotNone(record["payload"])
            self.assertEqual(record["run_id"], records[0]["run_id"])

    def test_payloads_are_valid_metaculus_api_v2_for_all_three_types(self):
        records = self._run_default()
        questions = fixture_questions_by_id()
        seen_types = set()
        for record in records:
            q = questions[record["question_id"]]
            payload = record["payload"]
            ok, reasons = ad.validate_forecast_payload(payload, q)
            self.assertTrue(ok, f"{q['id']}: {reasons}")
            self.assertEqual(payload["question"], q["id"])
            seen_types.add(q["type"])

            if q["type"] == "binary":
                self.assertEqual(set(payload.keys()), {"question", "probability_yes"})
                self.assertGreater(payload["probability_yes"], 0.0)
                self.assertLess(payload["probability_yes"], 1.0)
            elif q["type"] == "multiple_choice":
                self.assertEqual(set(payload.keys()), {"question", "probability_yes_per_category"})
                dist = payload["probability_yes_per_category"]
                self.assertEqual(set(dist.keys()), set(q["options"]))
                self.assertAlmostEqual(sum(dist.values()), 1.0, places=6)
                self.assertTrue(all(0.0 <= v <= 1.0 for v in dist.values()))
            else:
                self.assertEqual(set(payload.keys()), {"question", "continuous_cdf"})
                cdf = payload["continuous_cdf"]
                self.assertEqual(len(cdf), ad.NUMERIC_CDF_POINTS)
                self.assertEqual(cdf, sorted(cdf))
                steps = [cdf[i + 1] - cdf[i] for i in range(len(cdf) - 1)]
                self.assertGreaterEqual(min(steps), ad.MIN_CDF_STEP)
                self.assertLessEqual(max(steps), ad.DEFAULT_MAX_CDF_STEP + 1e-9)
                if q["open_lower_bound"]:
                    self.assertGreaterEqual(cdf[0], 0.001)
                else:
                    self.assertEqual(cdf[0], 0.0)
                if q["open_upper_bound"]:
                    self.assertLessEqual(cdf[-1], 0.999)
                else:
                    self.assertEqual(cdf[-1], 1.0)
        self.assertEqual(seen_types, {"binary", "multiple_choice", "numeric"})

        opened = [r for r in records if r["question_id"] == 47105][0]
        self.assertGreaterEqual(opened["payload"]["continuous_cdf"][0], 0.001)
        self.assertLessEqual(opened["payload"]["continuous_cdf"][-1], 0.999)
        closed = [r for r in records if r["question_id"] == 47106][0]
        self.assertEqual(closed["payload"]["continuous_cdf"][0], 0.0)

    def test_guardrails_are_applied_before_validation(self):
        records = self._run_default()
        questions = fixture_questions_by_id()
        for record in records:
            q = questions[record["question_id"]]
            audit = record["guardrail"]
            agg_rec = record["aggregate"]
            self.assertEqual(agg_rec["n"], 3)
            if q["type"] == "binary":
                self.assertEqual(agg_rec["method"], "linear")
                self.assertEqual(audit["lambda"], gr.LAMBDA_BINARY)
                self.assertEqual(audit["final"], record["payload"]["probability_yes"])
                self.assertGreaterEqual(audit["final"], gr.BINARY_LO)
                self.assertLessEqual(audit["final"], gr.BINARY_HI)
                self.assertNotEqual(audit["final"], audit["raw"])
            elif q["type"] == "multiple_choice":
                self.assertEqual(agg_rec["method"], "linear")
                final = audit["final"]
                self.assertEqual(len(final), len(q["options"]))
                self.assertAlmostEqual(sum(final), 1.0, places=9)
                self.assertGreaterEqual(min(final), gr.MC_FLOOR - 1e-9)
                self.assertLessEqual(max(final), gr.MC_HI + 1e-9)
                dist = record["payload"]["probability_yes_per_category"]
                self.assertEqual([dist[opt] for opt in q["options"]], final)
            else:
                self.assertEqual(agg_rec["method"], "mean")
                self.assertEqual(audit["w"], gr.NUMERIC_W)
                self.assertLessEqual(audit["max_step_after"], gr.NUMERIC_MAX_STEP + 1e-12)
                self.assertEqual(audit["lower"], float(q["range_min"]))
                self.assertEqual(audit["upper"], float(q["range_max"]))
                self.assertEqual(len(audit["final"]), 6)

    def test_base_rate_and_research_are_recorded(self):
        records = self._run_default()
        for question_id, record in zip(EXPECTED_IDS, records):
            self.assertTrue(record["research"]["attempted"])
            self.assertIsNone(record["research"]["skipped_reason"])
            self.assertEqual(record["research"]["credits_cost"], 1)
            self.assertGreater(record["research"]["brief_chars"], 0)
            self.assertEqual(record["research"]["source"], "fixture_mock_research")
            budget = record["budget"]
            self.assertEqual(budget["tier"], "B")
            self.assertEqual(budget["starting_remaining"], 25.0)
            self.assertEqual(budget["limit_remaining"], 25.0)
            self.assertEqual(budget["spent_usd"], 0.0)
            if EXPECTED_TYPES[question_id] == "binary":
                self.assertIsNotNone(record["p0"])
                self.assertTrue(record["base_rate"]["ok"])
                self.assertEqual(record["base_rate"]["p0"], record["p0"])
                self.assertEqual(record["base_rate"]["model"], mm.DEFAULT_FORECASTER_MODELS[0])
            else:
                self.assertIsNone(record["p0"])
                self.assertIsNone(record["base_rate"])
        self.assertEqual([r["budget"]["questions"] for r in records], [1, 2, 3, 4, 5, 6])
        self.assertEqual(records[0]["as_of"], "2026-12-28")
        self.assertEqual(records[0]["dry_run"], True)

    def test_dry_run_zero_network_calls_and_zero_forecast_posts(self):
        connect_calls = []
        original_connect = socket.socket.connect

        def blocking_connect(sock, address, *args, **kwargs):
            connect_calls.append(address)
            raise AssertionError(f"network access attempted in dry-run: {address!r}")

        socket.socket.connect = blocking_connect
        try:
            outcome = run_pipeline_for(
                ["--dry-run", "--fixture", FIXTURE, "--out", self.out], env={}
            )
        finally:
            socket.socket.connect = original_connect

        self.assertEqual(connect_calls, [])
        summary = outcome["summary"]
        self.assertEqual(summary["mode"], "dry_run")
        self.assertEqual(summary["submitted"], 0)
        self.assertEqual(summary["validated_payloads"], 6)
        self.assertEqual(summary["request_counts"], {"metaculus": 1, "openrouter": 20, "asknews": 6})

        reqs = outcome["requests"]
        self.assertEqual([r["method"] for r in reqs["metaculus"]], ["GET"])
        self.assertEqual(reqs["metaculus"][0]["url"], "https://www.metaculus.com/api/posts/")
        params = reqs["metaculus"][0]["params"]
        self.assertEqual(params["statuses"], ["open"])
        self.assertEqual(params["forecast_type"], ["binary", "multiple_choice", "numeric", "discrete"])

        all_requests = reqs["metaculus"] + reqs["openrouter"] + reqs["asknews"]
        forecast_urls = [
            r["url"]
            for r in all_requests
            if "questions/forecast" in r["url"] or "bulk-forecast-comment" in r["url"]
        ]
        self.assertEqual(forecast_urls, [])
        self.assertTrue(
            all(r["url"] == "https://openrouter.ai/api/v1/chat/completions" for r in reqs["openrouter"])
        )
        self.assertTrue(all(r["method"] == "POST" for r in reqs["openrouter"]))
        self.assertTrue(all(r["json_body"]["model"].endswith(":free") for r in reqs["openrouter"]))
        self.assertTrue(
            all(r["url"] == "https://api.asknews.app/v1/news/search" for r in reqs["asknews"])
        )
        self.assertTrue(all(r["method"] == "GET" for r in reqs["asknews"]))

        records = read_jsonl(self.out)
        self.assertTrue(all(r["submitted"] is False for r in records))
        self.assertTrue(all(r["dry_run"] is True for r in records))

    def test_dry_run_request_bodies_carry_prompts_and_research(self):
        outcome = run_pipeline_for(
            ["--dry-run", "--fixture", FIXTURE, "--out", self.out], env={}
        )
        reqs = outcome["requests"]
        body0 = reqs["openrouter"][0]["json_body"]
        self.assertEqual(body0["messages"][0]["role"], "system")
        self.assertIn("superforecaster", body0["messages"][0]["content"])
        self.assertEqual(body0["temperature"], 0.3)
        self.assertEqual(body0["usage"], {"include": True})
        self.assertIn("max_tokens", body0)

        base_rate_requests = [
            r for r in reqs["openrouter"] if "superforecaster" in r["json_body"]["messages"][0]["content"]
        ]
        prediction_requests = [
            r for r in reqs["openrouter"] if "professional forecaster" in r["json_body"]["messages"][0]["content"]
        ]
        self.assertEqual(len(base_rate_requests), 2)
        self.assertEqual(len(prediction_requests), 18)

        binary_prompt = [
            r for r in prediction_requests
            if "S&P 500 close above 7,000" in r["json_body"]["messages"][1]["content"]
        ][0]["json_body"]["messages"][1]["content"]
        self.assertIn("Mock AskNews brief: strategists quoted", binary_prompt)
        self.assertIn("P0 = ", binary_prompt)
        self.assertIn("Probability: ZZ%", binary_prompt)

        mc_prompt = [
            r for r in prediction_requests
            if "Federal Reserve rate cuts" in r["json_body"]["messages"][1]["content"]
        ][0]["json_body"]["messages"][1]["content"]
        self.assertIn("Three or more: <number>%", mc_prompt)

        numeric_prompt = [
            r for r in prediction_requests
            if "orbital launch attempts" in r["json_body"]["messages"][1]["content"]
        ][0]["json_body"]["messages"][1]["content"]
        self.assertIn("P90: <value>", numeric_prompt)
        self.assertIn("'launches'", numeric_prompt)

        ask = reqs["asknews"][0]["params"]
        self.assertEqual(ask["hours_back"], 48)
        self.assertEqual(ask["n_articles"], 5)
        self.assertIn("S&P 500 close above 7,000", ask["query"])
        self.assertIn("Resolves YES", ask["query"])

        for group in reqs.values():
            for request in group:
                self.assertNotIn("Authorization", request["headers"])

    def test_run_id_is_stable_and_question_dependent(self):
        out2 = os.path.join(self.tmpdir, "two.jsonl")
        out3 = os.path.join(self.tmpdir, "three.jsonl")
        o_a = run_pipeline_for(["--dry-run", "--out", self.out, "--max-questions", "2"], env={})
        o_b = run_pipeline_for(["--dry-run", "--out", out2, "--max-questions", "2"], env={})
        o_c = run_pipeline_for(["--dry-run", "--out", out3, "--max-questions", "3"], env={})
        self.assertEqual(o_a["summary"]["run_id"], o_b["summary"]["run_id"])
        self.assertNotEqual(o_a["summary"]["run_id"], o_c["summary"]["run_id"])
        self.assertEqual(len(o_a["summary"]["run_id"]), 12)


# ===========================================================================
# 4b. Dry-run end-to-end: live-shaped scaled discrete questions
# ===========================================================================


def live_discrete_payload():
    """Two open scaled-discrete posts captured from the live API (2026-12-24).

    Post 47238 / question 47484: closed bounds, -0.5..15.5, 16 outcomes.
    Post 45517 / question 45708: open bounds, 0.095..0.805, 71 outcomes.
    """
    title_a = (
        "How many members of the Trump cabinet will remain in their positions "
        "continuously until January 20, 2029?"
    )
    title_b = (
        "What will the average new forecasters per day be on this question "
        "before this question closes?"
    )
    return {
        "description": "Live-shaped discrete fixture (q47484 closed, q45708 open).",
        "mock_as_of": "2026-12-28",
        "mock_limit_remaining_usd": 25.0,
        "count": 2,
        "next": None,
        "previous": None,
        "results": [
            {
                "id": 47238,
                "title": title_a,
                "slug": "trump-cabinet-members-serving-continuously-until-january-20-2028",
                "status": "open",
                "mock_research": "Mock AskNews brief: cabinet turnover reporting this week.",
                "question": {
                    "id": 47484,
                    "title": title_a,
                    "description": "The first Trump administration had high turnover.",
                    "resolution_criteria": (
                        "Resolves as the total number of the 15 cabinet members that continuously "
                        "serve until January 20, 2029."
                    ),
                    "fine_print": "Continuously serving includes temporary leave.",
                    "type": "discrete",
                    "status": "open",
                    "options": None,
                    "unit": "members",
                    "open_lower_bound": False,
                    "open_upper_bound": False,
                    "inbound_outcome_count": 16,
                    "scaling": {
                        "range_min": -0.5,
                        "range_max": 15.5,
                        "nominal_min": 0,
                        "nominal_max": 15,
                        "zero_point": None,
                        "open_upper_bound": False,
                        "open_lower_bound": False,
                        "inbound_outcome_count": 16,
                        "continuous_range": [round(-0.5 + i, 1) for i in range(17)],
                    },
                    "open_time": "2026-12-18T03:25:00Z",
                    "scheduled_close_time": "2028-12-31T12:00:00Z",
                    "scheduled_resolve_time": "2029-01-22T12:00:00Z",
                },
            },
            {
                "id": 45517,
                "title": title_b,
                "slug": "average-forecasters-for-fall-futureeval",
                "status": "open",
                "mock_research": "Mock AskNews brief: forecasters per day tracking.",
                "question": {
                    "id": 45708,
                    "title": title_b,
                    "description": "Average new forecasters per day on this question.",
                    "resolution_criteria": "Resolves to the average number of new forecasters per day.",
                    "fine_print": "Averaged over the open period of the question.",
                    "type": "discrete",
                    "status": "open",
                    "options": None,
                    "unit": "forecasters",
                    "open_lower_bound": True,
                    "open_upper_bound": True,
                    "inbound_outcome_count": 71,
                    "scaling": {
                        "range_min": 0.095,
                        "range_max": 0.805,
                        "nominal_min": 0.1,
                        "nominal_max": 0.8,
                        "zero_point": None,
                        "open_upper_bound": True,
                        "open_lower_bound": True,
                        "inbound_outcome_count": 71,
                        "continuous_range": [round(0.095 + 0.01 * i, 10) for i in range(72)],
                    },
                    "open_time": "2026-09-06T06:00:00Z",
                    "scheduled_close_time": "2028-09-05T06:00:00Z",
                    "scheduled_resolve_time": "2028-09-06T06:00:00Z",
                },
            },
        ],
    }


class TestDiscreteDryRunEndToEnd(_TempDirCase):
    def setUp(self):
        super().setUp()
        self.fixture = os.path.join(self.tmpdir, "discrete_fixture.json")
        with open(self.fixture, "w", encoding="utf-8") as fh:
            json.dump(live_discrete_payload(), fh)

    def test_discrete_dry_run_validates_both_live_shapes(self):
        outcome = run_pipeline_for(
            ["--dry-run", "--fixture", self.fixture, "--out", self.out], env={}
        )
        summary = outcome["summary"]
        self.assertEqual(summary["questions_loaded"], 2)
        self.assertEqual(summary["validated_payloads"], 2)
        self.assertEqual(summary["skipped"], 0)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["submitted"], 0)
        records = read_jsonl(self.out)
        self.assertEqual([r["question_id"] for r in records], [47484, 45708])
        self.assertEqual([r["type"] for r in records], ["discrete", "discrete"])
        rec16, rec71 = records
        for rec in records:
            self.assertTrue(rec["validation"]["ok"], rec["validation"])
            self.assertFalse(rec["skipped"])
            self.assertIsNone(rec["error"])
            self.assertFalse(rec["submitted"])
            self.assertIn("continuous_cdf", rec["payload"])
            self.assertNotIn("probability_yes_per_category", rec["payload"])
            self.assertEqual(len(rec["models"]), 3)
            self.assertEqual(rec["guardrail"]["inbound_outcome_count"], rec["aggregate"]["outcome_count"])

        cdf16 = rec16["payload"]["continuous_cdf"]
        self.assertEqual(len(cdf16), 17)
        self.assertEqual(cdf16[0], 0.0)
        self.assertEqual(cdf16[-1], 1.0)
        steps16 = [cdf16[i + 1] - cdf16[i] for i in range(16)]
        self.assertGreaterEqual(min(steps16), 0.01 / 16 - 1e-9)
        self.assertLessEqual(max(steps16), 0.20 + 1e-9)
        self.assertAlmostEqual(sum(steps16), 1.0, places=9)
        self.assertEqual(rec16["aggregate"]["outcome_count"], 16)

        cdf71 = rec71["payload"]["continuous_cdf"]
        self.assertEqual(len(cdf71), 72)
        self.assertGreaterEqual(cdf71[0], 0.001 - 1e-9)
        self.assertLessEqual(cdf71[-1], 0.999 + 1e-9)
        steps71 = [cdf71[i + 1] - cdf71[i] for i in range(71)]
        self.assertGreaterEqual(min(steps71), 0.01 / 71 - 1e-9)
        self.assertLessEqual(max(steps71), 0.20 + 1e-9)
        self.assertEqual(rec71["aggregate"]["outcome_count"], 71)

        reqs = outcome["requests"]
        self.assertEqual(reqs["metaculus"][0]["params"]["forecast_type"], [
            "binary", "multiple_choice", "numeric", "discrete"
        ])
        forecast_urls = [
            r["url"]
            for group in reqs.values()
            for r in group
            if "questions/forecast" in r["url"] or "bulk-forecast-comment" in r["url"]
        ]
        self.assertEqual(forecast_urls, [])
        self.assertEqual(reqs["openrouter"].__len__(), 6)  # 3 forecasters x 2, no binary base rate
        self.assertEqual(len(reqs["asknews"]), 2)

    def test_discrete_prompt_asks_for_percentiles_over_nominal_outcomes(self):
        outcome = run_pipeline_for(
            ["--dry-run", "--fixture", self.fixture, "--out", self.out], env={}
        )
        prompts = [
            r["json_body"]["messages"][1]["content"] for r in outcome["requests"]["openrouter"]
        ]
        prompt16 = [p for p in prompts if "Trump cabinet" in p][0]
        self.assertIn("P90: <value>", prompt16)
        self.assertIn("P10 <= P20 <= P40 <= P60 <= P80 <= P90", prompt16)
        self.assertIn("16 discrete values from 0 to 15", prompt16)
        self.assertIn("Use the unit 'members'.", prompt16)
        self.assertNotIn("<number>%", prompt16)
        prompt71 = [p for p in prompts if "new forecasters per day" in p][0]
        self.assertIn("71 discrete values from 0.1 to 0.8", prompt71)
        self.assertIn("Use the unit 'forecasters'.", prompt71)

    def test_discrete_dry_run_robust_mean_flag_validates(self):
        outcome = run_pipeline_for(
            [
                "--dry-run", "--fixture", self.fixture, "--out", self.out,
                "--numeric-aggregate", "robust_mean",
            ],
            env={},
        )
        self.assertEqual(outcome["summary"]["validated_payloads"], 2)
        records = read_jsonl(self.out)
        for rec in records:
            self.assertEqual(rec["aggregate"]["method"], "robust_mean")
            self.assertTrue(rec["validation"]["ok"], rec["validation"])
        self.assertEqual(len(records[0]["payload"]["continuous_cdf"]), 17)
        self.assertEqual(len(records[1]["payload"]["continuous_cdf"]), 72)

    def test_discrete_comment_and_record_summary(self):
        outcome = run_pipeline_for(
            ["--dry-run", "--fixture", self.fixture, "--out", self.out], env={}
        )
        rec = read_jsonl(self.out)[0]
        question = {q["id"]: q for q in mm.load_fixture(self.fixture)["questions"]}[47484]
        comment = mm.build_comment(rec, question)
        self.assertIn("[futureeval-2027-bot] Forecast summary (private)", comment)
        self.assertIn("Aggregate: method=", comment)
        self.assertIn("P90=", comment)
        self.assertIn("Guardrail audit:", comment)
        self.assertIn("max_step_after", comment)

    def test_discrete_parse_dispatch_and_dry_llm(self):
        questions = {q["id"]: q for q in mm.load_fixture(self.fixture)["questions"]}
        q16 = questions[47484]
        self.assertEqual(q16["type"], "discrete")
        self.assertEqual(q16["inbound_outcome_count"], 16)
        self.assertEqual(q16["nominal_min"], 0)
        self.assertEqual(q16["nominal_max"], 15)
        text = mm.DryRunLLM().respond(kind="prediction", question=q16, model="m", sample=0)
        pairs = mm.parse_forecast_response(q16, text)
        self.assertEqual([int(p) for p, _ in pairs], [10, 20, 40, 60, 80, 90])
        self.assertTrue(all(0.0 <= v <= 15.0 for _, v in pairs))
        explicit = mm.parse_forecast_response(
            q16, "P10: 3\nP20: 5\nP40: 7\nP60: 9\nP80: 11\nP90: 13"
        )
        self.assertEqual(explicit[0], (10.0, 3.0))
        self.assertEqual(explicit[-1], (90.0, 13.0))
        with self.assertRaises(mm.ResponseParseError):
            mm.parse_forecast_response(q16, "0: 10%\n1: 90%")
        # prompt builders (direct + via build_forecast_messages)
        msgs = mm.build_forecast_messages(q16, research_brief="brief", as_of="2026-12-28")
        self.assertIn("16 discrete values from 0 to 15", msgs[1]["content"])
        q71 = questions[45708]
        self.assertIn("71 discrete values from 0.1 to 0.8", mm._format_instructions(q71))

    def test_discrete_invalid_geometry_is_skipped_and_isolated(self):
        payload = live_discrete_payload()
        broken = payload["results"][0]["question"]
        broken["inbound_outcome_count"] = None
        broken["scaling"].pop("inbound_outcome_count")
        path2 = os.path.join(self.tmpdir, "broken_discrete.json")
        with open(path2, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        outcome = run_pipeline_for(
            ["--dry-run", "--fixture", path2, "--out", self.out], env={}
        )
        records = read_jsonl(self.out)
        self.assertEqual(records[0]["question_id"], 47484)
        self.assertTrue(records[0]["skipped"])
        self.assertIn("inbound_outcome_count", records[0]["error"])
        self.assertFalse(records[0]["validation"]["ok"])
        self.assertEqual(records[1]["question_id"], 45708)
        self.assertTrue(records[1]["validation"]["ok"], records[1]["validation"])
        self.assertEqual(outcome["summary"]["validated_payloads"], 1)

    def test_format_instructions_never_uses_scientific_notation(self):
        questions = {q["id"]: q for q in mm.load_fixture(self.fixture)["questions"]}
        q_big = dict(questions[47484])
        q_big["nominal_min"] = 1000000
        q_big["nominal_max"] = 5000000
        text_big = mm._format_instructions(q_big)
        self.assertIn("16 discrete values from 1000000 to 5000000 (inclusive)", text_big)
        self.assertNotIn("e+", text_big)
        q_small = dict(questions[47484])
        q_small["nominal_min"] = 0.000001
        q_small["nominal_max"] = 0.00002
        text_small = mm._format_instructions(q_small)
        self.assertIn("16 discrete values from 0.000001 to 0.00002 (inclusive)", text_small)
        self.assertNotIn("e-", text_small)
        self.assertIn("do not use scientific notation", text_small)
        self.assertEqual(mm._format_plain_number(1000000.0), "1000000")
        self.assertEqual(mm._format_plain_number(0.000001), "0.000001")
        self.assertEqual(mm._format_plain_number(0.0), "0")
        self.assertEqual(mm._format_plain_number(-2500.0), "-2500")


# ===========================================================================
# 4c. Dry-run end-to-end: log-scaled (zero_point non-null) questions
# ===========================================================================


def log_grid_values(lower, upper, zero_point, count):
    ratio = (upper - zero_point) / (lower - zero_point)
    grid = [
        zero_point + (lower - zero_point) * (ratio ** (j / count))
        for j in range(count + 1)
    ]
    grid[0] = lower
    grid[-1] = upper
    return grid


def log_scaled_payload():
    """Log-scaled posts: discrete (valid grid), numeric (valid grid), broken grid."""
    d_grid = log_grid_values(1.0, 1000.0, 0.0, 16)
    n_grid = log_grid_values(200.0, 100000000.0, 0.0, 200)
    return {
        "description": "Log-scaled discrete/numeric fixture.",
        "mock_as_of": "2026-12-28",
        "mock_limit_remaining_usd": 25.0,
        "count": 3,
        "next": None,
        "previous": None,
        "results": [
            {
                "id": 48001,
                "title": "How many units will the log-scale pilot ship?",
                "slug": "log-scale-pilot-units",
                "status": "open",
                "mock_research": "Mock brief: pilot shipping volume steady.",
                "question": {
                    "id": 48001,
                    "title": "How many units will the log-scale pilot ship?",
                    "description": "A log-scaled discrete quantity.",
                    "resolution_criteria": "Resolves to the shipped unit count.",
                    "fine_print": "Rounded to the nearest unit.",
                    "type": "discrete",
                    "status": "open",
                    "options": None,
                    "unit": "units",
                    "open_lower_bound": False,
                    "open_upper_bound": False,
                    "inbound_outcome_count": 16,
                    "scaling": {
                        "range_min": 1.0,
                        "range_max": 1000.0,
                        "nominal_min": 1.0,
                        "nominal_max": 1000.0,
                        "zero_point": 0.0,
                        "open_lower_bound": False,
                        "open_upper_bound": False,
                        "inbound_outcome_count": 16,
                        "continuous_range": d_grid,
                    },
                    "open_time": "2026-12-18T03:25:00Z",
                    "scheduled_close_time": "2028-12-31T12:00:00Z",
                    "scheduled_resolve_time": "2029-01-22T12:00:00Z",
                },
            },
            {
                "id": 48002,
                "title": "How many people will use the log-scale service?",
                "slug": "log-scale-service-people",
                "status": "open",
                "mock_research": "Mock brief: service usage tracking.",
                "question": {
                    "id": 48002,
                    "title": "How many people will use the log-scale service?",
                    "description": "A log-scaled numeric quantity.",
                    "resolution_criteria": "Resolves to the reported user count.",
                    "fine_print": "Reported to the nearest person.",
                    "type": "numeric",
                    "status": "open",
                    "options": None,
                    "unit": "people",
                    "open_lower_bound": True,
                    "open_upper_bound": True,
                    "inbound_outcome_count": 200,
                    "scaling": {
                        "range_min": 200.0,
                        "range_max": 100000000.0,
                        "nominal_min": 200.0,
                        "nominal_max": 100000000.0,
                        "zero_point": 0.0,
                        "open_lower_bound": True,
                        "open_upper_bound": True,
                        "inbound_outcome_count": 200,
                        "continuous_range": n_grid,
                    },
                    "open_time": "2026-12-18T03:25:00Z",
                    "scheduled_close_time": "2028-12-31T12:00:00Z",
                    "scheduled_resolve_time": "2029-01-22T12:00:00Z",
                },
            },
            {
                "id": 48003,
                "title": "How many units will the broken log-scale post ship?",
                "slug": "log-scale-broken",
                "status": "open",
                "mock_research": "Mock brief: unused because the question is skipped.",
                "question": {
                    "id": 48003,
                    "title": "How many units will the broken log-scale post ship?",
                    "description": "Log-scaled discrete without continuous_range.",
                    "resolution_criteria": "Resolves to the shipped unit count.",
                    "fine_print": "Rounded to the nearest unit.",
                    "type": "discrete",
                    "status": "open",
                    "options": None,
                    "unit": "units",
                    "open_lower_bound": False,
                    "open_upper_bound": False,
                    "inbound_outcome_count": 16,
                    "scaling": {
                        "range_min": 1.0,
                        "range_max": 1000.0,
                        "nominal_min": 1.0,
                        "nominal_max": 1000.0,
                        "zero_point": 0.0,
                        "open_lower_bound": False,
                        "open_upper_bound": False,
                        "inbound_outcome_count": 16,
                    },
                    "open_time": "2026-12-18T03:25:00Z",
                    "scheduled_close_time": "2028-12-31T12:00:00Z",
                    "scheduled_resolve_time": "2029-01-22T12:00:00Z",
                },
            },
        ],
    }


class TestLogScaledDryRunEndToEnd(_TempDirCase):
    def setUp(self):
        super().setUp()
        self.fixture = os.path.join(self.tmpdir, "log_scaled_fixture.json")
        with open(self.fixture, "w", encoding="utf-8") as fh:
            json.dump(log_scaled_payload(), fh)

    @staticmethod
    def _cdf_at_nominal(cdf, grid, value):
        if value <= grid[0]:
            return cdf[0]
        if value >= grid[-1]:
            return cdf[-1]
        j = bisect.bisect_right(grid, value) - 1
        frac = (value - grid[j]) / (grid[j + 1] - grid[j])
        return cdf[j] + (cdf[j + 1] - cdf[j]) * frac

    def test_log_scaled_dry_run_uses_continuous_range_grids(self):
        outcome = run_pipeline_for(
            ["--dry-run", "--fixture", self.fixture, "--out", self.out], env={}
        )
        summary = outcome["summary"]
        self.assertEqual(summary["questions_loaded"], 3)
        self.assertEqual(summary["validated_payloads"], 2)
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["submitted"], 0)
        records = read_jsonl(self.out)
        self.assertEqual([r["question_id"] for r in records], [48001, 48002, 48003])
        rec_d, rec_n, rec_bad = records

        # Log-scaled question without continuous_range is skipped before any call.
        self.assertTrue(rec_bad["skipped"])
        self.assertEqual(rec_bad["skip_reason"], "log_scale_grid_invalid")
        self.assertIn("continuous_range", rec_bad["error"])
        self.assertFalse(rec_bad["validation"]["ok"])
        self.assertIsNone(rec_bad["payload"])
        self.assertEqual(rec_bad["models"], [])

        # Discrete log-scaled: 17-point CDF sampled on the continuous_range grid.
        self.assertTrue(rec_d["validation"]["ok"], rec_d["validation"])
        self.assertTrue(rec_d["guardrail"]["log_scale"])
        self.assertEqual(rec_d["aggregate"]["outcome_count"], 16)
        cdf_d = rec_d["payload"]["continuous_cdf"]
        self.assertEqual(len(cdf_d), 17)
        self.assertEqual(cdf_d[0], 0.0)
        self.assertEqual(cdf_d[-1], 1.0)
        d_grid = log_grid_values(1.0, 1000.0, 0.0, 16)
        for pct, val in rec_d["guardrail"]["final"]:
            self.assertAlmostEqual(
                self._cdf_at_nominal(cdf_d, d_grid, val), pct / 100.0, places=6
            )
        widened = {int(p): v for p, v in rec_d["guardrail"]["widened_percentiles"]}
        self.assertEqual(sorted(widened), [10, 20, 40, 60, 80, 90])
        # The grid matters: the uniform-grid guard on the same aggregate
        # percentiles reports percentiles that do not read back on the log grid.
        agg_pairs = [(p, v) for p, v in rec_d["aggregate"]["percentiles"]]
        linear = gr.guard_discrete_cdf(
            agg_pairs,
            lower=1.0,
            upper=1000.0,
            inbound_outcome_count=16,
            nominal_min=1.0,
            nominal_max=1000.0,
            open_lower_bound=False,
            open_upper_bound=False,
        )
        self.assertFalse(linear["audit"].get("log_scale", False))
        linear_devs = [
            abs(self._cdf_at_nominal(linear["cdf"], d_grid, v) - p / 100.0)
            for p, v in linear["final_percentiles"]
        ]
        self.assertGreater(max(linear_devs), 0.05)

        # Numeric log-scaled: 201-point CDF sampled on the continuous_range grid.
        self.assertTrue(rec_n["validation"]["ok"], rec_n["validation"])
        self.assertTrue(rec_n["guardrail"]["log_scale"])
        cdf_n = rec_n["payload"]["continuous_cdf"]
        self.assertEqual(len(cdf_n), 201)
        self.assertGreaterEqual(cdf_n[0], 0.001 - 1e-9)
        self.assertLessEqual(cdf_n[-1], 0.999 + 1e-9)
        n_grid = log_grid_values(200.0, 100000000.0, 0.0, 200)
        for pct, val in rec_n["guardrail"]["final"]:
            target = pct / 100.0
            if cdf_n[0] < target < cdf_n[-1]:
                self.assertAlmostEqual(
                    self._cdf_at_nominal(cdf_n, n_grid, val), target, places=3
                )

        # Dry-run never sends a forecast POST.
        forecast_urls = [
            r["url"]
            for group in outcome["requests"].values()
            for r in group
            if "questions/forecast" in r["url"] or "bulk-forecast-comment" in r["url"]
        ]
        self.assertEqual(forecast_urls, [])

    def test_log_scaled_prompt_prints_plain_bounds(self):
        outcome = run_pipeline_for(
            ["--dry-run", "--fixture", self.fixture, "--out", self.out], env={}
        )
        prompts = [
            r["json_body"]["messages"][1]["content"] for r in outcome["requests"]["openrouter"]
        ]
        prompt_d = [p for p in prompts if "log-scale pilot" in p][0]
        self.assertIn("16 discrete values from 1 to 1000 (inclusive)", prompt_d)
        self.assertIn("Use the unit 'units'.", prompt_d)

    def test_log_scaled_robust_mean_flag_validates(self):
        outcome = run_pipeline_for(
            [
                "--dry-run", "--fixture", self.fixture, "--out", self.out,
                "--numeric-aggregate", "robust_mean",
            ],
            env={},
        )
        self.assertEqual(outcome["summary"]["validated_payloads"], 2)
        records = read_jsonl(self.out)
        self.assertEqual([r["question_id"] for r in records], [48001, 48002, 48003])
        for rec in records[:2]:
            self.assertTrue(rec["validation"]["ok"], rec["validation"])
            self.assertTrue(rec["guardrail"]["log_scale"])
            self.assertEqual(rec["aggregate"]["method"], "robust_mean")
        self.assertEqual(len(records[0]["payload"]["continuous_cdf"]), 17)
        self.assertEqual(len(records[1]["payload"]["continuous_cdf"]), 201)


# ===========================================================================
# 5. CLI flags
# ===========================================================================


class TestCLIFlags(_TempDirCase):
    def test_parser_defaults(self):
        args = mm.build_parser().parse_args([])
        self.assertFalse(args.live)
        self.assertTrue(args.dry_run)
        live_args = mm.build_parser().parse_args(["--live"])
        self.assertTrue(live_args.live)
        self.assertEqual(args.fixture, mm.DEFAULT_FIXTURE_PATH)
        self.assertEqual(args.out, mm.DEFAULT_OUT_PATH)
        self.assertIsNone(args.max_questions)
        self.assertIsNone(args.limit_remaining_usd)
        self.assertIsNone(args.tournament)

    def test_default_invocation_is_dry_run(self):
        rc, out, err = run_cli(["--out", self.out], env={})
        self.assertEqual(rc, 0, err)
        self.assertIn("mode=dry_run", out)
        self.assertEqual(len(read_jsonl(self.out)), 6)

    def test_max_questions_limits_records(self):
        rc, out, err = run_cli(["--max-questions", "2", "--out", self.out], env={})
        self.assertEqual(rc, 0, err)
        records = read_jsonl(self.out)
        self.assertEqual([r["question_id"] for r in records], [47101, 47102])
        self.assertIn("questions=2", out)

        out1 = os.path.join(self.tmpdir, "one.jsonl")
        rc1, _, _ = run_cli(["--max-questions", "1", "--out", out1], env={})
        self.assertEqual(rc1, 0)
        self.assertEqual([r["question_id"] for r in read_jsonl(out1)], [47101])

    def test_max_questions_rejects_non_positive(self):
        for bad in ("0", "-3", "abc"):
            with self.assertRaises(SystemExit):
                mm.build_parser().parse_args(["--max-questions", bad])

    def test_out_path_parent_directory_is_created(self):
        nested = os.path.join(self.tmpdir, "deep", "dir", "run.jsonl")
        rc, _, err = run_cli(["--out", nested], env={})
        self.assertEqual(rc, 0, err)
        self.assertTrue(os.path.isfile(nested))
        self.assertEqual(len(read_jsonl(nested)), 6)

    def test_explicit_dry_run_flag_is_accepted(self):
        rc, out, _ = run_cli(["--dry-run", "--max-questions", "1", "--out", self.out], env={})
        self.assertEqual(rc, 0)
        self.assertIn("mode=dry_run", out)

    def test_dry_run_and_live_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit) as ctx:
            mm.build_parser().parse_args(["--dry-run", "--live"])
        self.assertEqual(ctx.exception.code, 2)

    def test_invalid_fixture_path_is_a_fatal_error(self):
        missing = os.path.join(self.tmpdir, "nope.json")
        rc, out, err = run_cli(["--fixture", missing, "--out", self.out], env={})
        self.assertEqual(rc, 2)
        self.assertIn("fatal", err)
        self.assertEqual(out, "")
        self.assertFalse(os.path.exists(self.out))

    def test_malformed_fixture_is_a_fatal_error(self):
        bad = os.path.join(self.tmpdir, "bad.json")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        rc, _, err = run_cli(["--fixture", bad, "--out", self.out], env={})
        self.assertEqual(rc, 2)
        self.assertIn("fatal", err)
        self.assertFalse(os.path.exists(self.out))

    def test_empty_results_fixture_writes_empty_report(self):
        path = write_mutated_fixture(self.tmpdir, lambda p: (p.update({"results": [], "count": 0})))
        rc, out, err = run_cli(["--fixture", path, "--out", self.out], env={})
        self.assertEqual(rc, 0, err)
        self.assertEqual(read_jsonl(self.out), [])
        self.assertIn("questions=0", out)

    def test_limit_remaining_override_flag(self):
        rc, out, err = run_cli(["--limit-remaining-usd", "0.25", "--out", self.out], env={})
        self.assertEqual(rc, 0, err)
        self.assertIn("tier=C_NO_RESEARCH", out)
        records = read_jsonl(self.out)
        self.assertTrue(all(r["tier"] == "C_NO_RESEARCH" for r in records))

    def test_unknown_balance_fixture_defaults_to_tier_c(self):
        path = write_mutated_fixture(self.tmpdir, lambda p: p.pop("mock_limit_remaining_usd", None))
        outcome = run_pipeline_for(["--fixture", path, "--out", self.out], env={})
        self.assertEqual(outcome["summary"]["tier"], "C")
        self.assertIsNone(outcome["summary"]["limit_remaining_usd"])
        records = read_jsonl(self.out)
        self.assertTrue(all(r["tier"] == "C" and len(r["models"]) == 1 for r in records))
        self.assertTrue(all(r["research"]["attempted"] for r in records))
        self.assertEqual(outcome["summary"]["request_counts"]["asknews"], 6)
        self.assertEqual(outcome["summary"]["validated_payloads"], 6)

    def test_missing_mock_as_of_falls_back_to_open_time_date(self):
        path = write_mutated_fixture(self.tmpdir, lambda p: p.pop("mock_as_of", None))
        rc, _, err = run_cli(["--fixture", path, "--max-questions", "1", "--out", self.out], env={})
        self.assertEqual(rc, 0, err)
        self.assertEqual(read_jsonl(self.out)[0]["as_of"], "2026-12-28")

    def test_cli_subprocess_runs_from_another_cwd(self):
        out = os.path.join(self.tmpdir, "sub.jsonl")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run(
            [sys.executable, os.path.join(_HERE, "main.py"), "--out", out],
            cwd=self.tmpdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("mode=dry_run", proc.stdout)
        self.assertIn("submitted=0", proc.stdout)
        self.assertEqual(len(read_jsonl(out)), 6)


# ===========================================================================
# 6. Budget-tier downgrade
# ===========================================================================


class TestBudgetTierDowngrade(_TempDirCase):
    def _run_tier(self, limit_str, name):
        out = os.path.join(self.tmpdir, name)
        outcome = run_pipeline_for(
            ["--dry-run", "--limit-remaining-usd", limit_str, "--out", out], env={}
        )
        return outcome, read_jsonl(out)

    def test_c_no_research_single_model_and_no_asknews(self):
        outcome, records = self._run_tier("0.25", "tier_cnr.jsonl")
        summary = outcome["summary"]
        self.assertEqual(summary["tier"], "C_NO_RESEARCH")
        self.assertEqual(summary["validated_payloads"], 6)
        self.assertEqual(summary["request_counts"]["asknews"], 0)
        self.assertEqual(summary["request_counts"]["openrouter"], 8)  # 6 + 2 base-rate
        self.assertEqual(summary["gate_plan"]["n_models"], 1)
        self.assertFalse(summary["gate_plan"]["allow_research"])
        for record in records:
            self.assertEqual(record["tier"], "C_NO_RESEARCH")
            self.assertEqual(len(record["models"]), 1)
            self.assertEqual(record["models"][0]["name"], mm.DEFAULT_FORECASTER_MODELS[0])
            self.assertFalse(record["research"]["attempted"])
            self.assertIn("tier C_NO_RESEARCH disables research", record["research"]["skipped_reason"])
            self.assertEqual(record["research"]["credits_cost"], 0)
            self.assertEqual(record["research"]["brief_chars"], 0)
            self.assertTrue(record["validation"]["ok"])
            self.assertEqual(record["aggregate"]["n"], 1)

    def test_c_tier_single_model_with_research(self):
        outcome, records = self._run_tier("1.0", "tier_c.jsonl")
        summary = outcome["summary"]
        self.assertEqual(summary["tier"], "C")
        self.assertEqual(summary["request_counts"]["asknews"], 6)
        self.assertEqual(summary["request_counts"]["openrouter"], 8)
        for record in records:
            self.assertEqual(len(record["models"]), 1)
            self.assertTrue(record["research"]["attempted"])
            self.assertTrue(record["validation"]["ok"])
            self.assertEqual(record["budget"]["plan"]["free_only"], True)

    def test_a2_tier_two_models_with_research(self):
        outcome, records = self._run_tier("5.0", "tier_a2.jsonl")
        summary = outcome["summary"]
        self.assertEqual(summary["tier"], "A2")
        self.assertEqual(summary["request_counts"]["asknews"], 6)
        self.assertEqual(summary["request_counts"]["openrouter"], 14)  # 12 + 2 base-rate
        for record in records:
            self.assertEqual(len(record["models"]), 2)
            self.assertEqual(
                [m["name"] for m in record["models"]], list(mm.DEFAULT_FORECASTER_MODELS[:2])
            )
            self.assertTrue(record["research"]["attempted"])
            self.assertTrue(record["validation"]["ok"])
            self.assertEqual(record["aggregate"]["n"], 2)

    def test_a_and_b_tiers_run_three_forecasters(self):
        for limit, tier, name in (("12.0", "A", "tier_a.jsonl"), ("25.0", "B", "tier_b.jsonl")):
            outcome, records = self._run_tier(limit, name)
            self.assertEqual(outcome["summary"]["tier"], tier)
            self.assertEqual(outcome["summary"]["request_counts"]["openrouter"], 20)
            for record in records:
                self.assertEqual(len(record["models"]), 3)
                self.assertEqual(
                    [m["name"] for m in record["models"]], list(mm.DEFAULT_FORECASTER_MODELS)
                )
                self.assertTrue(record["validation"]["ok"])

    def test_tier_boundaries(self):
        cases = [
            ("20.0", "B"),
            ("19.99", "A"),
            ("10.0", "A"),
            ("9.99", "A2"),
            ("3.0", "A2"),
            ("2.99", "C"),
            ("0.5", "C"),
            ("0.49", "C_NO_RESEARCH"),
            ("0.0", "C_NO_RESEARCH"),
        ]
        for idx, (limit, expected) in enumerate(cases):
            out = os.path.join(self.tmpdir, f"b{idx}.jsonl")
            outcome = run_pipeline_for(
                ["--limit-remaining-usd", limit, "--max-questions", "1", "--out", out], env={}
            )
            self.assertEqual(outcome["summary"]["tier"], expected, limit)

    def test_downgrade_is_monotonic_in_model_count(self):
        counts = []
        research = []
        for idx, limit in enumerate(["25.0", "12.0", "5.0", "1.0", "0.25"]):
            out = os.path.join(self.tmpdir, f"m{idx}.jsonl")
            outcome = run_pipeline_for(
                ["--limit-remaining-usd", limit, "--max-questions", "2", "--out", out], env={}
            )
            records = read_jsonl(out)
            counts.append(len(records[0]["models"]))
            research.append(all(r["research"]["attempted"] for r in records))
        self.assertEqual(counts, [3, 3, 2, 1, 1])
        self.assertEqual(research, [True, True, True, True, False])

    def test_downgraded_runs_still_validate_every_payload(self):
        outcome, records = self._run_tier("0.25", "downgraded.jsonl")
        questions = fixture_questions_by_id()
        self.assertEqual(len(records), 6)
        for record in records:
            ok, reasons = ad.validate_forecast_payload(
                record["payload"], questions[record["question_id"]]
            )
            self.assertTrue(ok, f"{record['question_id']}: {reasons}")

    def test_negative_limit_override_is_rejected_by_cli(self):
        with self.assertRaises(SystemExit):
            mm.build_parser().parse_args(["--limit-remaining-usd", "-1"])


# ===========================================================================
# 7. Live guard and live-mode refusal
# ===========================================================================


def _full_live_env(**over):
    env = {
        "METACULUS_ALLOW_LIVE": "1",
        "METACULUS_TOKEN": "metaculus-token",
        "OPENROUTER_API_KEY": "openrouter-key",
        "METACULUS_TOURNAMENT_SLUG": "test-tournament",
    }
    env.update(over)
    return env


class TestLiveGuard(_TempDirCase):
    def test_guard_requires_env_flag(self):
        problems = mm.check_live_guard({})
        self.assertTrue(any("METACULUS_ALLOW_LIVE" in p for p in problems))
        no_flag = mm.check_live_guard(
            {"METACULUS_TOKEN": "t", "OPENROUTER_API_KEY": "k"}
        )
        self.assertTrue(any("METACULUS_ALLOW_LIVE" in p for p in no_flag))
        for value in ("true", "yes", "0", "2", ""):
            problems = mm.check_live_guard(_full_live_env(METACULUS_ALLOW_LIVE=value))
            self.assertTrue(any("METACULUS_ALLOW_LIVE" in p for p in problems), value)

    def test_guard_requires_secrets(self):
        problems = mm.check_live_guard({"METACULUS_ALLOW_LIVE": "1"})
        joined = " | ".join(problems)
        self.assertIn("METACULUS_TOKEN", joined)
        self.assertIn("OPENROUTER_API_KEY", joined)
        only_token = mm.check_live_guard(
            {"METACULUS_ALLOW_LIVE": "1", "METACULUS_TOKEN": "t"}
        )
        self.assertTrue(any("OPENROUTER_API_KEY" in p for p in only_token))
        self.assertFalse(any("METACULUS_TOKEN" in p for p in only_token))

    def test_guard_passes_with_flag_and_secrets(self):
        self.assertEqual(mm.check_live_guard(_full_live_env()), [])
        with_asknews = _full_live_env(ASKNEWS_CLIENT_ID="cid", ASKNEWS_SECRET="sec")
        self.assertEqual(mm.check_live_guard(with_asknews), [])

    def test_guard_rejects_half_configured_asknews(self):
        problems = mm.check_live_guard(_full_live_env(ASKNEWS_CLIENT_ID="cid"))
        self.assertTrue(any("ASKNEWS_CLIENT_ID" in p and "ASKNEWS_SECRET" in p for p in problems))
        problems = mm.check_live_guard(_full_live_env(ASKNEWS_SECRET="sec"))
        self.assertTrue(any("ASKNEWS_CLIENT_ID" in p for p in problems))

    def test_guard_rejects_forbidden_paid_provider_keys(self):
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "PERPLEXITY_API_KEY"):
            problems = mm.check_live_guard(_full_live_env(**{name: "sk-test"}))
            self.assertTrue(any(name in p for p in problems), name)
        problems = mm.check_live_guard(_full_live_env(SOME_OTHER_API_KEY="sk-test"))
        self.assertTrue(any("SOME_OTHER_API_KEY" in p for p in problems))

    def test_guard_ignores_empty_values_and_ci_runner_tokens(self):
        env = _full_live_env(OPENAI_API_KEY="", ACTIONS_RUNTIME_TOKEN="ci", GITHUB_TOKEN="ci")
        self.assertEqual(mm.check_live_guard(env), [])

    def test_main_live_refused_without_env_flag(self):
        rc, out, err = run_cli(
            ["--live", "--out", self.out],
            env={"METACULUS_TOKEN": "t", "OPENROUTER_API_KEY": "k"},
        )
        self.assertEqual(rc, 2)
        self.assertIn("LIVE BLOCKED", err)
        self.assertIn("METACULUS_ALLOW_LIVE", err)
        self.assertEqual(out, "")
        self.assertFalse(os.path.exists(self.out))

    def test_main_live_refused_without_secrets(self):
        rc, out, err = run_cli(
            ["--live", "--out", self.out], env={"METACULUS_ALLOW_LIVE": "1"}
        )
        self.assertEqual(rc, 2)
        self.assertIn("METACULUS_TOKEN", err)
        self.assertIn("OPENROUTER_API_KEY", err)
        self.assertEqual(out, "")
        self.assertFalse(os.path.exists(self.out))

    def test_main_live_refused_with_forbidden_provider_key(self):
        env = _full_live_env(OPENAI_API_KEY="sk-test")
        rc, _, err = run_cli(["--live", "--out", self.out], env=env)
        self.assertEqual(rc, 2)
        self.assertIn("OPENAI_API_KEY", err)
        self.assertFalse(os.path.exists(self.out))

    def test_run_pipeline_live_raises_live_guard_error(self):
        args = mm.build_parser().parse_args(["--live", "--out", self.out])
        with self.assertRaises(mm.LiveGuardError):
            mm.run_pipeline(args, {})

    def test_live_cli_subprocess_refuses_with_empty_environment(self):
        out = os.path.join(self.tmpdir, "live.jsonl")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run(
            [sys.executable, os.path.join(_HERE, "main.py"), "--live", "--out", out],
            cwd=self.tmpdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("LIVE BLOCKED", proc.stderr)
        self.assertFalse(os.path.exists(out))


# ===========================================================================
# 8. Question-level isolation and failure handling
# ===========================================================================


class TestQuestionIsolation(_TempDirCase):
    def test_invalid_question_is_skipped_without_default_forecast(self):
        def strip_options(payload):
            for post in payload["results"]:
                if post["question"]["id"] == 47103:
                    post["question"]["options"] = None

        path = write_mutated_fixture(self.tmpdir, strip_options)
        rc, out, err = run_cli(["--fixture", path, "--out", self.out], env={})
        self.assertEqual(rc, 0, err)
        records = read_jsonl(self.out)
        self.assertEqual([r["question_id"] for r in records], EXPECTED_IDS)
        bad = [r for r in records if r["question_id"] == 47103][0]
        self.assertTrue(bad["skipped"])
        self.assertIn("invalid question payload", bad["error"])
        self.assertIsNone(bad["payload"])
        self.assertEqual(bad["models"], [])
        self.assertIs(bad["validation"]["ok"], False)
        self.assertIs(bad["submitted"], False)
        good = [r for r in records if r["question_id"] != 47103]
        self.assertEqual(len(good), 5)
        self.assertTrue(all(r["validation"]["ok"] and r["error"] is None for r in good))
        self.assertTrue(all(r["submitted"] is False for r in records))

    def test_unsupported_question_type_is_skipped(self):
        def retype(payload):
            for post in payload["results"]:
                if post["question"]["id"] == 47104:
                    post["question"]["type"] = "date"

        path = write_mutated_fixture(self.tmpdir, retype)
        rc, out, err = run_cli(["--fixture", path, "--out", self.out], env={})
        self.assertEqual(rc, 0, err)
        records = read_jsonl(self.out)
        bad = [r for r in records if r["question_id"] == 47104][0]
        self.assertTrue(bad["skipped"])
        self.assertIn("unsupported question type", bad["error"])
        self.assertIsNone(bad["payload"])
        self.assertEqual(sum(1 for r in records if r["validation"]["ok"]), 5)

    def test_all_models_unparseable_skips_question(self):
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
            dry_llm=NoForecastLLM(bad_kind="prediction"),
        )
        self.assertTrue(record["skipped"])
        self.assertIn("insufficient valid model forecasts", record["error"])
        self.assertIsNone(record["payload"])
        # F9 fail-fast: after two failed slots of three, 0 valid + 1 remaining
        # slot cannot reach min_required=2, so the third slot is never called.
        self.assertEqual(len(record["models"]), 2)
        self.assertTrue(all(not m["ok"] and m["error"] for m in record["models"]))
        self.assertIs(record["submitted"], False)

    def test_one_unparseable_model_still_aggregates_remaining_two(self):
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
            dry_llm=NoForecastLLM(bad_model=mm.DEFAULT_FORECASTER_MODELS[1], bad_kind="prediction"),
            max_fallbacks=0,
        )
        self.assertFalse(record["skipped"])
        self.assertIsNone(record["error"])
        oks = [m for m in record["models"] if m["ok"]]
        self.assertEqual(len(oks), 2)
        self.assertIn("no 'Probability:", record["models"][1]["error"])
        self.assertEqual(record["models"][1]["fallback_used"], False)
        self.assertEqual(record["models"][1]["primary_model"], mm.DEFAULT_FORECASTER_MODELS[1])
        self.assertEqual(len(record["models"][1]["attempts"]), 1)
        self.assertEqual(record["aggregate"]["n"], 2)
        self.assertTrue(record["validation"]["ok"])
        self.assertEqual(record["aggregate"]["value"], (oks[0]["forecast"] + oks[1]["forecast"]) / 2.0)

    def test_base_rate_failure_leaves_p0_none_and_question_valid(self):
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
        )
        self.assertIsNone(record["p0"])
        self.assertFalse(record["base_rate"]["ok"])
        self.assertIn("base-rate", record["base_rate"]["error"])
        self.assertEqual(len(record["models"]), 3)
        self.assertTrue(all(m["ok"] for m in record["models"]))
        self.assertTrue(record["validation"]["ok"])
        self.assertIsNotNone(record["guardrail"]["final"])

    def test_research_gate_error_is_handled_without_crashing(self):
        gate, metaculus, openrouter, asknews = direct_adapters(0.25)  # C_NO_RESEARCH
        question = fixture_questions_by_id()[47105]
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
            dry_llm=mm.DryRunLLM(),
        )
        self.assertFalse(record["research"]["attempted"])
        self.assertEqual(len(asknews.client.dry_run_log), 0)
        self.assertTrue(record["validation"]["ok"])
        self.assertEqual(len(record["models"]), 1)

    def test_build_comment_contains_audit_fields(self):
        rec = {
            "p0": 0.29,
            "models": [{"name": "m1", "ok": True, "forecast": 0.6}],
            "aggregate": {"method": "linear", "n": 1, "value": 0.6},
            "guardrail": {"lambda": 0.9, "after_shrink": 0.6, "base_rate_cap": False, "final": 0.55},
            "budget": {"tier": "B", "limit_remaining": 25.0, "spent_usd": 0.0},
        }
        question = {"type": "binary", "title": "T"}
        text = mm.build_comment(rec, question)
        self.assertIn("Forecast summary (private)", text)
        self.assertIn("lambda", text)
        self.assertIn("base_rate_cap", text)
        self.assertIn("final", text)
        self.assertIn("tier=B", text)


# ===========================================================================
# 9. File hygiene
# ===========================================================================


class TestFileHygiene(unittest.TestCase):
    def test_main_py_is_ascii_only(self):
        for name in ("main.py", "test_main_e2e.py"):
            with open(os.path.join(_HERE, name), "r", encoding="utf-8") as fh:
                text = fh.read()
            bad = [(i, ch) for i, ch in enumerate(text) if ord(ch) > 127]
            self.assertEqual(bad, [], f"{name} contains non-ASCII characters: {bad[:5]}")

    def test_main_py_imports_only_stdlib_and_sibling_modules(self):
        with open(os.path.join(_HERE, "main.py"), "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        allowed = {
            "__future__",
            "argparse",
            "hashlib",
            "json",
            "math",
            "os",
            "re",
            "sys",
            "dataclasses",
            "datetime",
            "decimal",
            "time",
            "typing",
            "adapters",
            "aggregate",
            "budget_gate",
            "calibration_750",
            "guardrails",
            "state_store",
        }
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module.split(".")[0])
        self.assertEqual(imported - allowed, set())

    def test_main_py_public_api_present(self):
        for attr in (
            "DryRunLLM",
            "ResponseParseError",
            "LiveGuardError",
            "parse_probability_response",
            "parse_category_response",
            "parse_percentile_response",
            "parse_base_rate_response",
            "parse_forecast_response",
            "build_base_rate_messages",
            "build_forecast_messages",
            "load_fixture",
            "check_live_guard",
            "build_comment",
            "process_question",
            "run_pipeline",
            "build_parser",
            "main",
        ):
            self.assertTrue(hasattr(mm, attr), attr)
        self.assertTrue(all(m.endswith(":free") for m in mm.DEFAULT_FORECASTER_MODELS))
        self.assertEqual(len(mm.DEFAULT_FORECASTER_MODELS), 3)

    def test_main_py_guardrail_and_gate_defaults_are_strict(self):
        self.assertEqual(mm.LIVE_ENV_FLAG, "METACULUS_ALLOW_LIVE")
        self.assertEqual(mm.REQUIRED_LIVE_SECRETS, ("METACULUS_TOKEN", "OPENROUTER_API_KEY"))
        self.assertTrue(os.path.isfile(mm.DEFAULT_FIXTURE_PATH))
        self.assertTrue(mm.DEFAULT_OUT_PATH.endswith(os.path.join("logs", "run_report.jsonl")))
        self.assertTrue(mm.DEFAULT_STATE_PATH.endswith(os.path.join("logs", "submission_state.json")))
        self.assertEqual(
            mm.FORECAST_TYPES,
            ("binary", "multiple_choice", "numeric", "discrete"),
        )
        self.assertEqual(set(mm.SUPPORTED_TYPES), set(mm.FORECAST_TYPES))


# ===========================================================================
# 10. Submission state store (idempotency: one forecast per question)
# ===========================================================================


import state_store as ss  # noqa: E402


class TestSubmissionStateStore(_TempDirCase):
    def setUp(self):
        super().setUp()
        self.state_dir = os.path.join(self.tmpdir, "state")
        self.state = os.path.join(self.state_dir, "submission_state.json")

    def test_missing_state_is_empty_and_does_not_create_file(self):
        store = ss.SubmissionStateStore(self.state)
        self.assertFalse(store.is_submitted(47101))
        self.assertEqual(store.records, {})
        self.assertEqual(store.submitted_ids(), [])
        self.assertFalse(os.path.exists(self.state))
        self.assertEqual(store.warnings, [])

    def test_mark_submitted_persists_and_reloads(self):
        store = ss.SubmissionStateStore(self.state)
        rec = store.mark_submitted(
            47101, run_id="r1", submit_http=201, post_id=9001, title="Q", now="2026-12-28T00:07:41Z"
        )
        self.assertTrue(rec["submitted"])
        self.assertEqual(rec["status"], "submitted")
        self.assertEqual(rec["submit_http"], 201)
        self.assertEqual(rec["submitted_at"], "2026-12-28T00:07:41Z")
        self.assertTrue(os.path.isfile(self.state))
        with open(self.state, "rb") as fh:
            raw = fh.read()
        self.assertEqual([b for b in raw if b > 127], [])
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["version"], ss.STATE_VERSION)
        self.assertIn("47101", doc["records"])
        reloaded = ss.SubmissionStateStore(self.state)
        self.assertTrue(reloaded.is_submitted(47101))
        self.assertFalse(reloaded.is_submitted(47102))
        self.assertEqual(reloaded.record_for(47101)["post_id"], 9001)
        self.assertEqual(reloaded.submitted_ids(), ["47101"])

    def test_single_record_per_question_id(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        store.mark_submitted(47101, run_id="r2", submit_http=200)
        with open(self.state, "r", encoding="utf-8") as fh:
            doc = json.loads(fh.read())
        self.assertEqual(list(doc["records"].keys()), ["47101"])
        self.assertEqual(doc["records"]["47101"]["run_id"], "r2")
        self.assertEqual(doc["records"]["47101"]["attempts"], 2)

    def test_failed_attempt_is_retryable(self):
        store = ss.SubmissionStateStore(self.state)
        rec = store.mark_failed(47103, run_id="r1", error="submit failed: 503")
        self.assertFalse(rec["submitted"])
        self.assertEqual(rec["status"], "failed")
        self.assertFalse(store.is_submitted(47103))
        reloaded = ss.SubmissionStateStore(self.state)
        self.assertFalse(reloaded.is_submitted(47103))
        self.assertIn("503", reloaded.record_for(47103)["last_error"])
        done = reloaded.mark_submitted(47103, run_id="r2", submit_http=201)
        self.assertTrue(done["submitted"])
        self.assertEqual(done["attempts"], 2)
        self.assertIsNone(done["last_error"])
        self.assertTrue(reloaded.is_submitted(47103))
        self.assertTrue(ss.SubmissionStateStore(self.state).is_submitted(47103))

    def test_failed_attempt_cannot_downgrade_submitted(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47104, run_id="r1", submit_http=201)
        out = store.mark_failed(47104, run_id="r2", error="late failure")
        self.assertTrue(out["submitted"])
        self.assertTrue(store.is_submitted(47104))
        self.assertTrue(ss.SubmissionStateStore(self.state).is_submitted(47104))

    def test_atomic_save_leaves_no_temp_files(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        store.mark_submitted(47102, run_id="r1", submit_http=201)
        names = sorted(os.listdir(self.state_dir))
        self.assertEqual(names, ["submission_state.json", "submission_state.json.bak"])
        self.assertFalse(any(".tmp" in name or name.startswith(".state-") for name in names))

    def test_save_failure_keeps_previous_state_and_rolls_back_memory(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        original_replace = ss.os.replace

        def failing_replace(src, dst):
            if os.path.abspath(dst) == os.path.abspath(self.state):
                raise OSError("simulated disk error")
            return original_replace(src, dst)

        ss.os.replace = failing_replace
        try:
            with self.assertRaises(ss.StateStoreError):
                store.mark_submitted(47102, run_id="r1", submit_http=201)
        finally:
            ss.os.replace = original_replace
        self.assertFalse(store.is_submitted(47102))
        self.assertTrue(store.is_submitted(47101))
        reloaded = ss.SubmissionStateStore(self.state)
        self.assertTrue(reloaded.is_submitted(47101))
        self.assertFalse(reloaded.is_submitted(47102))
        leftovers = [n for n in os.listdir(self.state_dir) if ".tmp" in n]
        self.assertEqual(leftovers, [])

    def test_corrupt_state_is_quarantined_and_backup_recovers(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        store.mark_submitted(47102, run_id="r1", submit_http=201)
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        recovered = ss.SubmissionStateStore(self.state)
        self.assertTrue(recovered.recovered_from_backup)
        self.assertTrue(recovered.warnings)
        self.assertIsNotNone(recovered.quarantined_path)
        self.assertTrue(os.path.isfile(recovered.quarantined_path))
        # F3: the recovered document is re-persisted as the main file immediately,
        # even though this run has not called save()/mark_* yet.
        self.assertTrue(os.path.isfile(self.state))
        self.assertTrue(recovered.is_submitted(47101))
        self.assertFalse(recovered.is_submitted(47102))
        # next load (no intervening save) still has the recovered record
        reloaded = ss.SubmissionStateStore(self.state)
        self.assertFalse(reloaded.recovered_from_backup)
        self.assertEqual(reloaded.warnings, [])
        self.assertEqual(reloaded.submitted_ids(), ["47101"])
        recovered.mark_submitted(47103, run_id="r2", submit_http=201)
        self.assertEqual(
            ss.SubmissionStateStore(self.state).submitted_ids(), ["47101", "47103"]
        )

    def test_corrupt_state_without_backup_starts_empty(self):
        os.makedirs(self.state_dir, exist_ok=True)
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("[]")
        store = ss.SubmissionStateStore(self.state)
        self.assertFalse(store.recovered_from_backup)
        self.assertEqual(store.records, {})
        self.assertIsNotNone(store.quarantined_path)
        self.assertTrue(os.path.isfile(store.quarantined_path))
        self.assertTrue(store.warnings)

    def test_wrong_version_and_bad_shape_are_quarantined(self):
        os.makedirs(self.state_dir, exist_ok=True)
        with open(self.state, "w", encoding="utf-8") as fh:
            json.dump({"version": 99, "records": {}}, fh)
        first = ss.SubmissionStateStore(self.state)
        self.assertEqual(first.records, {})
        self.assertTrue(first.warnings)
        self.assertFalse(os.path.exists(self.state))
        with open(self.state, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "records": []}, fh)
        second = ss.SubmissionStateStore(self.state)
        self.assertEqual(second.records, {})
        self.assertTrue(second.warnings)

    def test_read_only_store_refuses_writes(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        reader = ss.SubmissionStateStore(self.state, read_only=True)
        self.assertTrue(reader.is_submitted(47101))
        with self.assertRaises(ss.StateStoreError):
            reader.mark_submitted(47102, run_id="r2", submit_http=201)
        with self.assertRaises(ss.StateStoreError):
            reader.mark_failed(47102, error="x")
        with self.assertRaises(ss.StateStoreError):
            reader.save()

    def test_invalid_question_ids_rejected(self):
        store = ss.SubmissionStateStore(self.state)
        for bad in (None, True, 0, -5, "", "   "):
            with self.assertRaises(ValueError):
                store.mark_submitted(bad, run_id="r1", submit_http=201)
            self.assertFalse(store.is_submitted(bad))
        self.assertFalse(os.path.exists(self.state))

    def test_string_and_int_keys_are_the_same_question(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        self.assertTrue(store.is_submitted("47101"))
        self.assertTrue(store.is_submitted(47101))


# ===========================================================================
# 11. Live pipeline idempotency (fake live adapters, no network)
# ===========================================================================


def _install_fake_live_adapters(testcase, questions, fail_ids=(), submit_errors=None):
    """Swap main's adapters for offline fakes with the same live call shape."""
    calls = {
        "submit": [],
        "models": [],
        "listing": 0,
        "listing_kwargs": [],
        "fail_ids": set(fail_ids),
        "submit_errors": dict(submit_errors or {}),
    }

    class FakeClient:
        def __init__(self):
            self.dry_run_log = []

    class FakeMetaculus:
        def __init__(self, token=None, *, client=None, dry_run=True, **kwargs):
            self.token = token
            self.dry_run = dry_run
            self.client = FakeClient()

        def list_open_questions(self, **kwargs):
            calls["listing"] += 1
            calls["listing_kwargs"].append(kwargs)
            return {
                "dry_run": False,
                "questions": [dict(q) for q in questions],
                "posts": len(questions),
                "pages": 1,
                "count": len(questions),
                "next": None,
                "pagination_stopped": None,
                "requests": [],
            }

        def submit_forecast(self, question, forecast, **kwargs):
            calls["submit"].append(question.get("id"))
            err = calls["submit_errors"].get(question.get("id"))
            if err is not None:
                raise err
            if question.get("id") in calls["fail_ids"]:
                raise ad.AdapterError("simulated submit failure (503)")
            return {"dry_run": False, "status": 201}

    class FakeOpenRouter:
        def __init__(self, api_key=None, *, client=None, dry_run=True, free_only=True, gate=None, **kwargs):
            self.api_key = api_key
            # dry_run stays True so _complete uses DryRunLLM's deterministic
            # parseable text; the pipeline's own dry_run flag is False (live).
            self.dry_run = True
            self.free_only = free_only
            self.gate = gate
            self.client = FakeClient()

        def fetch_key_limit(self):
            return {"data": {"limit_remaining": 25.0}}

        def chat_completion(
            self,
            model,
            messages,
            *,
            temperature=0.3,
            max_tokens=None,
            response_format=None,
            extra_body=None,
            gate=None,
            kind="prediction",
            est_usd=0.0,
            timeout_s=None,
        ):
            self.gate.authorize(kind, model=model, est_usd=0.0)
            testcase.assertTrue(bg.is_free_model(model), model)
            calls["models"].append(model)
            return {"dry_run": True}

    class FakeAskNews:
        def __init__(self, client_id=None, client_secret=None, *, client=None, dry_run=True, gate=None, **kwargs):
            self.client = FakeClient()

        def news_search(self, query, **kwargs):
            return {"credits_cost": 1, "as_string": "fake research brief"}

    originals = (mm.ad.MetaculusAdapter, mm.ad.OpenRouterAdapter, mm.ad.AskNewsAdapter)
    mm.ad.MetaculusAdapter = FakeMetaculus
    mm.ad.OpenRouterAdapter = FakeOpenRouter
    mm.ad.AskNewsAdapter = FakeAskNews

    def restore():
        mm.ad.MetaculusAdapter, mm.ad.OpenRouterAdapter, mm.ad.AskNewsAdapter = originals

    testcase.addCleanup(restore)
    return calls


class TestLiveIdempotencyPipeline(_TempDirCase):
    def setUp(self):
        super().setUp()
        self.state = os.path.join(self.tmpdir, "submission_state.json")
        self.live = _full_live_env()
        self.questions = list(mm.load_fixture(FIXTURE)["questions"])

    def _run_live(self, out_name="live.jsonl"):
        args = mm.build_parser().parse_args(
            ["--live", "--out", os.path.join(self.tmpdir, out_name), "--state-path", self.state]
        )
        return mm.run_pipeline(args, self.live)

    def test_parser_accepts_state_path(self):
        args = mm.build_parser().parse_args(["--live", "--state-path", "/tmp/x.json"])
        self.assertEqual(args.state_path, "/tmp/x.json")
        self.assertIsNone(mm.build_parser().parse_args([]).state_path)

    def test_first_live_run_submits_then_second_run_skips_everything(self):
        calls = _install_fake_live_adapters(self, self.questions)
        first = self._run_live("first.jsonl")
        summary = first["summary"]
        self.assertEqual(summary["mode"], "live")
        self.assertEqual(summary["submitted"], 6)
        self.assertEqual(summary["skipped"], 0)
        self.assertEqual(summary["already_submitted_skipped"], 0)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["state_path"], os.path.abspath(self.state))
        self.assertEqual(calls["submit"], EXPECTED_IDS)
        self.assertEqual(len(calls["models"]), 20)  # 6 predictions x3 + 2 base rates
        self.assertTrue(all(m in mm.DEFAULT_FORECASTER_MODELS for m in calls["models"]))
        records = read_jsonl(os.path.join(self.tmpdir, "first.jsonl"))
        self.assertTrue(all(r["submitted"] is True for r in records))
        self.assertTrue(all(r["submit_http"] == 201 for r in records))
        self.assertTrue(all(r["state_write_error"] is None for r in records))
        store = ss.SubmissionStateStore(self.state)
        self.assertEqual(store.submitted_ids(), [str(i) for i in EXPECTED_IDS])
        self.assertEqual(store.record_for(47101)["submit_http"], 201)

        second = self._run_live("second.jsonl")
        summary2 = second["summary"]
        self.assertEqual(summary2["submitted"], 0)
        self.assertEqual(summary2["skipped"], 6)
        self.assertEqual(summary2["already_submitted_skipped"], 6)
        self.assertEqual(summary2["errors"], 0)
        self.assertEqual(summary2["validated_payloads"], 0)
        self.assertEqual(calls["submit"], EXPECTED_IDS)  # no new submit calls
        self.assertEqual(len(calls["models"]), 20)  # no new model calls
        records2 = read_jsonl(os.path.join(self.tmpdir, "second.jsonl"))
        self.assertEqual([r["question_id"] for r in records2], EXPECTED_IDS)
        for r in records2:
            self.assertTrue(r["skipped"])
            self.assertEqual(r["skip_reason"], "already_submitted")
            self.assertFalse(r["submitted"])
            self.assertIsNone(r["error"])
            self.assertIsNone(r["payload"])
            self.assertIsNone(r["tier"])
            self.assertEqual(r["budget"]["questions"], 0)
            self.assertTrue(r["dry_run"] is False)

    def test_only_questions_missing_from_state_are_submitted(self):
        calls = _install_fake_live_adapters(self, self.questions)
        store = ss.SubmissionStateStore(self.state)
        for qid in (47101, 47102, 47103, 47104):
            store.mark_submitted(qid, run_id="old", submit_http=201)
        outcome = self._run_live()
        self.assertEqual(outcome["summary"]["submitted"], 2)
        self.assertEqual(outcome["summary"]["already_submitted_skipped"], 4)
        self.assertEqual(calls["submit"], [47105, 47106])
        self.assertEqual(
            ss.SubmissionStateStore(self.state).submitted_ids(),
            [str(i) for i in EXPECTED_IDS],
        )

    def test_failed_submit_is_retried_on_the_next_run(self):
        calls = _install_fake_live_adapters(self, self.questions, fail_ids={47101})
        first = self._run_live("run1.jsonl")
        self.assertEqual(first["summary"]["submitted"], 5)
        self.assertEqual(first["summary"]["errors"], 1)
        records = {r["question_id"]: r for r in first["records"]}
        self.assertFalse(records[47101]["submitted"])
        self.assertIn("submit failed", records[47101]["error"])
        store = ss.SubmissionStateStore(self.state)
        self.assertFalse(store.is_submitted(47101))
        self.assertEqual(store.record_for(47101)["status"], "failed")
        self.assertTrue(store.is_submitted(47102))

        # Retry run: the failed question is attempted again, the 5 successes skip.
        calls["submit"].clear()
        calls["fail_ids"].clear()
        second = self._run_live("run2.jsonl")
        self.assertEqual(second["summary"]["submitted"], 1)
        self.assertEqual(second["summary"]["already_submitted_skipped"], 5)
        self.assertEqual(second["summary"]["errors"], 0)
        self.assertEqual(calls["submit"], [47101])
        self.assertEqual(
            ss.SubmissionStateStore(self.state).submitted_ids(),
            [str(i) for i in EXPECTED_IDS],
        )
        rec = ss.SubmissionStateStore(self.state).record_for(47101)
        self.assertEqual(rec["attempts"], 2)
        self.assertIsNone(rec["last_error"])

    def test_dry_run_never_reads_or_writes_state(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="old", submit_http=201)
        with open(self.state, "rb") as fh:
            before = fh.read()
        args = mm.build_parser().parse_args(
            ["--dry-run", "--out", self.out, "--state-path", self.state]
        )
        outcome = mm.run_pipeline(args, {})
        self.assertEqual(outcome["summary"]["submitted"], 0)
        self.assertEqual(outcome["summary"]["already_submitted_skipped"], 0)
        self.assertIsNone(outcome["summary"]["state_path"])
        records = read_jsonl(self.out)
        self.assertEqual(len(records), 6)
        self.assertTrue(all(r["skip_reason"] is None for r in records))
        self.assertEqual(records[0]["validation"]["ok"], True)
        with open(self.state, "rb") as fh:
            after = fh.read()
        self.assertEqual(before, after)
        fresh = os.path.join(self.tmpdir, "never_created.json")
        args2 = mm.build_parser().parse_args(
            ["--dry-run", "--out", self.out, "--state-path", fresh]
        )
        mm.run_pipeline(args2, {})
        self.assertFalse(os.path.exists(fresh))

    def test_state_write_error_is_logged_without_undoing_submission(self):
        _install_fake_live_adapters(self, self.questions[:1])
        original = ss.SubmissionStateStore.mark_submitted

        def broken(self, *args, **kwargs):
            raise ss.StateStoreError("simulated disk full")

        ss.SubmissionStateStore.mark_submitted = broken
        try:
            outcome = self._run_live("broken.jsonl")
        finally:
            ss.SubmissionStateStore.mark_submitted = original
        self.assertEqual(outcome["summary"]["submitted"], 1)
        rec = outcome["records"][0]
        self.assertTrue(rec["submitted"])
        self.assertIn("StateStoreError", rec["state_write_error"])
        self.assertFalse(ss.SubmissionStateStore(self.state).is_submitted(47101))


# ===========================================================================
# 12. F1-F8 regression tests (independent review 2026-12-23)
# ===========================================================================


try:  # PyYAML is optional: the rest of the scaffold stays stdlib-only
    import yaml as _yaml  # type: ignore
    _HAVE_YAML = True
except Exception:  # pragma: no cover
    _yaml = None
    _HAVE_YAML = False


class TestStateRecoveryRegression(_TempDirCase):
    """F3 backup recovery persistence, F5 uncertain record, F8 daily counter."""

    def setUp(self):
        super().setUp()
        self.state_dir = os.path.join(self.tmpdir, "state")
        self.state = os.path.join(self.state_dir, "submission_state.json")

    def test_f3_backup_recovery_persists_without_any_save_in_run_a(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        store.mark_submitted(47102, run_id="r1", submit_http=201)
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("{broken")
        run_a = ss.SubmissionStateStore(self.state)
        self.assertTrue(run_a.recovered_from_backup)
        self.assertTrue(run_a.is_submitted(47101))
        self.assertFalse(run_a.is_submitted(47102))
        # run A ends WITHOUT any mark_*/save call: the main file is already back
        self.assertTrue(os.path.isfile(self.state))
        run_b = ss.SubmissionStateStore(self.state)
        self.assertFalse(run_b.recovered_from_backup)
        self.assertEqual(run_b.warnings, [])
        self.assertEqual(run_b.submitted_ids(), ["47101"])

    def test_f3_missing_main_file_recovers_from_backup_and_persists(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        store.mark_submitted(47102, run_id="r1", submit_http=201)
        os.unlink(self.state)  # main gone, .bak (47101) remains
        recovered = ss.SubmissionStateStore(self.state)
        self.assertTrue(recovered.recovered_from_backup)
        self.assertIsNone(recovered.quarantined_path)
        self.assertFalse(recovered.unrecovered_corruption)
        self.assertTrue(recovered.warnings)
        self.assertTrue(recovered.is_submitted(47101))
        self.assertTrue(os.path.isfile(self.state))
        again = ss.SubmissionStateStore(self.state)
        self.assertEqual(again.submitted_ids(), ["47101"])
        self.assertFalse(again.recovered_from_backup)

    def test_f5_uncertain_record_blocks_retry_and_cannot_be_downgraded(self):
        store = ss.SubmissionStateStore(self.state)
        rec = store.mark_uncertain(47101, run_id="r1", error="timeout")
        self.assertEqual(rec["status"], ss.STATUS_UNCERTAIN)
        self.assertFalse(rec["submitted"])
        self.assertTrue(store.is_uncertain(47101))
        self.assertFalse(store.is_submitted(47101))
        kept = store.mark_failed(47101, run_id="r2", error="x")
        self.assertEqual(kept["status"], ss.STATUS_UNCERTAIN)
        reloaded = ss.SubmissionStateStore(self.state)
        self.assertTrue(reloaded.is_uncertain(47101))
        done = reloaded.mark_submitted(47101, run_id="r3", submit_http=201)
        self.assertTrue(done["submitted"])
        self.assertEqual(done["attempts"], 2)
        self.assertFalse(reloaded.is_uncertain(47101))

    def test_f5_uncertain_never_downgrades_submitted(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="r1", submit_http=201)
        out = store.mark_uncertain(47101, run_id="r2", error="late timeout")
        self.assertTrue(out["submitted"])
        self.assertTrue(store.is_submitted(47101))
        self.assertFalse(store.is_uncertain(47101))

    def test_f8_daily_call_counter_persists_and_rolls_over_utc_date(self):
        store = ss.SubmissionStateStore(self.state)
        self.assertEqual(store.openrouter_calls_today(now="2026-12-28T10:00:00Z"), 0)
        self.assertEqual(store.record_openrouter_call(2, now="2026-12-28T10:00:00Z"), 2)
        self.assertEqual(store.record_openrouter_call(1, now="2026-12-28T23:59:59Z"), 3)
        reloaded = ss.SubmissionStateStore(self.state)
        self.assertEqual(reloaded.openrouter_calls_today(now="2026-12-28T23:59:59Z"), 3)
        self.assertEqual(reloaded.openrouter_calls_today(now="2026-12-29T00:00:00Z"), 0)
        self.assertEqual(reloaded.record_openrouter_call(1, now="2026-12-29T00:00:00Z"), 1)
        with open(self.state, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertEqual(doc["daily_calls"], {"utc_date": "2026-12-29", "count": 1})
        with self.assertRaises(ValueError):
            reloaded.record_openrouter_call(0)
        reader = ss.SubmissionStateStore(self.state, read_only=True)
        with self.assertRaises(ss.StateStoreError):
            reader.record_openrouter_call(1)

    def test_f8_malformed_daily_calls_resets_to_zero(self):
        os.makedirs(self.state_dir, exist_ok=True)
        with open(self.state, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "records": {}, "daily_calls": {"utc_date": "x", "count": -5}}, fh)
        store = ss.SubmissionStateStore(self.state)
        self.assertEqual(store.openrouter_calls_today(), 0)
        self.assertEqual(store.daily_calls, {"utc_date": None, "count": 0})


class TestLiveHardGuardsAndBudget(_TempDirCase):
    """F2 tournament guard, F4 state health summary, F5 uncertain submit, F8 cap."""

    def setUp(self):
        super().setUp()
        self.state = os.path.join(self.tmpdir, "submission_state.json")
        self.live = _full_live_env()
        self.questions = list(mm.load_fixture(FIXTURE)["questions"])

    def _args(self, *extra, out_name="live.jsonl"):
        return [
            "--live",
            "--out",
            os.path.join(self.tmpdir, out_name),
            "--state-path",
            self.state,
            *extra,
        ]

    def test_f2_live_refuses_without_tournament_slug(self):
        calls = _install_fake_live_adapters(self, self.questions)
        env = _full_live_env()
        env.pop("METACULUS_TOURNAMENT_SLUG")
        with self.assertRaises(ValueError) as ctx:
            mm.run_pipeline(mm.build_parser().parse_args(self._args()), env)
        self.assertIn("tournament", str(ctx.exception))
        self.assertEqual(calls["listing"], 0)
        self.assertEqual(calls["submit"], [])
        with self.assertRaises(ValueError):
            mm.run_pipeline(
                mm.build_parser().parse_args(self._args("--tournament", "   ")), env
            )
        self.assertEqual(calls["listing"], 0)

    def test_f2_live_cli_exit_2_without_slug(self):
        env = _full_live_env()
        env.pop("METACULUS_TOURNAMENT_SLUG")
        rc, out, err = run_cli(self._args(), env=env)
        self.assertEqual(rc, 2)
        self.assertIn("tournament", err)
        self.assertEqual(out, "")

    def test_f2_tournament_slug_reaches_listing_filter(self):
        calls = _install_fake_live_adapters(self, self.questions[:1])
        outcome = mm.run_pipeline(mm.build_parser().parse_args(self._args()), self.live)
        self.assertEqual(outcome["summary"]["submitted"], 1)
        self.assertEqual(calls["listing"], 1)
        self.assertEqual(calls["listing_kwargs"][0]["tournaments"], ["test-tournament"])
        mm.run_pipeline(
            mm.build_parser().parse_args(
                self._args("--tournament", "cli-slug", "--max-questions", "1", out_name="two.jsonl")
            ),
            self.live,
        )
        self.assertEqual(calls["listing_kwargs"][1]["tournaments"], ["cli-slug"])

    def test_f4_unrecovered_corruption_fails_closed(self):
        os.makedirs(os.path.dirname(self.state), exist_ok=True)
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        calls = _install_fake_live_adapters(self, self.questions)
        with self.assertRaises(ss.StateStoreError) as ctx:
            mm.run_pipeline(mm.build_parser().parse_args(self._args()), self.live)
        self.assertIn("no valid backup", str(ctx.exception))
        self.assertEqual(calls["listing"], 0)
        self.assertEqual(calls["submit"], [])
        self.assertFalse(os.path.exists(self.state))
        leftovers = [n for n in os.listdir(self.tmpdir) if ".corrupt-" in n]
        self.assertEqual(len(leftovers), 1)

    def test_f4_explicit_reset_flag_allows_run_and_surfaces_warnings(self):
        os.makedirs(os.path.dirname(self.state), exist_ok=True)
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        calls = _install_fake_live_adapters(self, self.questions[:1])
        env = _full_live_env(METACULUS_ALLOW_STATE_RESET="1")
        outcome = mm.run_pipeline(mm.build_parser().parse_args(self._args()), env)
        summary = outcome["summary"]
        self.assertEqual(summary["submitted"], 1)
        self.assertTrue(summary["state_warnings"])
        self.assertFalse(summary["state_recovered_from_backup"])
        self.assertIsNotNone(summary["state_quarantined_path"])
        self.assertIsNone(outcome["records"][0]["state_write_error"])
        self.assertEqual(len(calls["submit"]), 1)

    def test_f4_cli_prints_state_warnings_to_stderr_with_reset_flag(self):
        os.makedirs(os.path.dirname(self.state), exist_ok=True)
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        _install_fake_live_adapters(self, self.questions[:1])
        env = _full_live_env(METACULUS_ALLOW_STATE_RESET="1")
        rc, out_text, err = run_cli(self._args(), env=env)
        self.assertEqual(rc, 0, err)
        self.assertIn("STATE WARNING", err)
        self.assertIn("corrupt", err)
        self.assertIn("daily_calls=", out_text)

    def test_f4_summary_reports_clean_state_fields(self):
        _install_fake_live_adapters(self, self.questions[:1])
        outcome = mm.run_pipeline(mm.build_parser().parse_args(self._args()), self.live)
        summary = outcome["summary"]
        self.assertEqual(summary["state_warnings"], [])
        self.assertFalse(summary["state_recovered_from_backup"])
        self.assertIsNone(summary["state_quarantined_path"])

    def test_f4_recovered_backup_run_reports_recovery_and_continues(self):
        store = ss.SubmissionStateStore(self.state)
        store.mark_submitted(47101, run_id="old", submit_http=201)
        store.mark_submitted(47102, run_id="old", submit_http=201)
        with open(self.state, "w", encoding="utf-8") as fh:
            fh.write("{not valid json")
        calls = _install_fake_live_adapters(self, self.questions)
        outcome = mm.run_pipeline(mm.build_parser().parse_args(self._args()), self.live)
        summary = outcome["summary"]
        self.assertTrue(summary["state_recovered_from_backup"])
        self.assertTrue(summary["state_warnings"])
        self.assertIsNotNone(summary["state_quarantined_path"])
        self.assertEqual(summary["already_submitted_skipped"], 1)
        self.assertEqual(summary["submitted"], 5)
        self.assertEqual(calls["submit"], [47102, 47103, 47104, 47105, 47106])

    def test_f5_uncertain_submit_blocks_resubmit_on_next_run(self):
        err = ad.RetryExhaustedError(
            "POST submit failed after 1 attempt(s): timed out",
            attempts=1,
            last_status=None,
            last_error="timed out",
        )
        calls = _install_fake_live_adapters(
            self, self.questions[:2], submit_errors={47101: err}
        )
        first = mm.run_pipeline(
            mm.build_parser().parse_args(self._args(out_name="r1.jsonl")), self.live
        )
        r1 = {r["question_id"]: r for r in first["records"]}
        self.assertFalse(r1[47101]["submitted"])
        self.assertEqual(r1[47101]["submit_status"], "uncertain")
        self.assertTrue(r1[47101]["submit_uncertain"])
        self.assertIn("manual review", r1[47101]["error"])
        self.assertEqual(r1[47102]["submit_status"], "submitted")
        store = ss.SubmissionStateStore(self.state)
        self.assertTrue(store.is_uncertain(47101))
        self.assertFalse(store.is_submitted(47101))
        self.assertEqual(store.record_for(47101)["status"], "uncertain")

        calls["submit"].clear()
        calls["models"].clear()
        calls["submit_errors"].clear()
        second = mm.run_pipeline(
            mm.build_parser().parse_args(self._args(out_name="r2.jsonl")), self.live
        )
        r2 = {r["question_id"]: r for r in second["records"]}
        self.assertEqual(r2[47101]["skip_reason"], "submit_uncertain_manual_review")
        self.assertTrue(r2[47101]["submit_uncertain"])
        self.assertEqual(r2[47102]["skip_reason"], "already_submitted")
        self.assertEqual(second["summary"]["submitted"], 0)
        self.assertEqual(second["summary"]["uncertain_manual_review_skipped"], 1)
        self.assertEqual(calls["submit"], [])
        self.assertEqual(calls["models"], [])

    def test_f5_clear_rejection_is_failed_and_retried_next_run(self):
        err = ad.AdapterHTTPError("POST returned HTTP 400", status=400, body="bad")
        calls = _install_fake_live_adapters(
            self, self.questions[:1], submit_errors={47101: err}
        )
        first = mm.run_pipeline(
            mm.build_parser().parse_args(self._args(out_name="r1.jsonl")), self.live
        )
        rec = first["records"][0]
        self.assertEqual(rec["submit_status"], "failed")
        self.assertFalse(rec["submit_uncertain"])
        self.assertFalse(ss.SubmissionStateStore(self.state).is_uncertain(47101))
        calls["submit_errors"].clear()
        calls["submit"].clear()
        second = mm.run_pipeline(
            mm.build_parser().parse_args(self._args(out_name="r2.jsonl")), self.live
        )
        self.assertEqual(second["summary"]["submitted"], 1)
        self.assertEqual(calls["submit"], [47101])

    def test_f5_classify_submit_failure(self):
        self.assertEqual(mm.classify_submit_failure(ValueError("bad schema")), "failed")
        self.assertEqual(mm.classify_submit_failure(ad.AdapterConfigError("no token")), "failed")
        self.assertEqual(mm.classify_submit_failure(ad.AdapterTransportError("reset")), "uncertain")
        self.assertEqual(
            mm.classify_submit_failure(
                ad.RetryExhaustedError("x", attempts=1, last_status=None)
            ),
            "uncertain",
        )
        for status in (408, 425, 500, 502, 504):
            self.assertEqual(
                mm.classify_submit_failure(
                    ad.RetryExhaustedError("x", attempts=1, last_status=status)
                ),
                "uncertain",
                status,
            )
            self.assertEqual(
                mm.classify_submit_failure(ad.AdapterHTTPError("x", status=status)),
                "uncertain",
                status,
            )
        for status in (400, 401, 403, 404, 409, 422, 429, 503):
            self.assertEqual(
                mm.classify_submit_failure(ad.AdapterHTTPError("x", status=status)),
                "failed",
                status,
            )
            self.assertEqual(
                mm.classify_submit_failure(
                    ad.RetryExhaustedError("x", attempts=1, last_status=status)
                ),
                "failed",
                status,
            )

    def test_f8_daily_call_cap_stops_calls_and_persists(self):
        calls = _install_fake_live_adapters(self, self.questions)
        outcome = mm.run_pipeline(
            mm.build_parser().parse_args(self._args("--daily-call-cap", "5")), self.live
        )
        summary = outcome["summary"]
        self.assertEqual(summary["daily_call_cap"], 5)
        self.assertEqual(summary["daily_calls_used"], 5)
        self.assertEqual(summary["daily_calls_remaining"], 0)
        self.assertTrue(summary["daily_call_cap_reached"])
        self.assertEqual(len(calls["models"]), 5)
        records = {r["question_id"]: r for r in outcome["records"]}
        self.assertTrue(records[47101]["submitted"])
        self.assertEqual(records[47102]["skip_reason"], "daily_call_cap_reached")
        for qid in (47103, 47104, 47105, 47106):
            self.assertEqual(records[qid]["skip_reason"], "daily_call_cap_reached")
            self.assertTrue(records[qid]["daily_call_cap_reached"])
        self.assertEqual(summary["submitted"], 1)
        self.assertEqual(ss.SubmissionStateStore(self.state).openrouter_calls_today(), 5)

        calls["models"].clear()
        calls["submit"].clear()
        second = mm.run_pipeline(
            mm.build_parser().parse_args(
                self._args("--daily-call-cap", "5", out_name="r2.jsonl")
            ),
            self.live,
        )
        self.assertEqual(second["summary"]["daily_calls_used"], 5)
        self.assertEqual(len(calls["models"]), 0)
        self.assertEqual(calls["submit"], [])
        self.assertEqual(second["summary"]["already_submitted_skipped"], 1)
        self.assertEqual(second["summary"]["errors"], 5)

    def test_f8_cap_survives_restart_and_default_is_40(self):
        args = mm.build_parser().parse_args([])
        self.assertEqual(args.daily_call_cap, 40)
        self.assertEqual(mm.DEFAULT_DAILY_CALL_CAP, 40)
        with self.assertRaises(SystemExit):
            mm.build_parser().parse_args(["--daily-call-cap", "0"])
        store = ss.SubmissionStateStore(self.state)
        store.record_openrouter_call(38)
        calls = _install_fake_live_adapters(self, self.questions)
        outcome = mm.run_pipeline(
            mm.build_parser().parse_args(self._args(out_name="capped.jsonl")), self.live
        )
        self.assertEqual(outcome["summary"]["daily_calls_used"], 40)
        self.assertEqual(outcome["summary"]["daily_calls_remaining"], 0)
        self.assertTrue(outcome["summary"]["daily_call_cap_reached"])
        self.assertEqual(len(calls["models"]), 2)
        self.assertEqual(outcome["summary"]["submitted"], 0)


class FailingModelOpenRouter(ad.OpenRouterAdapter):
    """Dry-run OpenRouter adapter that raises HTTP 429 for selected models."""

    def __init__(self, bad_models, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bad_models = set(bad_models)
        self.called_models = []

    def chat_completion(self, model, messages, *args, **kwargs):
        self.called_models.append(model)
        if model in self.bad_models:
            raise ad.AdapterHTTPError(
                "POST https://openrouter.ai/api/v1/chat/completions returned HTTP 429: rate limited",
                status=429,
                body="rate limited",
                method="POST",
                url="https://openrouter.ai/api/v1/chat/completions",
            )
        return super().chat_completion(model, messages, *args, **kwargs)


class StubLiveOpenRouter:
    """Minimal live-shaped OpenRouter stub (finish_reason + max_tokens capture)."""

    def __init__(self, gate, finish_reason="length"):
        self.gate = gate
        self.dry_run = False
        self.finish_reason = finish_reason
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
        self.calls.append({"model": model, "kind": kind, "max_tokens": max_tokens})
        (gate or self.gate).authorize(kind, model=model, est_usd=0.0)
        if kind == "base_rate":
            content = json.dumps(
                {"reference_class": "ref", "p0_percent": 40, "reasoning": "x"}
            )
        else:
            content = "Probability: 40%"
        return {
            "dry_run": False,
            "content": content,
            "finish_reason": self.finish_reason,
            "model": model,
            "cost_usd": 0.0,
            "usage": {},
        }


class StubMetaculus:
    def __init__(self):
        self.submitted = []

    def submit_forecast(self, question, forecast, **kwargs):
        self.submitted.append(question.get("id"))
        return {"dry_run": False, "status": 201}


class TestFallbackModelsAndTokenBudget(_TempDirCase):
    """F6 fallback roster wiring and F7 max_tokens + finish_reason."""

    def _process(self, question, openrouter, gate, dry_run=True, metaculus=None):
        return mm.process_question(
            question,
            run_id="fb",
            dry_run=dry_run,
            as_of="2026-12-28",
            research_hint="brief",
            gate=gate,
            metaculus=metaculus if metaculus is not None else ad.MetaculusAdapter(dry_run=True),
            openrouter=openrouter,
            asknews=ad.AskNewsAdapter(dry_run=True, gate=gate),
            dry_llm=mm.DryRunLLM(),
        )

    def test_f6_fallback_model_used_when_primary_fails(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)  # tier C: 1 forecaster
        openrouter = FailingModelOpenRouter(
            {mm.DEFAULT_FORECASTER_MODELS[0]}, dry_run=True, free_only=True, gate=gate
        )
        question = fixture_questions_by_id()[47101]
        record = self._process(question, openrouter, gate)
        self.assertFalse(record["skipped"])
        self.assertTrue(record["validation"]["ok"])
        self.assertTrue(record["base_rate"]["ok"])
        self.assertTrue(record["base_rate"]["fallback_used"])
        self.assertEqual(record["base_rate"]["model"], mm.FALLBACK_FORECASTER_MODELS[0])
        self.assertEqual(len(record["base_rate"]["attempts"]), 2)
        self.assertIn("429", record["base_rate"]["attempts"][0]["error"])
        m = record["models"][0]
        self.assertTrue(m["ok"])
        self.assertTrue(m["fallback_used"])
        self.assertEqual(m["primary_model"], mm.DEFAULT_FORECASTER_MODELS[0])
        self.assertEqual(m["name"], mm.FALLBACK_FORECASTER_MODELS[0])
        # F9: the primary model opened the run-level circuit breaker in the
        # base-rate step, so this slot goes straight to the fallback.
        self.assertEqual(len(m["attempts"]), 1)
        self.assertEqual(m["attempts"][0]["model"], mm.FALLBACK_FORECASTER_MODELS[0])
        self.assertTrue(m["attempts"][0]["ok"])
        self.assertEqual(openrouter.called_models.count(mm.DEFAULT_FORECASTER_MODELS[0]), 1)
        self.assertEqual(record["aggregate"]["n"], 1)
        self.assertEqual(openrouter.called_models.count(mm.FALLBACK_FORECASTER_MODELS[0]), 2)

    def test_f6_second_fallback_used_when_primary_and_first_fallback_fail(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)
        bad = {mm.DEFAULT_FORECASTER_MODELS[0], mm.FALLBACK_FORECASTER_MODELS[0]}
        openrouter = FailingModelOpenRouter(bad, dry_run=True, free_only=True, gate=gate)
        question = fixture_questions_by_id()[47102]
        record = self._process(question, openrouter, gate)
        self.assertFalse(record["skipped"])
        m = record["models"][0]
        self.assertEqual(m["name"], mm.FALLBACK_FORECASTER_MODELS[1])
        # F9: both earlier models opened the circuit breaker (base-rate step),
        # so the slot tries only the remaining fallback.
        self.assertEqual(len(m["attempts"]), 1)
        self.assertEqual(m["attempts"][0]["model"], mm.FALLBACK_FORECASTER_MODELS[1])
        self.assertTrue(m["fallback_used"])
        self.assertEqual(openrouter.called_models.count(mm.DEFAULT_FORECASTER_MODELS[0]), 1)
        self.assertEqual(openrouter.called_models.count(mm.FALLBACK_FORECASTER_MODELS[0]), 1)

    def test_f6_all_fallbacks_fail_skips_question(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)
        bad = {mm.DEFAULT_FORECASTER_MODELS[0], *mm.FALLBACK_FORECASTER_MODELS}
        openrouter = FailingModelOpenRouter(bad, dry_run=True, free_only=True, gate=gate)
        question = fixture_questions_by_id()[47103]  # multiple choice: no base rate
        record = self._process(question, openrouter, gate)
        self.assertTrue(record["skipped"])
        self.assertIn("insufficient valid model forecasts", record["error"])
        self.assertEqual(len(record["models"][0]["attempts"]), 3)
        self.assertIn("429", record["models"][0]["error"])

    def test_f6_fallback_cannot_change_tier_model_count(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)  # tier C
        openrouter = FailingModelOpenRouter(
            {mm.DEFAULT_FORECASTER_MODELS[0]}, dry_run=True, free_only=True, gate=gate
        )
        question = fixture_questions_by_id()[47105]  # numeric: no base rate
        record = self._process(question, openrouter, gate)
        self.assertEqual(len(record["models"]), 1)
        self.assertTrue(record["models"][0]["fallback_used"])

    def test_f7_max_tokens_raised_and_finish_reason_recorded(self):
        self.assertGreaterEqual(mm.DEFAULT_MAX_TOKENS, 1800)
        gate = bg.BudgetGate(limit_remaining_usd=None)
        openrouter = StubLiveOpenRouter(gate, finish_reason="length")
        metaculus = StubMetaculus()
        question = fixture_questions_by_id()[47101]
        record = self._process(
            question, openrouter, gate, dry_run=False, metaculus=metaculus
        )
        self.assertTrue(record["submitted"])
        self.assertEqual(record["submit_status"], "submitted")
        self.assertEqual(record["models"][0]["finish_reason"], "length")
        self.assertEqual(record["base_rate"]["finish_reason"], "length")
        self.assertTrue(all(c["max_tokens"] == mm.DEFAULT_MAX_TOKENS for c in openrouter.calls))
        self.assertGreaterEqual(openrouter.calls[0]["max_tokens"], 1800)

    def test_f7_dry_run_jsonl_records_carry_finish_reason_and_high_max_tokens(self):
        outcome = run_pipeline_for(
            ["--dry-run", "--max-questions", "1", "--out", self.out], env={}
        )
        body = outcome["requests"]["openrouter"][0]["json_body"]
        self.assertEqual(body["max_tokens"], mm.DEFAULT_MAX_TOKENS)
        self.assertGreaterEqual(body["max_tokens"], 1800)
        rec = read_jsonl(self.out)[0]
        self.assertIn("finish_reason", rec["models"][0])
        self.assertIn("finish_reason", rec["base_rate"])
        self.assertIn("submit_status", rec)
        self.assertIn("submit_uncertain", rec)
        self.assertIn("attempts", rec["models"][0])


class EmptyLengthOpenRouter:
    """Live-shaped OpenRouter stub: selected models stop at length with empty content."""

    def __init__(self, gate, bad_models=(), finish_reason="length"):
        self.gate = gate
        self.dry_run = False
        self.bad_models = set(bad_models)
        self.finish_reason = finish_reason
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
        if model in self.bad_models:
            return {
                "dry_run": False,
                "content": "",
                "finish_reason": self.finish_reason,
                "model": model,
                "cost_usd": 0.0,
                "usage": {},
            }
        if kind == "base_rate":
            content = json.dumps(
                {"reference_class": "ref", "p0_percent": 40, "reasoning": "x"}
            )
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


class TestCircuitBreakerAndFailFast(unittest.TestCase):
    """F9 (2026-12-24): run-level circuit breaker and early question abort."""

    def test_f9_hard_failure_classification(self):
        cb = mm.ModelCircuitBreaker()
        self.assertTrue(cb.record_failure("a/b:free", ad.AdapterHTTPError("x", status=404)))
        self.assertEqual(cb.snapshot()["a/b:free"], "HTTP 404")
        self.assertTrue(cb.record_failure("c/d:free", ad.AdapterHTTPError("x", status=400)))
        self.assertTrue(
            cb.record_failure("e/f:free", ad.RetryExhaustedError("x", attempts=2, last_status=429))
        )
        self.assertTrue(cb.is_open("e/f:free"))
        # non-hard failures leave the circuit closed
        self.assertFalse(cb.record_failure("g/h:free", ad.AdapterResponseError("content is missing")))
        self.assertFalse(
            cb.record_failure("i/j:free", ad.RetryExhaustedError("x", attempts=2, last_status=503))
        )
        self.assertFalse(cb.record_failure("k/l:free", mm.ResponseParseError("bad answer")))
        self.assertFalse(cb.is_open("g/h:free"))
        self.assertEqual(
            cb.available(["a/b:free", "c/d:free", "e/f:free", "z/z:free"]), ["z/z:free"]
        )

    def test_f9_breaker_skips_opened_model_in_later_questions(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)  # tier C: 1 forecaster
        openrouter = FailingModelOpenRouter(
            {mm.DEFAULT_FORECASTER_MODELS[0]}, dry_run=True, free_only=True, gate=gate
        )
        breaker = mm.ModelCircuitBreaker()
        qs = fixture_questions_by_id()
        for qid in (47101, 47102):
            record = mm.process_question(
                qs[qid],
                run_id="cb",
                dry_run=True,
                as_of="2026-12-28",
                research_hint="brief",
                gate=gate,
                metaculus=ad.MetaculusAdapter(dry_run=True),
                openrouter=openrouter,
                asknews=ad.AskNewsAdapter(dry_run=True, gate=gate),
                dry_llm=mm.DryRunLLM(),
                breaker=breaker,
            )
            self.assertFalse(record["skipped"])
            self.assertTrue(record["base_rate"]["ok"])
        self.assertTrue(breaker.is_open(mm.DEFAULT_FORECASTER_MODELS[0]))
        # the HTTP 429 model was tried once (first base rate) and never again
        self.assertEqual(openrouter.called_models.count(mm.DEFAULT_FORECASTER_MODELS[0]), 1)

    def test_f9_early_abort_after_two_failed_slots_of_three(self):
        gate, metaculus, openrouter, asknews = direct_adapters(25.0)  # tier B: 3 forecasters
        question = fixture_questions_by_id()[47103]  # multiple choice: no base rate
        record = mm.process_question(
            question,
            run_id="ff",
            dry_run=True,
            as_of="2026-12-28",
            research_hint="brief",
            gate=gate,
            metaculus=metaculus,
            openrouter=openrouter,
            asknews=asknews,
            dry_llm=NoForecastLLM(bad_kind="prediction"),
        )
        self.assertTrue(record["skipped"])
        self.assertEqual(len(record["models"]), 2)  # third slot never called
        self.assertTrue(all(not m["ok"] for m in record["models"]))

    def test_f9_roster_replaces_dead_404_model_and_tokens_raised(self):
        self.assertIn("nvidia/nemotron-3.5-super-vl:free", mm.DEFAULT_FORECASTER_MODELS)
        self.assertNotIn("nvidia/nemotron-3-ultra-550b-a55b:free", mm.DEFAULT_FORECASTER_MODELS)
        self.assertEqual(mm.DEFAULT_MAX_TOKENS, 4096)

    def test_p4_roster_is_the_three_20261225_verified_free_models(self):
        self.assertEqual(
            mm.DEFAULT_FORECASTER_MODELS,
            (
                "nvidia/nemotron-3.5-super-vl:free",
                "nvidia/nemotron-3.5-lightning:free",
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            ),
        )
        self.assertEqual(
            mm.FALLBACK_FORECASTER_MODELS,
            ("z-ai/glm-5.3:free", "google/gemma-4-31b-it:free"),
        )
        self.assertTrue(all(m.endswith(":free") for m in mm.DEFAULT_FORECASTER_MODELS))
        self.assertTrue(all(m.endswith(":free") for m in mm.FALLBACK_FORECASTER_MODELS))
        for model in ("recursive/flint-v1.1:free", "prime-intellect/intellect-4:free"):
            self.assertNotIn(model, mm.DEFAULT_FORECASTER_MODELS)
            self.assertNotIn(model, mm.FALLBACK_FORECASTER_MODELS)

    def test_p5_hard_failure_classification_empty_length(self):
        cb = mm.ModelCircuitBreaker()
        exc = mm.EmptyLengthCompletionError(
            "empty", model="a/b:free", finish_reason="length", max_tokens=4096
        )
        self.assertTrue(cb.record_failure("a/b:free", exc))
        self.assertEqual(cb.snapshot()["a/b:free"], "empty content (finish_reason=length)")
        self.assertTrue(cb.is_open("a/b:free"))
        # empty content alone (finish_reason stop/None) stays a plain parse error
        self.assertFalse(cb.record_failure("c/d:free", mm.ResponseParseError("empty completion text")))
        self.assertFalse(cb.is_open("c/d:free"))
        self.assertTrue(mm._is_empty_length_completion("", "length"))
        self.assertTrue(mm._is_empty_length_completion("  \n\t ", "length"))
        self.assertFalse(mm._is_empty_length_completion("", "stop"))
        self.assertFalse(mm._is_empty_length_completion("", None))
        self.assertFalse(mm._is_empty_length_completion("Probability: 40%", "length"))

    def test_p5_empty_length_completion_opens_breaker_for_rest_of_run(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)  # tier C: 1 forecaster
        bad = mm.DEFAULT_FORECASTER_MODELS[0]
        openrouter = EmptyLengthOpenRouter(gate, bad_models={bad})
        breaker = mm.ModelCircuitBreaker()
        qs = fixture_questions_by_id()
        records = []
        for qid in (47101, 47102):
            records.append(
                mm.process_question(
                    qs[qid],
                    run_id="p5",
                    dry_run=False,
                    as_of="2026-12-28",
                    research_hint="brief",
                    gate=gate,
                    metaculus=StubMetaculus(),
                    openrouter=openrouter,
                    asknews=ad.AskNewsAdapter(dry_run=True, gate=gate),
                    dry_llm=mm.DryRunLLM(),
                    breaker=breaker,
                )
            )
        first = records[0]
        self.assertTrue(first["submitted"])
        attempt = first["base_rate"]["attempts"][0]
        self.assertEqual(attempt["model"], bad)
        self.assertEqual(attempt["finish_reason"], "length")
        self.assertIn("finish_reason=length", attempt["error"])
        self.assertTrue(first["base_rate"]["fallback_used"])
        self.assertEqual(first["base_rate"]["model"], mm.FALLBACK_FORECASTER_MODELS[0])
        self.assertEqual(breaker.snapshot()[bad], "empty content (finish_reason=length)")
        # the empty-length model is never called again in this run (question 2)
        self.assertEqual(openrouter.calls.count({"model": bad, "kind": "base_rate"}), 1)
        self.assertEqual(openrouter.calls.count({"model": bad, "kind": "prediction"}), 0)
        second = records[1]
        self.assertTrue(second["submitted"])
        self.assertTrue(all(a["model"] != bad for a in second["base_rate"]["attempts"]))
        self.assertTrue(
            all(
                a["model"] != bad
                for m in second["models"]
                for a in m["attempts"]
            )
        )

    def test_p5_length_with_nonempty_content_does_not_open_breaker(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)
        openrouter = StubLiveOpenRouter(gate, finish_reason="length")
        breaker = mm.ModelCircuitBreaker()
        question = fixture_questions_by_id()[47101]
        record = mm.process_question(
            question,
            run_id="p5b",
            dry_run=False,
            as_of="2026-12-28",
            research_hint="brief",
            gate=gate,
            metaculus=StubMetaculus(),
            openrouter=openrouter,
            asknews=ad.AskNewsAdapter(dry_run=True, gate=gate),
            dry_llm=mm.DryRunLLM(),
            breaker=breaker,
        )
        self.assertTrue(record["submitted"])
        self.assertEqual(record["models"][0]["finish_reason"], "length")
        self.assertEqual(breaker.snapshot(), {})


class _FakeClock:
    """Deterministic monotonic clock for the P-7 run-budget tests."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TestP6ObservabilityAndP7RunBudget(_TempDirCase):
    """P-6 completion log / incremental report and P-7 wall-clock budget."""

    def test_p5_p6_complete_empty_length_raises_and_logs_one_line(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)
        bad = mm.DEFAULT_FORECASTER_MODELS[0]
        openrouter = EmptyLengthOpenRouter(gate, bad_models={bad})
        question = fixture_questions_by_id()[47101]
        messages = mm.build_forecast_messages(
            question, research_brief="", p0=None, p0_reason="", as_of="2026-12-28"
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(mm.EmptyLengthCompletionError) as ctx:
                mm._complete(
                    openrouter,
                    bad,
                    messages,
                    gate=gate,
                    kind="prediction",
                    question=question,
                    dry_llm=mm.DryRunLLM(),
                )
        self.assertEqual(ctx.exception.finish_reason, "length")
        self.assertEqual(ctx.exception.model, bad)
        self.assertEqual(ctx.exception.max_tokens, mm.DEFAULT_MAX_TOKENS)
        lines = [line for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("[futureeval-bot] complete model=" + bad, lines[0])
        self.assertIn("kind=prediction", lines[0])
        self.assertIn("elapsed_s=", lines[0])
        self.assertIn("finish_reason=length", lines[0])
        self.assertIn("error=EmptyLengthCompletionError", lines[0])

    def test_p6_complete_logs_one_line_per_completion_dry_run(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)
        openrouter = ad.OpenRouterAdapter(dry_run=True, free_only=True, gate=gate)
        question = fixture_questions_by_id()[47101]
        messages = mm.build_forecast_messages(
            question, research_brief="", p0=None, p0_reason="", as_of="2026-12-28"
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = mm._complete(
                openrouter,
                mm.DEFAULT_FORECASTER_MODELS[0],
                messages,
                gate=gate,
                kind="prediction",
                question=question,
                dry_llm=mm.DryRunLLM(),
            )
        self.assertIsNone(result["finish_reason"])
        lines = [line for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("complete model=" + mm.DEFAULT_FORECASTER_MODELS[0], lines[0])
        self.assertIn("kind=prediction", lines[0])
        self.assertIn("elapsed_s=", lines[0])
        self.assertIn("finish_reason=none", lines[0])
        self.assertIn("error=none", lines[0])

    def test_p6_complete_logs_live_finish_reason_and_error(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)
        openrouter = StubLiveOpenRouter(gate, finish_reason="stop")
        question = fixture_questions_by_id()[47101]
        messages = mm.build_forecast_messages(
            question, research_brief="", p0=None, p0_reason="", as_of="2026-12-28"
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = mm._complete(
                openrouter,
                mm.DEFAULT_FORECASTER_MODELS[0],
                messages,
                gate=gate,
                kind="prediction",
                question=question,
                dry_llm=mm.DryRunLLM(),
            )
        self.assertEqual(result["finish_reason"], "stop")
        lines = [line for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("finish_reason=stop", lines[0])
        self.assertIn("error=none", lines[0])

    def test_p6_report_appended_and_flushed_per_question(self):
        original = mm.process_question
        seen = []

        def spy(question, **kwargs):
            if os.path.exists(self.out):
                with open(self.out, "r", encoding="utf-8") as fh:
                    seen.append(sum(1 for line in fh if line.strip()))
            else:
                seen.append(-1)
            return original(question, **kwargs)

        mm.process_question = spy
        try:
            outcome = run_pipeline_for(["--dry-run", "--out", self.out], env={})
        finally:
            mm.process_question = original
        self.assertEqual(seen, [0, 1, 2, 3, 4, 5])
        self.assertEqual(len(read_jsonl(self.out)), 6)
        self.assertEqual(outcome["summary"]["validated_payloads"], 6)
        self.assertEqual(outcome["summary"]["run_budget_exhausted"], False)

    def test_p7_default_budget_is_25_minutes_and_zero_disables(self):
        self.assertEqual(mm.DEFAULT_RUN_BUDGET_SECONDS, 1500)
        args = mm.build_parser().parse_args([])
        self.assertEqual(args.run_budget_seconds, 1500)
        outcome = run_pipeline_for(
            ["--dry-run", "--out", self.out, "--run-budget-seconds", "0"], env={}
        )
        self.assertIsNone(outcome["summary"]["run_budget_seconds"])
        self.assertFalse(outcome["summary"]["run_budget_exhausted"])
        self.assertEqual(outcome["summary"]["run_budget_skipped_questions"], 0)
        self.assertEqual(outcome["summary"]["validated_payloads"], 6)

    def test_p7_negative_run_budget_is_rejected(self):
        for bad in ("-1", "abc"):
            with self.assertRaises(SystemExit):
                mm.build_parser().parse_args(["--run-budget-seconds", bad])

    def test_p7_run_budget_stops_starting_new_questions(self):
        original = mm.process_question
        clock = _FakeClock()

        def spy(question, **kwargs):
            record = original(question, **kwargs)
            clock.now += 1000.0
            return record

        args = mm.build_parser().parse_args(
            ["--dry-run", "--out", self.out, "--run-budget-seconds", "2500"]
        )
        mm.process_question = spy
        try:
            outcome = mm.run_pipeline(args, {}, clock=clock)
        finally:
            mm.process_question = original
        summary = outcome["summary"]
        self.assertTrue(summary["run_budget_exhausted"])
        self.assertEqual(summary["run_budget_skipped_questions"], 3)
        self.assertEqual(summary["validated_payloads"], 3)
        self.assertEqual(summary["questions_loaded"], 6)
        self.assertEqual(summary["questions_processed"], 6)
        self.assertEqual(summary["run_budget_seconds"], 2500.0)
        records = read_jsonl(self.out)
        self.assertEqual(len(records), 6)
        self.assertEqual([r["skip_reason"] for r in records[3:]], ["run_budget_exhausted"] * 3)
        for rec in records[3:]:
            self.assertTrue(rec["skipped"])
            self.assertFalse(rec["submitted"])
            self.assertEqual(rec["models"], [])
            self.assertIsNone(rec["base_rate"])
            self.assertIn("run wall-clock budget exceeded", rec["error"])

    def test_p7_budget_exhausted_cli_exits_zero_normally(self):
        original = mm.process_question
        original_monotonic = mm._monotonic
        clock = _FakeClock()

        def spy(question, **kwargs):
            record = original(question, **kwargs)
            clock.now += 10000.0
            return record

        mm.process_question = spy
        mm._monotonic = clock
        try:
            rc, out, err = run_cli(
                ["--dry-run", "--out", self.out, "--run-budget-seconds", "500"], env={}
            )
        finally:
            mm.process_question = original
            mm._monotonic = original_monotonic
        self.assertEqual(rc, 0, err)
        self.assertIn("run_budget_exhausted=True", out)
        self.assertIn("run_budget_skipped=5", out)
        self.assertIn("run wall-clock budget exhausted", out)
        records = read_jsonl(self.out)
        self.assertEqual(len(records), 6)
        self.assertEqual(summary_skip_count(records), 5)


class StopNullContentOpenRouter:
    """Live-shaped OpenRouter stub: selected models raise content-missing (finish_reason=stop)."""

    def __init__(self, gate, bad_models=(), finish_reason="stop"):
        self.gate = gate
        self.dry_run = False
        self.bad_models = set(bad_models)
        self.finish_reason = finish_reason
        self.calls = []

    def chat_completion(
        self,
        model,
        messages,
        *,
        temperature=0.3,
        max_tokens=None,
        extra_body=None,
        gate=None,
        kind="prediction",
        est_usd=0.0,
        **kwargs,
    ):
        self.calls.append({"model": model, "kind": kind, "extra_body": extra_body})
        (gate or self.gate).authorize(kind, model=model, est_usd=0.0)
        if model in self.bad_models:
            raise ad.AdapterResponseError(
                "POST https://openrouter.ai/api/v1/chat/completions: "
                "choices[0].message.content is missing or not a string "
                f"(finish_reason={self.finish_reason!r})",
                finish_reason=self.finish_reason,
            )
        if kind == "base_rate":
            content = json.dumps(
                {"reference_class": "ref", "p0_percent": 40, "reasoning": "x"}
            )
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


class TestP8ReasoningBudgetAndNullContent(_TempDirCase):
    """P-8 (2026-12-25): reasoning.max_tokens cap + content=null/length classification."""

    def _messages(self, qid=47101):
        question = fixture_questions_by_id()[qid]
        return question, mm.build_forecast_messages(
            question, research_brief="", p0=None, p0_reason="", as_of="2026-12-28"
        )

    def test_p8_constants_and_reasoning_cap_roster(self):
        self.assertEqual(mm.DEFAULT_REASONING_MAX_TOKENS, 1024)
        self.assertGreater(mm.DEFAULT_REASONING_MAX_TOKENS, 0)
        self.assertLess(mm.DEFAULT_REASONING_MAX_TOKENS, mm.DEFAULT_MAX_TOKENS)
        self.assertEqual(
            mm.REASONING_CAP_MODELS,
            set(mm.DEFAULT_FORECASTER_MODELS) | {"z-ai/glm-5.3:free"},
        )
        self.assertNotIn("google/gemma-4-31b-it:free", mm.REASONING_CAP_MODELS)
        self.assertTrue(all(m.endswith(":free") for m in mm.REASONING_CAP_MODELS))

    def test_p8_dry_run_requests_carry_reasoning_cap_only_for_reasoning_models(self):
        outcome = run_pipeline_for(
            ["--dry-run", "--out", self.out, "--max-questions", "2"], env={}
        )
        bodies = [req["json_body"] for req in outcome["requests"]["openrouter"]]
        self.assertTrue(bodies)
        capped = 0
        for body in bodies:
            self.assertEqual(body["max_tokens"], mm.DEFAULT_MAX_TOKENS)
            self.assertEqual(body["usage"], {"include": True})
            if body["model"] in mm.REASONING_CAP_MODELS:
                self.assertEqual(
                    body["reasoning"], {"max_tokens": mm.DEFAULT_REASONING_MAX_TOKENS}
                )
                capped += 1
            else:
                self.assertNotIn("reasoning", body)
        self.assertEqual(capped, len(bodies))  # dry-run fixture only calls the roster

    def test_p8_complete_reasoning_cap_model_gating_and_validation(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)
        openrouter = ad.OpenRouterAdapter(dry_run=True, free_only=True, gate=gate)
        question, messages = self._messages()
        primary = mm.DEFAULT_FORECASTER_MODELS[0]
        with contextlib.redirect_stdout(io.StringIO()):
            mm._complete(
                openrouter,
                primary,
                messages,
                gate=gate,
                kind="prediction",
                question=question,
                dry_llm=mm.DryRunLLM(),
            )
        body = openrouter.client.dry_run_log[-1].public_dict()["json_body"]
        self.assertEqual(body["reasoning"], {"max_tokens": mm.DEFAULT_REASONING_MAX_TOKENS})
        # gemma is reasoning-off by default -> the cap must not be sent
        with contextlib.redirect_stdout(io.StringIO()):
            mm._complete(
                openrouter,
                "google/gemma-4-31b-it:free",
                messages,
                gate=gate,
                kind="prediction",
                question=question,
                dry_llm=mm.DryRunLLM(),
            )
        body_gemma = openrouter.client.dry_run_log[-1].public_dict()["json_body"]
        self.assertNotIn("reasoning", body_gemma)
        # explicit None disables the cap
        with contextlib.redirect_stdout(io.StringIO()):
            mm._complete(
                openrouter,
                primary,
                messages,
                gate=gate,
                kind="prediction",
                question=question,
                dry_llm=mm.DryRunLLM(),
                reasoning_max_tokens=None,
            )
        body_off = openrouter.client.dry_run_log[-1].public_dict()["json_body"]
        self.assertNotIn("reasoning", body_off)
        # invalid values are rejected before any request leaves the process
        before = len(openrouter.client.dry_run_log)
        for bad in (0, -1, True, "1024", 1.5):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    mm._complete(
                        openrouter,
                        primary,
                        messages,
                        gate=gate,
                        kind="prediction",
                        question=question,
                        dry_llm=mm.DryRunLLM(),
                        reasoning_max_tokens=bad,
                    )
        self.assertEqual(len(openrouter.client.dry_run_log), before)

    def test_p8_null_content_length_from_real_adapter_is_empty_length_hard_failure(self):
        import test_adapters_and_cal as tac

        gate = bg.BudgetGate(limit_remaining_usd=None)
        bad = mm.DEFAULT_FORECASTER_MODELS[0]
        payload = {
            "id": "gen-p8",
            "model": bad,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": "hidden reasoning used the whole budget",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 300,
                "completion_tokens": 4096,
                "total_tokens": 4396,
                "cost": 0.0,
                "completion_tokens_details": {"reasoning_tokens": 4096},
            },
        }
        transport = tac.MockTransport([tac.json_response(payload)])
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test", client=tac.live_client(transport), dry_run=False, gate=gate
        )
        question, messages = self._messages()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(mm.EmptyLengthCompletionError) as ctx:
                mm._complete(
                    adapter,
                    bad,
                    messages,
                    gate=gate,
                    kind="prediction",
                    question=question,
                    dry_llm=mm.DryRunLLM(),
                )
        self.assertEqual(ctx.exception.finish_reason, "length")
        self.assertEqual(ctx.exception.model, bad)
        self.assertEqual(ctx.exception.max_tokens, mm.DEFAULT_MAX_TOKENS)
        lines = [line for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("finish_reason=length", lines[0])
        self.assertIn("error=EmptyLengthCompletionError", lines[0])
        cb = mm.ModelCircuitBreaker()
        self.assertTrue(cb.record_failure(bad, ctx.exception))
        self.assertEqual(cb.snapshot()[bad], "empty content (finish_reason=length)")
        body = transport.requests[0].json_body
        self.assertEqual(body["reasoning"], {"max_tokens": mm.DEFAULT_REASONING_MAX_TOKENS})
        self.assertEqual(body["max_tokens"], mm.DEFAULT_MAX_TOKENS)

    def test_p8_null_content_stop_error_records_finish_reason_without_opening_breaker(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)  # tier C: 1 forecaster
        bad = mm.DEFAULT_FORECASTER_MODELS[0]
        openrouter = StopNullContentOpenRouter(gate, bad_models={bad}, finish_reason="stop")
        breaker = mm.ModelCircuitBreaker()
        question = fixture_questions_by_id()[47101]
        record = mm.process_question(
            question,
            run_id="p8stop",
            dry_run=False,
            as_of="2026-12-28",
            research_hint="brief",
            gate=gate,
            metaculus=StubMetaculus(),
            openrouter=openrouter,
            asknews=ad.AskNewsAdapter(dry_run=True, gate=gate),
            dry_llm=mm.DryRunLLM(),
            breaker=breaker,
        )
        self.assertTrue(record["submitted"])
        attempt = record["base_rate"]["attempts"][0]
        self.assertEqual(attempt["model"], bad)
        self.assertEqual(attempt["finish_reason"], "stop")
        self.assertIn("content is missing", attempt["error"])
        self.assertTrue(record["base_rate"]["fallback_used"])
        # non-length null content stays a soft failure: breaker stays closed
        self.assertEqual(breaker.snapshot(), {})
        # every call carries the reasoning cap for the nemotron primary
        capped = [c for c in openrouter.calls if c["model"] in mm.REASONING_CAP_MODELS]
        self.assertTrue(capped)
        self.assertTrue(
            all(
                c["extra_body"] == {"reasoning": {"max_tokens": mm.DEFAULT_REASONING_MAX_TOKENS}}
                for c in capped
            )
        )


def summary_skip_count(records):
    return sum(1 for r in records if r.get("skip_reason") == "run_budget_exhausted")


class TestWorkflowYamlDraft(unittest.TestCase):
    """F1/F2/F4 workflow wiring validated with PyYAML safe_load when available."""

    def setUp(self):
        candidates = (
            os.path.join(_HERE, ".github", "workflows", "forecast_bot.yml"),
            os.path.join(_HERE, ".github", "workflows", "forecast_bot.yml.draft"),
        )
        self.workflow_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
        with open(self.workflow_path, "r", encoding="utf-8") as fh:
            self.text = fh.read()

    def _load(self):
        if _HAVE_YAML:
            return _yaml.safe_load(self.text)
        return None

    def _on_section(self, data):
        return data.get(True, data.get("on"))

    def test_workflow_yaml_parses_with_pyyaml_safe_load(self):
        data = self._load()
        if data is None:
            self.assertIn("jobs:", self.text)
            self.assertIn("forecast:", self.text)
            return
        self.assertIsInstance(data, dict)
        self.assertEqual(data["name"], "FutureEval forecast bot")
        jobs = data["jobs"]
        self.assertEqual(set(jobs.keys()), {"selftest", "forecast", "heartbeat"})
        self.assertEqual(jobs["forecast"]["needs"], "selftest")
        on_section = self._on_section(data)
        self.assertIn("workflow_dispatch", on_section)
        crons = [item["cron"] for item in on_section["schedule"]]
        self.assertEqual(crons, ["7,27,47 * * * *", "0 4 1 * *"])
        self.assertEqual(data["permissions"], {"contents": "read"})

    def test_f1_state_cache_restore_and_save_steps_wired(self):
        data = self._load()
        if data is None:
            self.assertIn("actions/cache/restore@v4", self.text)
            self.assertIn("actions/cache/save@v4", self.text)
            return
        steps = data["jobs"]["forecast"]["steps"]
        uses = [s.get("uses") for s in steps]
        self.assertIn("actions/cache/restore@v4", uses)
        self.assertIn("actions/cache/save@v4", uses)
        restore = next(s for s in steps if s.get("uses") == "actions/cache/restore@v4")
        save = next(s for s in steps if s.get("uses") == "actions/cache/save@v4")
        run_idx = next(
            i for i, s in enumerate(steps) if s.get("name") == "Run forecast bot (live pipeline)"
        )
        self.assertLess(uses.index("actions/cache/restore@v4"), run_idx)
        self.assertGreater(uses.index("actions/cache/save@v4"), run_idx)
        self.assertTrue(str(save.get("if", "")).startswith("always()"))
        self.assertIn("hashFiles", save.get("if", ""))
        for step in (restore, save):
            paths = step["with"]["path"]
            self.assertIn("logs/submission_state.json", paths)
            self.assertIn("logs/submission_state.json.bak", paths)
            self.assertIn("github.run_id", step["with"]["key"])
        self.assertEqual(restore["with"]["key"], save["with"]["key"])
        self.assertIn("submission-state-", restore["with"]["restore-keys"])
        self.assertIn("if: always()", self.text)
        self.assertIn("STALE", self.text.upper())

    def test_f1_f4_artifact_upload_includes_bak_and_corrupt(self):
        data = self._load()
        if data is None:
            self.assertIn("logs/submission_state.json.corrupt-*", self.text)
            return
        steps = data["jobs"]["forecast"]["steps"]
        upload = next(
            s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact")
        )
        self.assertEqual(upload.get("if"), "always()")
        paths = upload["with"]["path"]
        self.assertIn("logs/submission_state.json", paths)
        self.assertIn("logs/submission_state.json.bak", paths)
        self.assertIn("logs/submission_state.json.corrupt-*", paths)
        self.assertIn("logs/*.jsonl", paths)

    def test_f2_tournament_slug_and_call_cap_wired_into_live_run(self):
        data = self._load()
        if data is None:
            self.assertIn("--tournament", self.text)
            self.assertIn("vars.METACULUS_TOURNAMENT_SLUG", self.text)
            return
        steps = data["jobs"]["forecast"]["steps"]
        run_step = next(
            s for s in steps if s.get("name") == "Run forecast bot (live pipeline)"
        )
        env = run_step["env"]
        self.assertEqual(env["METACULUS_ALLOW_LIVE"], "1")
        self.assertIn("vars.METACULUS_TOURNAMENT_SLUG", env["METACULUS_TOURNAMENT_SLUG"])
        self.assertIn("--tournament", run_step["run"])
        self.assertIn("--daily-call-cap", run_step["run"])
        self.assertIn("--state-path logs/submission_state.json", run_step["run"])
        self.assertNotIn("# optional repository variable: METACULUS_TOURNAMENT_SLUG", self.text)

    def test_p6_p7_workflow_unbuffered_and_smoke_max_questions_input(self):
        data = self._load()
        if data is None:
            self.assertIn("PYTHONUNBUFFERED", self.text)
            self.assertIn("inputs.max_questions", self.text)
            self.assertIn("--max-questions", self.text)
            return
        on_section = self._on_section(data)
        self.assertIn("max_questions", on_section["workflow_dispatch"]["inputs"])
        self.assertEqual(on_section["workflow_dispatch"]["inputs"]["max_questions"]["required"], False)
        steps = data["jobs"]["forecast"]["steps"]
        run_step = next(
            s for s in steps if s.get("name") == "Run forecast bot (live pipeline)"
        )
        self.assertEqual(str(run_step["env"]["PYTHONUNBUFFERED"]), "1")
        self.assertIn("inputs.max_questions", run_step["env"]["MAX_QUESTIONS"])
        self.assertIn("--max-questions", run_step["run"])
        self.assertIn("${MAX_QUESTIONS:-}", run_step["run"])
        self.assertIn('"${extra_args[@]}"', run_step["run"])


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
    raise SystemExit(main())
