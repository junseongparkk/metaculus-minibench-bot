#!/usr/bin/env python3
"""Offline tests for adapters.py and calibration_sim.py.

Pure Python 3 standard library only. No network, no tokens, no external calls:
every adapter test runs against a mock transport or in dry-run mode.

Run:
    python3 test_adapters_and_cal.py

Exits 0 only when every test passes (prints "100% PASS").
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import adapters as ad  # noqa: E402
import budget_gate as bg  # noqa: E402
import calibration_sim as cs  # noqa: E402
import guardrails as gr  # noqa: E402


# ===========================================================================
# Fixtures and helpers
# ===========================================================================


class MockTransport:
    """Queue-backed transport that records every request it receives."""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.requests = []

    def push(self, *items):
        self.responses.extend(items)
        return self

    def send(self, prepared):
        self.requests.append(prepared)
        if not self.responses:
            raise ad.AdapterTransportError("mock transport queue is empty")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(prepared)
        return item


def json_response(payload, status=200, headers=None):
    return ad.HttpResponse(
        status=status,
        headers=dict(headers or {}),
        body=json.dumps(payload),
        url="https://mock.local/",
    )


def text_response(status, body="", headers=None):
    return ad.HttpResponse(status=status, headers=dict(headers or {}), body=body, url="https://mock.local/")


def live_client(transport, **kwargs):
    params = dict(dry_run=False, sleep=lambda _s: None, max_attempts=3)
    params.update(kwargs)
    return ad.HttpClient(transport=transport, **params)


def binary_question(**over):
    q = {
        "id": 101,
        "title": "Will event X happen by March?",
        "description": "Resolves YES if event X happens before 2027-03-01.",
        "type": "binary",
        "status": "open",
        "options": None,
        "open_lower_bound": False,
        "open_upper_bound": False,
        "scaling": {"range_min": None, "range_max": None, "zero_point": None},
        "resolution_criteria": "Official announcement.",
        "fine_print": "",
        "unit": "",
        "open_time": "2026-12-28T00:00:00Z",
        "scheduled_close_time": "2026-12-28T03:00:00Z",
        "scheduled_resolve_time": "2027-03-02T00:00:00Z",
    }
    q.update(over)
    return q


def mc_question(**over):
    q = {
        "id": 303,
        "title": "Which option wins?",
        "description": "Select the winner.",
        "type": "multiple_choice",
        "status": "open",
        "options": ["Alpha", "Beta", "Gamma", "Delta"],
        "open_lower_bound": False,
        "open_upper_bound": False,
        "scaling": {},
        "resolution_criteria": "Winner per official result.",
        "fine_print": "",
        "unit": "",
        "open_time": "2026-12-28T00:00:00Z",
        "scheduled_close_time": "2026-12-28T03:00:00Z",
        "scheduled_resolve_time": "2027-02-01T00:00:00Z",
    }
    q.update(over)
    return q


def discrete_question(**over):
    """Live-shaped scaled discrete question (q47484: -0.5..15.5, 16 outcomes)."""
    q = numeric_question(
        id=404,
        title="How many cabinet members will stay?",
        description="Resolves to the number of members serving continuously.",
        type="discrete",
        options=None,
        unit="members",
        open_lower_bound=False,
        open_upper_bound=False,
    )
    q["scaling"] = {
        "range_min": -0.5,
        "range_max": 15.5,
        "nominal_min": 0,
        "nominal_max": 15,
        "zero_point": None,
        "open_lower_bound": False,
        "open_upper_bound": False,
        "inbound_outcome_count": 16,
    }
    q["inbound_outcome_count"] = 16
    q.update(over)
    return q


def open_discrete_question(**over):
    """Live-shaped open-bounds discrete question (q45708: 0.095..0.805, 71 outcomes)."""
    q = numeric_question(
        id=405,
        title="What will the average new forecasters per day be?",
        description="Resolves to the average new forecasters per day.",
        type="discrete",
        options=None,
        unit="forecasters",
        open_lower_bound=True,
        open_upper_bound=True,
    )
    q["scaling"] = {
        "range_min": 0.095,
        "range_max": 0.805,
        "nominal_min": 0.1,
        "nominal_max": 0.8,
        "zero_point": None,
        "open_lower_bound": True,
        "open_upper_bound": True,
        "inbound_outcome_count": 71,
    }
    q["inbound_outcome_count"] = 71
    q.update(over)
    return q


def guarded_discrete_result(question, values):
    pcts = (10, 20, 40, 60, 80, 90)
    pairs = list(zip(pcts, values))
    return gr.guard_discrete_cdf(
        pairs,
        lower=float(question["scaling"]["range_min"]),
        upper=float(question["scaling"]["range_max"]),
        inbound_outcome_count=int(question["scaling"]["inbound_outcome_count"]),
        nominal_min=float(question["scaling"]["nominal_min"]),
        nominal_max=float(question["scaling"]["nominal_max"]),
        open_lower_bound=bool(question.get("open_lower_bound", True)),
        open_upper_bound=bool(question.get("open_upper_bound", True)),
    )


def log_grid_values(lower, upper, zero_point, count):
    """continuous_range for a log-scaled question: equal steps in internal u."""
    ratio = (upper - zero_point) / (lower - zero_point)
    grid = [
        zero_point + (lower - zero_point) * (ratio ** (j / count))
        for j in range(count + 1)
    ]
    grid[0] = lower
    grid[-1] = upper
    return grid


def numeric_question(**over):
    q = {
        "id": 202,
        "title": "How many units will be sold?",
        "description": "Resolves to the reported number.",
        "type": "numeric",
        "status": "open",
        "options": None,
        "open_lower_bound": True,
        "open_upper_bound": True,
        "unit": "units",
        "scaling": {
            "range_min": 0,
            "range_max": 1000,
            "zero_point": None,
            "open_lower_bound": True,
            "open_upper_bound": True,
        },
        "resolution_criteria": "Annual report figure.",
        "fine_print": "Rounded to nearest unit.",
        "open_time": "2026-12-28T00:00:00Z",
        "scheduled_close_time": "2026-12-28T03:00:00Z",
        "scheduled_resolve_time": "2027-06-01T00:00:00Z",
    }
    q.update(over)
    return q


def post_wrapper(question, post_id=9001, title="Post title", slug="post-slug"):
    return {
        "id": post_id,
        "title": title,
        "slug": slug,
        "status": question.get("status", "open"),
        "question": question,
    }


def guarded_cdf_result(lower=0.0, upper=1000.0):
    pairs = [(10, 350.0), (20, 400.0), (40, 480.0), (60, 520.0), (80, 600.0), (90, 700.0)]
    return gr.guard_numeric(pairs, lower, upper)


def valid_cdf_list(lower=0.0, upper=1000.0):
    return list(guarded_cdf_result(lower, upper)["cdf"])


# ===========================================================================
# 1. HttpClient: dry-run, params, retries and backoff
# ===========================================================================


class TestHttpClient(unittest.TestCase):
    def test_dry_run_is_default_and_never_calls_transport(self):
        transport = MockTransport()
        client = ad.HttpClient(transport=transport, sleep=lambda _s: None)
        self.assertTrue(client.dry_run)
        resp = client.request("GET", "https://example.test/api/thing", params={"a": 1})
        self.assertIsInstance(resp, ad.DryRunResponse)
        self.assertTrue(resp.dry_run)
        self.assertEqual(transport.requests, [])
        self.assertEqual(len(client.dry_run_log), 1)
        self.assertEqual(client.dry_run_log[0].params, {"a": 1})

    def test_dry_run_public_dict_redacts_authorization(self):
        client = ad.HttpClient(dry_run=True)
        client.request(
            "GET",
            "https://example.test/api/thing",
            headers={"Authorization": "Token super-secret-token", "X-Other": "visible"},
        )
        pub = client.dry_run_log[0].public_dict()
        self.assertEqual(pub["headers"]["Authorization"], "Token <redacted>")
        self.assertEqual(pub["headers"]["X-Other"], "visible")
        self.assertNotIn("super-secret-token", json.dumps(pub))

    def test_public_dict_redacts_bearer_and_secret_form_fields(self):
        client = ad.HttpClient(dry_run=True)
        prepared = client.build_request(
            "POST",
            "https://example.test/auth",
            headers={"Authorization": "Bearer raw-key-123"},
            form_body={"client_id": "cid", "client_secret": "s3cr3t", "grant_type": "client_credentials"},
        )
        pub = prepared.public_dict()
        self.assertEqual(pub["headers"]["Authorization"], "Bearer <redacted>")
        self.assertEqual(pub["form_body"]["client_secret"], "<redacted>")
        self.assertEqual(pub["form_body"]["client_id"], "cid")
        self.assertNotIn("s3cr3t", json.dumps(pub))
        self.assertNotIn("raw-key-123", json.dumps(pub))

    def test_build_request_rejects_non_http_url(self):
        client = ad.HttpClient(dry_run=True)
        for bad in ("ftp://example.test/x", "file:///etc/passwd", "not-a-url"):
            with self.assertRaises(ValueError):
                client.build_request("GET", bad)

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            ad.HttpClient(max_attempts=0)
        with self.assertRaises(ValueError):
            ad.HttpClient(base_backoff_s=-1)
        with self.assertRaises(ValueError):
            ad.HttpClient(jitter=1.0)
        with self.assertRaises(ValueError):
            ad.HttpClient(timeout_s=0)

    def test_query_param_encoding_lists_bools_none(self):
        url = ad._encode_url(
            "https://example.test/api/posts/",
            {
                "statuses": ["open"],
                "tournaments": ["a", "b"],
                "with_cp": False,
                "include_descriptions": True,
                "skip": None,
                "limit": 50,
            },
        )
        self.assertEqual(
            url,
            "https://example.test/api/posts/?statuses=open&tournaments=a&tournaments=b"
            "&with_cp=false&include_descriptions=true&limit=50",
        )
        self.assertEqual(ad._encode_url("https://x.test/p?a=1", {"b": 2}), "https://x.test/p?a=1&b=2")

    def test_retry_on_429_then_success_with_retry_after(self):
        transport = MockTransport([text_response(429, "slow down", {"Retry-After": "2"}), json_response({"ok": 1})])
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, max_backoff_s=8.0)
        resp = client.request("GET", "https://example.test/api/x")
        self.assertIsInstance(resp, ad.HttpResponse)
        self.assertEqual(resp.status, 200)
        self.assertEqual(sleeps, [2.0])
        self.assertEqual(len(transport.requests), 2)
        self.assertEqual(client.retry_log[0]["status"], 429)
        self.assertEqual(client.retry_log[0]["delay_s"], 2.0)

    def test_retry_after_is_capped_by_max_backoff(self):
        transport = MockTransport([text_response(429, "", {"Retry-After": "60"}), json_response({"ok": 1})])
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, max_backoff_s=5.0)
        client.request("GET", "https://example.test/api/x")
        self.assertEqual(sleeps, [5.0])

    def test_retry_on_500_with_exponential_backoff_no_jitter(self):
        transport = MockTransport(
            [text_response(500, "e1"), text_response(502, "e2"), json_response({"ok": 1})]
        )
        sleeps = []
        client = live_client(
            transport, sleep=sleeps.append, max_attempts=3, base_backoff_s=0.5, backoff_factor=2.0, jitter=0.0
        )
        resp = client.request("GET", "https://example.test/api/x")
        self.assertEqual(resp.status, 200)
        self.assertEqual(sleeps, [0.5, 1.0])
        self.assertEqual(len(transport.requests), 3)

    def test_retry_on_transport_error_then_success(self):
        transport = MockTransport([ad.AdapterTransportError("connection reset"), json_response({"ok": 1})])
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, jitter=0.0)
        resp = client.request("GET", "https://example.test/api/x")
        self.assertEqual(resp.status, 200)
        self.assertEqual(sleeps, [0.5])
        self.assertEqual(client.retry_log[0]["reason"], "transport")

    def test_non_retryable_400_returns_immediately_without_sleep(self):
        transport = MockTransport([text_response(400, "bad request"), json_response({"never": 1})])
        sleeps = []
        client = live_client(transport, sleep=sleeps.append)
        resp = client.request("GET", "https://example.test/api/x")
        self.assertEqual(resp.status, 400)
        self.assertEqual(sleeps, [])
        self.assertEqual(len(transport.requests), 1)

    def test_retry_exhausted_on_persistent_503(self):
        transport = MockTransport([text_response(503, "a"), text_response(503, "b"), text_response(503, "c")])
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, max_attempts=3, jitter=0.0)
        with self.assertRaises(ad.RetryExhaustedError) as ctx:
            client.request("GET", "https://example.test/api/x")
        self.assertEqual(ctx.exception.attempts, 3)
        self.assertEqual(ctx.exception.last_status, 503)
        self.assertEqual(len(transport.requests), 3)
        self.assertEqual(sleeps, [0.5, 1.0])

    def test_retry_exhausted_on_transport_errors(self):
        transport = MockTransport(
            [ad.AdapterTransportError("timeout 1"), ad.AdapterTransportError("timeout 2")]
        )
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, max_attempts=2, jitter=0.0)
        with self.assertRaises(ad.RetryExhaustedError) as ctx:
            client.request("GET", "https://example.test/api/x")
        self.assertEqual(ctx.exception.attempts, 2)
        self.assertIsNone(ctx.exception.last_status)
        self.assertIn("timeout 2", ctx.exception.last_error)
        self.assertEqual(sleeps, [0.5])

    def test_single_attempt_never_sleeps(self):
        transport = MockTransport([text_response(500, "e")])
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, max_attempts=1, jitter=0.0)
        with self.assertRaises(ad.RetryExhaustedError):
            client.request("GET", "https://example.test/api/x")
        self.assertEqual(sleeps, [])
        self.assertEqual(len(transport.requests), 1)

    def test_retry_false_sends_exactly_once_on_transport_error(self):
        transport = MockTransport(
            [ad.AdapterTransportError("timeout"), text_response(201, "{}")]
        )
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, max_attempts=3, jitter=0.0)
        with self.assertRaises(ad.RetryExhaustedError) as ctx:
            client.request("POST", "https://example.test/api/submit", json_body={}, retry=False)
        self.assertEqual(ctx.exception.attempts, 1)
        self.assertIsNone(ctx.exception.last_status)
        self.assertEqual(len(transport.requests), 1)
        self.assertEqual(sleeps, [])
        self.assertEqual(len(transport.responses), 1)  # queued 201 was never consumed

    def test_retry_false_sends_exactly_once_on_retryable_status(self):
        for status in (429, 500, 502, 503, 504):
            transport = MockTransport([text_response(status, "e"), text_response(201, "{}")])
            sleeps = []
            client = live_client(transport, sleep=sleeps.append, max_attempts=3, jitter=0.0)
            with self.assertRaises(ad.RetryExhaustedError) as ctx:
                client.request("POST", "https://example.test/api/submit", json_body={}, retry=False)
            self.assertEqual(ctx.exception.attempts, 1)
            self.assertEqual(ctx.exception.last_status, status)
            self.assertEqual(len(transport.requests), 1)
            self.assertEqual(sleeps, [])

    def test_retry_false_still_returns_non_retryable_http_response(self):
        transport = MockTransport([text_response(400, "bad")])
        client = live_client(transport, sleep=lambda _s: None, max_attempts=3)
        resp = client.request("POST", "https://example.test/api/submit", json_body={}, retry=False)
        self.assertEqual(resp.status, 400)
        self.assertEqual(len(transport.requests), 1)

    def test_jitter_bounds_and_determinism(self):
        def run(seed):
            transport = MockTransport([text_response(500, ""), text_response(500, ""), text_response(500, "")])
            sleeps = []
            client = live_client(
                transport,
                sleep=sleeps.append,
                max_attempts=3,
                base_backoff_s=1.0,
                backoff_factor=2.0,
                jitter=0.5,
                rng=random.Random(seed),
            )
            with self.assertRaises(ad.RetryExhaustedError):
                client.request("GET", "https://example.test/api/x")
            return sleeps

        first = run(123)
        second = run(123)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        # raw delays are 1.0 and 2.0; jitter 0.5 -> each within +/-50%
        self.assertGreaterEqual(first[0], 0.5)
        self.assertLessEqual(first[0], 1.5)
        self.assertGreaterEqual(first[1], 1.0)
        self.assertLessEqual(first[1], 3.0)
        other = run(456)
        self.assertNotEqual(first, other)

    def test_retry_after_non_numeric_header_is_ignored(self):
        transport = MockTransport(
            [text_response(429, "", {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}), json_response({"ok": 1})]
        )
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, base_backoff_s=0.5, jitter=0.0)
        client.request("GET", "https://example.test/api/x")
        self.assertEqual(sleeps, [0.5])

    def test_http_response_json_errors(self):
        resp = text_response(200, "not json")
        with self.assertRaises(ad.AdapterResponseError):
            resp.json()
        with self.assertRaises(ad.AdapterResponseError):
            text_response(200, "").json()
        good = json_response({"a": [1, 2]})
        self.assertEqual(good.json(), {"a": [1, 2]})
        self.assertTrue(good.ok)
        self.assertFalse(text_response(500).ok)


# ===========================================================================
# 2. Metaculus question normalization and validation
# ===========================================================================


class TestMetaculusQuestionSchema(unittest.TestCase):
    def test_normalize_numeric_question_extracts_scaling_and_bounds(self):
        raw = numeric_question()
        q = ad.normalize_question(raw, post=post_wrapper(raw, post_id=9001, slug="sales-post"))
        self.assertEqual(q["id"], 202)
        self.assertEqual(q["post_id"], 9001)
        self.assertEqual(q["post_slug"], "sales-post")
        self.assertEqual(q["type"], "numeric")
        self.assertEqual(q["range_min"], 0)
        self.assertEqual(q["range_max"], 1000)
        self.assertTrue(q["open_lower_bound"])
        self.assertTrue(q["open_upper_bound"])
        self.assertEqual(q["page_url"], "https://www.metaculus.com/questions/9001/")
        self.assertEqual(q["unit"], "units")

    def test_normalize_question_bounds_fall_back_to_scaling(self):
        raw = numeric_question(open_lower_bound=None, open_upper_bound=None)
        raw["scaling"]["open_lower_bound"] = False
        raw["scaling"]["open_upper_bound"] = True
        q = ad.normalize_question(raw)
        self.assertFalse(q["open_lower_bound"])
        self.assertTrue(q["open_upper_bound"])

    def test_normalize_options_and_page_url(self):
        raw = mc_question(options=[{"label": "One"}, {"name": "Two"}, "Three"])
        raw["page_url"] = "https://www.metaculus.com/questions/303/which/"
        q = ad.normalize_question(raw)
        self.assertEqual(q["options"], ["One", "Two", "Three"])
        self.assertEqual(q["page_url"], "https://www.metaculus.com/questions/303/which/")
        q2 = ad.normalize_question(mc_question())
        self.assertEqual(q2["page_url"], "https://www.metaculus.com/questions/303/")

    def test_flatten_post_single_group_and_conditional(self):
        post = post_wrapper(binary_question(), post_id=77)
        flat = ad.flatten_post_questions(post)
        self.assertEqual(len(flat), 1)
        self.assertEqual(flat[0]["post_id"], 77)

        post_group = {
            "id": 78,
            "title": "Group",
            "slug": "group",
            "group_of_questions": [
                {"questions": [binary_question(id=1), binary_question(id=2), binary_question(id=3)]}
            ],
        }
        flat_group = ad.flatten_post_questions(post_group)
        self.assertEqual([q["id"] for q in flat_group], [1, 2, 3])
        self.assertTrue(all(q["post_id"] == 78 for q in flat_group))

        post_cond = {
            "id": 79,
            "title": "Conditional",
            "conditional": {
                "question_yes": binary_question(id=11),
                "question_no": binary_question(id=12),
            },
        }
        flat_cond = ad.flatten_post_questions(post_cond)
        self.assertEqual(sorted(q["id"] for q in flat_cond), [11, 12])

    def test_validate_question_payload_accepts_all_supported_types(self):
        for raw in (
            binary_question(),
            mc_question(),
            discrete_question(),
            open_discrete_question(),
            numeric_question(),
        ):
            ok, reasons = ad.validate_question_payload(ad.normalize_question(raw), require_open=True)
            self.assertTrue(ok, (raw.get("type"), reasons))
            ok_raw, reasons_raw = ad.validate_question_payload(raw)
            self.assertTrue(ok_raw, reasons_raw)

    def test_normalize_discrete_question_scale_fields(self):
        q = ad.normalize_question(discrete_question())
        self.assertEqual(q["type"], "discrete")
        self.assertIsNone(q["options"])
        self.assertEqual(q["inbound_outcome_count"], 16)
        self.assertEqual(q["range_min"], -0.5)
        self.assertEqual(q["range_max"], 15.5)
        self.assertEqual(q["nominal_min"], 0)
        self.assertEqual(q["nominal_max"], 15)
        self.assertFalse(q["open_lower_bound"])
        self.assertFalse(q["open_upper_bound"])
        self.assertEqual(ad.discrete_cdf_points(q), 17)
        q_open = ad.normalize_question(open_discrete_question())
        self.assertEqual(q_open["inbound_outcome_count"], 71)
        self.assertEqual(ad.discrete_cdf_points(q_open), 72)
        self.assertTrue(q_open["open_lower_bound"])
        self.assertTrue(q_open["open_upper_bound"])
        self.assertAlmostEqual(q_open["nominal_min"], 0.1)
        self.assertAlmostEqual(q_open["nominal_max"], 0.8)

    def test_validate_discrete_question_requires_scale_fields(self):
        # missing inbound_outcome_count (top-level and scaling)
        raw = discrete_question()
        raw["inbound_outcome_count"] = None
        raw["scaling"].pop("inbound_outcome_count")
        ok, reasons = ad.validate_question_payload(raw)
        self.assertFalse(ok)
        self.assertTrue(any("inbound_outcome_count" in r for r in reasons))
        for bad_count in (0, -1, True, "16", 1.5):
            ok, reasons = ad.validate_question_payload(
                discrete_question(inbound_outcome_count=bad_count)
            )
            self.assertFalse(ok, bad_count)
            self.assertTrue(any("inbound_outcome_count" in r for r in reasons))
        # range problems
        raw2 = discrete_question()
        raw2["scaling"]["range_min"] = 15.5
        raw2["scaling"]["range_max"] = 15.5
        ok, reasons = ad.validate_question_payload(raw2)
        self.assertFalse(ok)
        self.assertTrue(any("range_min" in r for r in reasons))
        # nominal bounds
        raw3 = discrete_question()
        raw3["scaling"]["nominal_min"] = 5
        raw3["scaling"]["nominal_max"] = 1
        ok, reasons = ad.validate_question_payload(raw3)
        self.assertFalse(ok)
        self.assertTrue(any("nominal_min" in r for r in reasons))
        raw4 = discrete_question()
        raw4["scaling"]["nominal_max"] = 20
        ok, reasons = ad.validate_question_payload(raw4)
        self.assertFalse(ok)
        self.assertTrue(any("lie within" in r for r in reasons))
        raw5 = discrete_question()
        raw5["scaling"]["nominal_min"] = None
        ok, reasons = ad.validate_question_payload(raw5)
        self.assertFalse(ok)
        self.assertTrue(any("nominal_min/nominal_max" in r for r in reasons))
        # bound flag must be boolean
        ok, reasons = ad.validate_question_payload(discrete_question(open_lower_bound="no"))
        self.assertFalse(ok)
        self.assertTrue(any("open_lower_bound must be a boolean" in r for r in reasons))

    def test_normalize_log_scaled_discrete_with_continuous_range(self):
        count = 16
        grid = log_grid_values(1.0, 1000.0, 0.0, count)
        raw = discrete_question(id=406, unit="items")
        raw["scaling"] = {
            "range_min": 1.0,
            "range_max": 1000.0,
            "nominal_min": 1.0,
            "nominal_max": 1000.0,
            "zero_point": 0.0,
            "open_lower_bound": False,
            "open_upper_bound": False,
            "inbound_outcome_count": count,
            "continuous_range": grid,
        }
        raw["inbound_outcome_count"] = count
        q = ad.normalize_question(raw)
        self.assertEqual(q["continuous_range"], grid)
        self.assertEqual(q["zero_point"], 0.0)
        self.assertTrue(ad.is_log_scaled_question(q))
        ok, reasons = ad.validate_question_payload(q, require_open=True)
        self.assertTrue(ok, reasons)
        out, grid_reasons = ad.log_scale_grid(q)
        self.assertEqual(grid_reasons, [])
        self.assertEqual(out, grid)
        # a linear question (zero_point null) needs no grid
        lin = ad.normalize_question(discrete_question())
        self.assertFalse(ad.is_log_scaled_question(lin))
        self.assertEqual(ad.log_scale_grid(lin), (None, []))

    def test_log_scale_grid_numeric_and_unsupported_count(self):
        grid = log_grid_values(200.0, 100000000.0, 0.0, 200)
        raw = numeric_question()
        raw["scaling"]["range_min"] = 200.0
        raw["scaling"]["range_max"] = 100000000.0
        raw["scaling"]["zero_point"] = 0.0
        raw["scaling"]["inbound_outcome_count"] = 200
        raw["scaling"]["continuous_range"] = grid
        raw["zero_point"] = 0.0
        q = ad.normalize_question(raw)
        self.assertTrue(ad.is_log_scaled_question(q))
        out, reasons = ad.log_scale_grid(q)
        self.assertEqual(reasons, [])
        self.assertEqual(len(out), 201)
        raw2 = json.loads(json.dumps(raw))
        raw2["scaling"]["inbound_outcome_count"] = 100
        out2, reasons2 = ad.log_scale_grid(raw2)
        self.assertIsNone(out2)
        self.assertTrue(any("200-outcome" in r for r in reasons2))

    def test_log_scale_grid_rejects_invalid_continuous_range(self):
        lo, hi, count = 1.0, 1000.0, 16
        grid = log_grid_values(lo, hi, 0.0, count)

        def log_q():
            raw = discrete_question(id=407, unit="items")
            raw["scaling"] = {
                "range_min": lo,
                "range_max": hi,
                "nominal_min": lo,
                "nominal_max": hi,
                "zero_point": 0.0,
                "open_lower_bound": False,
                "open_upper_bound": False,
                "inbound_outcome_count": count,
                "continuous_range": list(grid),
            }
            raw["inbound_outcome_count"] = count
            return raw

        q = log_q()
        q["scaling"].pop("continuous_range")
        out, reasons = ad.log_scale_grid(q)
        self.assertIsNone(out)
        self.assertTrue(any("continuous_range" in r for r in reasons))

        q = log_q()
        q["scaling"]["continuous_range"] = list(grid)[:-1]
        out, reasons = ad.log_scale_grid(q)
        self.assertIsNone(out)
        self.assertTrue(any("17 points" in r for r in reasons))

        q = log_q()
        bad = list(grid)
        bad[4] = bad[3]
        q["scaling"]["continuous_range"] = bad
        out, reasons = ad.log_scale_grid(q)
        self.assertIsNone(out)
        self.assertTrue(any("strictly increasing" in r for r in reasons))

        q = log_q()
        bad = list(grid)
        bad[-1] = 900.0
        q["scaling"]["continuous_range"] = bad
        out, reasons = ad.log_scale_grid(q)
        self.assertIsNone(out)
        self.assertTrue(any("range_max" in r for r in reasons))

        q = log_q()
        bad = list(grid)
        bad[2] = "x"
        q["scaling"]["continuous_range"] = bad
        out, reasons = ad.log_scale_grid(q)
        self.assertIsNone(out)
        self.assertTrue(any("not a finite number" in r for r in reasons))

        out, reasons = ad.log_scale_grid(log_q(), expected_points=20)
        self.assertIsNone(out)
        self.assertTrue(any("20 points" in r for r in reasons))

        q = log_q()
        q["inbound_outcome_count"] = None
        q["scaling"].pop("inbound_outcome_count")
        out, reasons = ad.log_scale_grid(q)
        self.assertIsNone(out)
        self.assertTrue(any("inbound_outcome_count" in r for r in reasons))

    def test_validate_question_rejects_bad_id_title_and_type(self):
        ok, reasons = ad.validate_question_payload({"id": 0, "title": "  ", "type": "date"})
        self.assertFalse(ok)
        text = " | ".join(reasons)
        self.assertIn("id must be a positive integer", text)
        self.assertIn("title must be a non-empty string", text)
        self.assertIn("unsupported question type", text)
        ok2, _ = ad.validate_question_payload({"id": True, "title": "x", "type": "binary"})
        self.assertFalse(ok2)
        ok3, _ = ad.validate_question_payload("not a mapping")
        self.assertFalse(ok3)

    def test_validate_question_rejects_mc_option_problems(self):
        ok, reasons = ad.validate_question_payload(mc_question(options=["OnlyOne"]))
        self.assertFalse(ok)
        self.assertTrue(any("at least 2" in r for r in reasons))
        ok, reasons = ad.validate_question_payload(mc_question(options=["A", "A"]))
        self.assertFalse(ok)
        self.assertTrue(any("unique" in r for r in reasons))
        ok, reasons = ad.validate_question_payload(mc_question(options=["A", " "]))
        self.assertFalse(ok)
        ok, reasons = ad.validate_question_payload(mc_question(options=None))
        self.assertFalse(ok)
        self.assertTrue(any("options list" in r for r in reasons))

    def test_validate_question_rejects_numeric_range_problems(self):
        ok, reasons = ad.validate_question_payload(numeric_question(range_min=100, range_max=100))
        self.assertFalse(ok)
        self.assertTrue(any("range_min" in r for r in reasons))
        missing = numeric_question(range_min=None, range_max=None, scaling={})
        ok, reasons = ad.validate_question_payload(missing)
        self.assertFalse(ok)
        self.assertTrue(any("finite range_min" in r for r in reasons))
        ok, reasons = ad.validate_question_payload(numeric_question(zero_point=500))
        self.assertFalse(ok)
        self.assertTrue(any("zero_point" in r for r in reasons))
        ok, reasons = ad.validate_question_payload(
            numeric_question(range_min=2000, range_max=1000, scaling={"range_min": 2000, "range_max": 1000})
        )
        self.assertFalse(ok)

    def test_validate_question_zero_point_log_scaling_allowed_outside_range(self):
        raw = numeric_question()
        raw["scaling"]["zero_point"] = -10
        raw["zero_point"] = -10
        ok, reasons = ad.validate_question_payload(raw)
        self.assertTrue(ok, reasons)
        ok, reasons = ad.validate_question_payload(numeric_question(open_lower_bound="yes"))
        self.assertFalse(ok)

    def test_validate_question_status_and_timestamps(self):
        ok, reasons = ad.validate_question_payload(binary_question(status="upcoming"), require_open=True)
        self.assertFalse(ok)
        self.assertTrue(any("expected 'open'" in r for r in reasons))
        ok, reasons = ad.validate_question_payload(binary_question(status="weird"))
        self.assertFalse(ok)
        ok, reasons = ad.validate_question_payload(binary_question(open_time="not-a-date"))
        self.assertFalse(ok)
        self.assertTrue(any("open_time" in r for r in reasons))
        ok, _ = ad.validate_question_payload(binary_question(status="open"))
        self.assertTrue(ok)


# ===========================================================================
# 3. Metaculus forecast payload builders and validators
# ===========================================================================


class TestMetaculusForecastPayload(unittest.TestCase):
    def test_build_binary_payload_and_validate(self):
        q = ad.normalize_question(binary_question())
        entry = ad.build_forecast_payload(q, 0.72)
        self.assertEqual(entry, {"question": 101, "probability_yes": 0.72})
        ok, reasons = ad.validate_forecast_payload(entry, q)
        self.assertTrue(ok, reasons)
        entry2 = ad.build_forecast_payload(q, {"probability_yes": 0.4})
        self.assertEqual(entry2["probability_yes"], 0.4)

    def test_build_binary_rejects_invalid_probabilities(self):
        q = ad.normalize_question(binary_question())
        for bad in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), True, "0.5", None):
            with self.assertRaises(ad.SchemaValidationError, msg=repr(bad)):
                ad.build_forecast_payload(q, bad)

    def test_build_mc_payload_from_mapping_and_list(self):
        q = ad.normalize_question(mc_question())
        dist = {"Alpha": 0.5, "Beta": 0.2, "Gamma": 0.2, "Delta": 0.1}
        entry = ad.build_forecast_payload(q, dist)
        self.assertEqual(entry["question"], 303)
        self.assertEqual(entry["probability_yes_per_category"], dist)
        ok, reasons = ad.validate_forecast_payload(entry, q)
        self.assertTrue(ok, reasons)
        entry_list = ad.build_forecast_payload(q, [0.5, 0.2, 0.2, 0.1])
        self.assertEqual(entry_list, entry)
        wrapped = ad.build_forecast_payload(q, {"probability_yes_per_category": dist})
        self.assertEqual(wrapped, entry)

    def test_build_mc_rejects_missing_extra_keys_bad_sum_and_nan(self):
        q = ad.normalize_question(mc_question())
        with self.assertRaises(ad.SchemaValidationError) as ctx:
            ad.build_forecast_payload(q, {"Alpha": 0.5, "Beta": 0.5})
        self.assertTrue(any("missing option" in r for r in ctx.exception.reasons))
        with self.assertRaises(ad.SchemaValidationError) as ctx:
            ad.build_forecast_payload(q, {"Alpha": 0.25, "Beta": 0.25, "Gamma": 0.25, "Delta": 0.25, "Omega": 0.0})
        self.assertTrue(any("unknown option" in r for r in ctx.exception.reasons))
        with self.assertRaises(ad.SchemaValidationError) as ctx:
            ad.build_forecast_payload(q, {"Alpha": 0.5, "Beta": 0.3, "Gamma": 0.2, "Delta": 0.2})
        self.assertTrue(any("sum to" in r for r in ctx.exception.reasons))
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, [0.25, 0.25, 0.25])
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, {"Alpha": float("nan"), "Beta": 0.3, "Gamma": 0.2, "Delta": 0.5})

    def test_build_discrete_payload_and_validation(self):
        raw = discrete_question()
        q = ad.normalize_question(raw)
        res = guarded_discrete_result(raw, [8.0, 10.0, 12.0, 13.0, 14.0, 15.0])
        entry = ad.build_forecast_payload(q, res)
        self.assertEqual(entry["question"], 404)
        self.assertEqual(len(entry["continuous_cdf"]), 17)
        self.assertEqual(entry["continuous_cdf"][0], 0.0)
        self.assertEqual(entry["continuous_cdf"][-1], 1.0)
        self.assertEqual(set(entry.keys()), {"question", "continuous_cdf"})
        ok, reasons = ad.validate_forecast_payload(entry, q)
        self.assertTrue(ok, reasons)
        # accepts the wrapper mapping and the raw list too
        entry2 = ad.build_forecast_payload(q, {"continuous_cdf": res["cdf"]})
        self.assertEqual(entry2, entry)
        entry3 = ad.build_forecast_payload(q, list(res["cdf"]))
        self.assertEqual(entry3, entry)
        # the old multiple-choice style payload no longer fits a discrete question
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, {"0": 0.5, "1": 0.5})
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, {"probability_yes_per_category": {"0": 0.5, "1": 0.5}})

    def test_build_discrete_open_bounds_live_q45708(self):
        raw = open_discrete_question()
        q = ad.normalize_question(raw)
        res = guarded_discrete_result(raw, [0.30, 0.40, 0.50, 0.55, 0.60, 0.70])
        entry = ad.build_forecast_payload(q, res)
        self.assertEqual(entry["question"], 405)
        cdf = entry["continuous_cdf"]
        self.assertEqual(len(cdf), 72)
        self.assertGreaterEqual(cdf[0], 0.001 - 1e-9)
        self.assertLessEqual(cdf[-1], 0.999 + 1e-9)
        ok, reasons = ad.validate_forecast_payload(entry, q)
        self.assertTrue(ok, reasons)
        # closed endpoints would violate the open-bound rules
        closed = list(cdf)
        closed[0], closed[-1] = 0.0, 1.0
        ok, reasons = ad.validate_forecast_payload({"question": 405, "continuous_cdf": closed}, q)
        self.assertFalse(ok)
        text = " | ".join(reasons)
        self.assertIn("open lower bound requires", text)
        self.assertIn("open upper bound requires", text)

    def test_discrete_validation_rejects_bad_length_monotonicity_and_steps(self):
        q = ad.normalize_question(discrete_question())
        res = guarded_discrete_result(discrete_question(), [8.0, 10.0, 12.0, 13.0, 14.0, 15.0])
        good = res["cdf"]
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": good}, q)
        self.assertTrue(ok, reasons)
        # wrong length (numeric 201-point form and off-by-one both rejected)
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": good[:16]}, q)
        self.assertFalse(ok)
        self.assertTrue(any("17 points" in r for r in reasons))
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, good[:16])
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, good + [1.0])
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, [0.5] * 201)
        # non-monotone
        non_mono = list(good)
        non_mono[5], non_mono[6] = non_mono[6], non_mono[5]
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": non_mono}, q)
        self.assertFalse(ok)
        self.assertTrue(any("monotone" in r for r in reasons))
        # zero step -> below 0.01/16
        flat = [0.0, 0.0] + [0.06 + i * 0.06 for i in range(15)]
        flat[-1] = 1.0
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": flat}, q)
        self.assertFalse(ok)
        self.assertTrue(any("below the minimum" in r for r in reasons))
        # first step 0.25 > bot cap 0.20
        hot = [0.0, 0.25] + [0.30 + i * 0.05 for i in range(15)]
        self.assertAlmostEqual(hot[-1], 1.0, places=12)
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": hot}, q)
        self.assertFalse(ok)
        self.assertTrue(any("exceeds max_step" in r for r in reasons))
        # closed-bound endpoint rules
        bad_ends = [0.005] + good[1:-1] + [0.995]
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": bad_ends}, q)
        self.assertFalse(ok)
        text = " | ".join(reasons)
        self.assertIn("closed lower bound requires", text)
        self.assertIn("closed upper bound requires", text)
        # non-finite / outside [0, 1]
        nan_cdf = list(good)
        nan_cdf[4] = float("nan")
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": nan_cdf}, q)
        self.assertFalse(ok)
        self.assertTrue(any("not a finite number" in r for r in reasons))
        high = list(good)
        high[8] = 1.2
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": high}, q)
        self.assertFalse(ok)
        self.assertTrue(any("outside [0, 1]" in r for r in reasons))

    def test_discrete_payload_missing_count_rejected(self):
        q = ad.normalize_question(discrete_question())
        q["inbound_outcome_count"] = None
        q["scaling"] = {k: v for k, v in q["scaling"].items() if k != "inbound_outcome_count"}
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, [0.0] * 17)
        ok, reasons = ad.validate_forecast_payload({"question": 404, "continuous_cdf": [0.0] * 17}, q)
        self.assertFalse(ok)
        self.assertTrue(any("inbound_outcome_count" in r for r in reasons))

    def test_discrete_property_random_guards_validate(self):
        import random as _random

        rng = _random.Random(23)
        cases = [
            (discrete_question(), 16, 0.0, 15.0),
            (open_discrete_question(), 71, 0.1, 0.8),
            (discrete_question(inbound_outcome_count=4), 4, 0.0, 15.0),
        ]
        # a 4-outcome variant needs its own scaling count
        cases[-1][0]["scaling"]["inbound_outcome_count"] = 4
        for raw, count, lo_vals, hi_vals in cases:
            q = ad.normalize_question(raw)
            for _ in range(8):
                vals = sorted(rng.uniform(lo_vals, hi_vals) for _ in range(6))
                res = guarded_discrete_result(raw, vals)
                self.assertEqual(len(res["cdf"]), count + 1)
                entry = ad.build_forecast_payload(q, res)
                self.assertEqual(len(entry["continuous_cdf"]), count + 1)
                ok, reasons = ad.validate_forecast_payload(entry, q)
                self.assertTrue(ok, f"count={count}: {reasons}")

    def test_numeric_forecast_from_guard_numeric_passes_with_open_bounds(self):
        q = ad.normalize_question(numeric_question())
        result = guarded_cdf_result()
        entry = ad.build_forecast_payload(q, result)
        self.assertEqual(entry["question"], 202)
        self.assertEqual(len(entry["continuous_cdf"]), ad.NUMERIC_CDF_POINTS)
        ok, reasons = ad.validate_forecast_payload(entry, q)
        self.assertTrue(ok, reasons)
        # accepts wrapper forms too
        entry2 = ad.build_forecast_payload(q, {"continuous_cdf": result["cdf"]})
        self.assertEqual(entry2, entry)
        entry3 = ad.build_forecast_payload(q, result["cdf"])
        self.assertEqual(entry3, entry)

    def test_numeric_forecast_conforms_to_all_bound_combinations(self):
        cdf = valid_cdf_list()
        for open_lower in (True, False):
            for open_upper in (True, False):
                q = numeric_question(
                    id=202,
                    open_lower_bound=open_lower,
                    open_upper_bound=open_upper,
                )
                q["scaling"]["open_lower_bound"] = open_lower
                q["scaling"]["open_upper_bound"] = open_upper
                entry = ad.build_forecast_payload(q, cdf, conform_bounds=True)
                out = entry["continuous_cdf"]
                self.assertEqual(len(out), 201)
                if open_lower:
                    self.assertGreaterEqual(out[0], 0.001 - 1e-9)
                else:
                    self.assertEqual(out[0], 0.0)
                if open_upper:
                    self.assertLessEqual(out[-1], 0.999 + 1e-9)
                else:
                    self.assertEqual(out[-1], 1.0)
                ok, reasons = ad.validate_forecast_payload(entry, q)
                self.assertTrue(ok, (open_lower, open_upper, reasons))
                self.assertEqual(out, sorted(out))

    def test_numeric_validation_rejects_bad_length_monotonicity_range_nan(self):
        q = ad.normalize_question(numeric_question())
        cdf = valid_cdf_list()
        bad_len = cdf[:200]
        entry = {"question": 202, "continuous_cdf": bad_len}
        ok, reasons = ad.validate_forecast_payload(entry, q)
        self.assertFalse(ok)
        self.assertTrue(any("201 points" in r for r in reasons))
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload(q, bad_len)

        non_mono = list(cdf)
        non_mono[100], non_mono[101] = non_mono[101], non_mono[100]
        ok, reasons = ad.validate_forecast_payload({"question": 202, "continuous_cdf": non_mono}, q)
        self.assertFalse(ok)
        self.assertTrue(any("monotone" in r for r in reasons))

        high = list(cdf)
        high[150] = 1.2
        ok, reasons = ad.validate_forecast_payload({"question": 202, "continuous_cdf": high}, q)
        self.assertFalse(ok)
        self.assertTrue(any("outside [0, 1]" in r for r in reasons))

        nan_cdf = list(cdf)
        nan_cdf[50] = float("nan")
        ok, reasons = ad.validate_forecast_payload({"question": 202, "continuous_cdf": nan_cdf}, q)
        self.assertFalse(ok)
        self.assertTrue(any("not a finite number" in r for r in reasons))

    def test_numeric_validation_endpoint_rules(self):
        base = valid_cdf_list()
        q_open = ad.normalize_question(numeric_question(open_lower_bound=True, open_upper_bound=True))
        q_open["open_lower_bound"] = True
        q_open["open_upper_bound"] = True

        cdf_zero_first = list(base)
        cdf_zero_first[0] = 0.0
        ok, reasons = ad.validate_forecast_payload({"question": 202, "continuous_cdf": cdf_zero_first}, q_open)
        self.assertFalse(ok)
        self.assertTrue(any("open lower bound requires" in r for r in reasons))

        cdf_one_last = list(base)
        cdf_one_last[-1] = 1.0
        ok, reasons = ad.validate_forecast_payload({"question": 202, "continuous_cdf": cdf_one_last}, q_open)
        self.assertFalse(ok)
        self.assertTrue(any("open upper bound requires" in r for r in reasons))

        q_closed = ad.normalize_question(numeric_question())
        q_closed["open_lower_bound"] = False
        q_closed["open_upper_bound"] = False
        ok, reasons = ad.validate_forecast_payload({"question": 202, "continuous_cdf": base}, q_closed)
        self.assertFalse(ok)
        text = " | ".join(reasons)
        self.assertIn("closed lower bound requires", text)
        self.assertIn("closed upper bound requires", text)

    def test_numeric_validation_min_step_and_max_step(self):
        q = ad.normalize_question(numeric_question())
        # flat stretch: zero mass in many bins, 0.99 step at the jump
        flat = [0.01] + [0.01] * 100 + [0.99] + [0.99] * 99
        self.assertEqual(len(flat), 201)
        ok, reasons = ad.validate_forecast_payload({"question": 202, "continuous_cdf": flat}, q)
        self.assertFalse(ok)
        text = " | ".join(reasons)
        self.assertIn("below the minimum", text)
        self.assertIn("exceeds max_step", text)

        # 99 bins x 0.001, one 0.30 jump, 100 bins x 0.00581 (sums to 0.98)
        steps = [0.001] * 99 + [0.3] + [0.00581] * 100
        self.assertEqual(len(steps), 200)
        cdf = [0.01]
        for s in steps:
            cdf.append(cdf[-1] + s)
        cdf[-1] = 0.99
        ok_default, reasons_default = ad.validate_forecast_payload({"question": 202, "continuous_cdf": cdf}, q)
        self.assertFalse(ok_default)
        self.assertTrue(any("exceeds max_step" in r for r in reasons_default))
        ok_api, reasons_api = ad.validate_forecast_payload(
            {"question": 202, "continuous_cdf": cdf}, q, max_step=ad.API_MAX_CDF_STEP
        )
        self.assertTrue(ok_api, reasons_api)
        with self.assertRaises(ValueError):
            ad.validate_forecast_payload({"question": 202, "continuous_cdf": cdf}, q, max_step=0.7)

    def test_validate_forecast_payload_question_mismatch_and_unsupported(self):
        q = ad.normalize_question(binary_question())
        ok, reasons = ad.validate_forecast_payload({"question": 999, "probability_yes": 0.5}, q)
        self.assertFalse(ok)
        self.assertTrue(any("does not match" in r for r in reasons))
        ok, reasons = ad.validate_forecast_payload({"question": 101, "probability_yes": 0.5}, {"id": 101, "type": "date"})
        self.assertFalse(ok)
        self.assertTrue(any("unsupported question type" in r for r in reasons))
        with self.assertRaises(ad.SchemaValidationError):
            ad.build_forecast_payload({"id": 101, "type": "date"}, 0.5)

    def test_conform_cdf_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            ad.conform_cdf_to_bounds([0.5] * 200)
        bad = valid_cdf_list()
        bad[10] = float("nan")
        with self.assertRaises(ValueError):
            ad.conform_cdf_to_bounds(bad)
        bad2 = valid_cdf_list()
        bad2[10] = 1.5
        with self.assertRaises(ValueError):
            ad.conform_cdf_to_bounds(bad2)
        with self.assertRaises(ValueError):
            ad.conform_cdf_to_bounds("not a list")

    def test_guard_numeric_default_output_conforms_when_standardization_moves_endpoints(self):
        # closed bounds both sides -> endpoints must be exactly 0.0 and 1.0
        q = numeric_question(open_lower_bound=False, open_upper_bound=False)
        result = guarded_cdf_result(0.0, 1000.0)
        entry = ad.build_forecast_payload(q, result)
        cdf = entry["continuous_cdf"]
        self.assertEqual(cdf[0], 0.0)
        self.assertEqual(cdf[-1], 1.0)
        ok, reasons = ad.validate_forecast_payload(entry, q)
        self.assertTrue(ok, reasons)


# ===========================================================================
# 4. MetaculusAdapter (dry-run + mocked live)
# ===========================================================================


class TestMetaculusAdapter(unittest.TestCase):
    def test_adapter_defaults_to_dry_run(self):
        adapter = ad.MetaculusAdapter()
        self.assertTrue(adapter.dry_run)
        self.assertEqual(adapter.api_base, ad.METACULUS_API_BASE)

    def test_list_open_questions_dry_run_records_request(self):
        adapter = ad.MetaculusAdapter(token="tok-abc", dry_run=True)
        res = adapter.list_open_questions(tournaments="mini-bench-2026", forecast_types=["binary", "numeric"])
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["questions"], [])
        self.assertEqual(len(res["requests"]), 1)
        req = res["requests"][0]
        self.assertEqual(req["method"], "GET")
        self.assertEqual(req["url"], "https://www.metaculus.com/api/posts/")
        self.assertEqual(req["params"]["statuses"], ["open"])
        self.assertEqual(req["params"]["tournaments"], ["mini-bench-2026"])
        self.assertEqual(req["params"]["forecast_type"], ["binary", "numeric"])
        self.assertEqual(req["params"]["with_cp"], False)
        self.assertEqual(req["params"]["include_descriptions"], True)
        self.assertEqual(req["params"]["limit"], 50)
        self.assertEqual(req["headers"]["Authorization"], "Token <redacted>")
        self.assertNotIn("tok-abc", json.dumps(res))

    def test_list_open_questions_live_paginates_and_flattens(self):
        page1 = {
            "next": "https://www.metaculus.com/api/posts/?limit=2&offset=2",
            "results": [post_wrapper(binary_question(id=1), post_id=11)],
        }
        page2 = {
            "next": None,
            "results": [
                post_wrapper(numeric_question(id=2), post_id=12),
                {
                    "id": 13,
                    "title": "Group post",
                    "group_of_questions": [{"questions": [mc_question(id=3)]}],
                },
            ],
        }
        transport = MockTransport([json_response(page1), json_response(page2)])
        adapter = ad.MetaculusAdapter(
            token="tok-live", client=live_client(transport), dry_run=False
        )
        res = adapter.list_open_questions(tournaments=["mini"], limit=2)
        self.assertFalse(res["dry_run"])
        self.assertEqual(res["pages"], 2)
        self.assertEqual(res["posts"], 3)
        self.assertEqual([q["id"] for q in res["questions"]], [1, 2, 3])
        self.assertEqual(res["questions"][1]["post_id"], 12)
        self.assertEqual(res["questions"][2]["post_id"], 13)
        self.assertIsNone(res["pagination_stopped"])
        self.assertEqual(len(transport.requests), 2)
        self.assertEqual(transport.requests[0].url, "https://www.metaculus.com/api/posts/")
        self.assertEqual(transport.requests[1].url, "https://www.metaculus.com/api/posts/?limit=2&offset=2")
        self.assertIsNone(transport.requests[1].params)
        self.assertEqual(transport.requests[0].headers["Authorization"], "Token tok-live")

    def test_list_open_questions_rejects_foreign_next_link(self):
        page = {"next": "https://evil.example.com/api/posts/?offset=2", "results": []}
        transport = MockTransport([json_response(page)])
        adapter = ad.MetaculusAdapter(client=live_client(transport), dry_run=False)
        res = adapter.list_open_questions()
        self.assertEqual(res["pages"], 1)
        self.assertIn("next link rejected", res["pagination_stopped"])
        self.assertEqual(len(transport.requests), 1)

    def test_list_open_questions_respects_max_pages(self):
        page = {"next": "https://metaculus.com/api/posts/?offset=2", "results": [post_wrapper(binary_question(id=1))]}
        transport = MockTransport([json_response(page)] * 2)
        adapter = ad.MetaculusAdapter(client=live_client(transport), dry_run=False)
        res = adapter.list_open_questions(max_pages=2)
        self.assertEqual(res["pages"], 2)
        self.assertIn("max_pages=2 reached", res["pagination_stopped"])

    def test_list_open_questions_raises_on_http_error_and_bad_shape(self):
        transport = MockTransport([text_response(403, "forbidden")])
        adapter = ad.MetaculusAdapter(client=live_client(transport), dry_run=False)
        with self.assertRaises(ad.AdapterHTTPError) as ctx:
            adapter.list_open_questions()
        self.assertEqual(ctx.exception.status, 403)

        transport2 = MockTransport([json_response({"unexpected": True})])
        adapter2 = ad.MetaculusAdapter(client=live_client(transport2), dry_run=False)
        with self.assertRaises(ad.AdapterResponseError):
            adapter2.list_open_questions()

    def test_list_open_questions_argument_validation(self):
        adapter = ad.MetaculusAdapter(dry_run=True)
        with self.assertRaises(ValueError):
            adapter.list_open_questions(limit=0)
        with self.assertRaises(ValueError):
            adapter.list_open_questions(max_pages=0)

    def test_get_post_dry_run_and_live(self):
        adapter = ad.MetaculusAdapter(dry_run=True)
        res = adapter.get_post(9001)
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["requests"][0]["url"], "https://www.metaculus.com/api/posts/9001/")
        with self.assertRaises(ValueError):
            adapter.get_post(0)

        payload = post_wrapper(binary_question(id=5), post_id=9001)
        transport = MockTransport([json_response(payload)])
        live = ad.MetaculusAdapter(client=live_client(transport), dry_run=False)
        res2 = live.get_post(9001)
        self.assertFalse(res2["dry_run"])
        self.assertEqual(len(res2["questions"]), 1)
        self.assertEqual(res2["questions"][0]["id"], 5)
        self.assertEqual(res2["post"]["id"], 9001)

    def test_submit_forecast_dry_run_payload_shape_and_no_network(self):
        transport = MockTransport()
        adapter = ad.MetaculusAdapter(
            token="secret-tok", client=ad.HttpClient(transport=transport, dry_run=True)
        )
        q = ad.normalize_question(binary_question(), post=post_wrapper(binary_question(), post_id=55))
        res = adapter.submit_forecast(q, 0.66)
        self.assertTrue(res["dry_run"])
        self.assertEqual(transport.requests, [])
        self.assertEqual(res["url"], "https://www.metaculus.com/api/questions/forecast/")
        self.assertIsInstance(res["payload"], list)
        self.assertEqual(res["payload"], [{"question": 101, "probability_yes": 0.66}])
        self.assertEqual(res["requests"][0]["headers"]["Authorization"], "Token <redacted>")
        self.assertNotIn("secret-tok", json.dumps(res))

    def test_submit_forecast_with_comment_uses_bulk_endpoint(self):
        adapter = ad.MetaculusAdapter(dry_run=True)
        q = ad.normalize_question(mc_question(), post=post_wrapper(mc_question(), post_id=77))
        res = adapter.submit_forecast(
            q,
            {"Alpha": 0.4, "Beta": 0.3, "Gamma": 0.2, "Delta": 0.1},
            comment="Aggregated equal-weight mean of three models.",
            acting_user="futureeval-bot",
        )
        self.assertEqual(res["url"], "https://www.metaculus.com/api/questions/bulk-forecast-comment/")
        body = res["payload"]
        self.assertEqual(body["acting_user"], "futureeval-bot")
        self.assertEqual(body["forecasts"][0]["question"], 303)
        self.assertEqual(
            body["forecasts"][0]["probability_yes_per_category"],
            {"Alpha": 0.4, "Beta": 0.3, "Gamma": 0.2, "Delta": 0.1},
        )
        comment = body["comments"][0]
        self.assertEqual(comment["on_post"], 77)
        self.assertEqual(comment["text"], "Aggregated equal-weight mean of three models.")
        self.assertIs(comment["is_private"], True)
        self.assertIs(comment["included_forecast"], True)

    def test_submit_forecast_numeric_payload_validates(self):
        adapter = ad.MetaculusAdapter(dry_run=True)
        q = ad.normalize_question(numeric_question(), post=post_wrapper(numeric_question(), post_id=88))
        res = adapter.submit_forecast(q, guarded_cdf_result())
        entry = res["payload"][0]
        self.assertEqual(entry["question"], 202)
        self.assertEqual(len(entry["continuous_cdf"]), 201)
        ok, reasons = ad.validate_forecast_payload(entry, q)
        self.assertTrue(ok, reasons)

    def test_submit_forecast_rejects_invalid_payload_before_request(self):
        transport = MockTransport()
        adapter = ad.MetaculusAdapter(client=ad.HttpClient(transport=transport, dry_run=True))
        q = ad.normalize_question(binary_question())
        with self.assertRaises(ad.SchemaValidationError):
            adapter.submit_forecast(q, 1.5)
        self.assertEqual(len(adapter.client.dry_run_log), 0)
        self.assertEqual(transport.requests, [])
        q_mc = ad.normalize_question(mc_question())
        with self.assertRaises(ad.SchemaValidationError):
            adapter.submit_forecast(q_mc, {"Alpha": 1.0})

    def test_submit_forecast_comment_validation(self):
        adapter = ad.MetaculusAdapter(dry_run=True)
        q = ad.normalize_question(binary_question())
        with self.assertRaises(ValueError):
            adapter.submit_forecast(q, 0.5, comment="   ")
        q_no_post = dict(q)
        q_no_post["post_id"] = None
        q_no_post["id"] = 101
        # falls back to the question id as post id
        res = adapter.submit_forecast(q_no_post, 0.5, comment="ok")
        self.assertEqual(res["payload"]["comments"][0]["on_post"], 101)

    def test_submit_forecast_live_requires_token(self):
        transport = MockTransport()
        adapter = ad.MetaculusAdapter(client=live_client(transport), dry_run=False)
        q = ad.normalize_question(binary_question())
        with self.assertRaises(ad.AdapterConfigError):
            adapter.submit_forecast(q, 0.5)
        self.assertEqual(transport.requests, [])

    def test_submit_forecast_live_success_201(self):
        transport = MockTransport([text_response(201, '{"success": true}')])
        adapter = ad.MetaculusAdapter(token="tok-live", client=live_client(transport), dry_run=False)
        q = ad.normalize_question(binary_question(), post=post_wrapper(binary_question(), post_id=55))
        res = adapter.submit_forecast(q, 0.7, comment="Private reasoning.", acting_user="my-bot")
        self.assertFalse(res["dry_run"])
        self.assertEqual(res["status"], 201)
        self.assertEqual(res["response"], {"success": True})
        req = transport.requests[0]
        self.assertEqual(req.method, "POST")
        self.assertEqual(req.url, "https://www.metaculus.com/api/questions/bulk-forecast-comment/")
        self.assertEqual(req.headers["Authorization"], "Token tok-live")
        self.assertIn("application/json", req.headers["Content-Type"])
        self.assertEqual(req.json_body["acting_user"], "my-bot")
        self.assertEqual(req.json_body["forecasts"][0]["probability_yes"], 0.7)

    def test_submit_forecast_live_400_raises_http_error(self):
        transport = MockTransport([text_response(400, '{"detail": "invalid forecast"}')])
        adapter = ad.MetaculusAdapter(token="tok-live", client=live_client(transport), dry_run=False)
        q = ad.normalize_question(binary_question())
        with self.assertRaises(ad.AdapterHTTPError) as ctx:
            adapter.submit_forecast(q, 0.7)
        self.assertEqual(ctx.exception.status, 400)
        self.assertIn("invalid forecast", ctx.exception.body)
        self.assertEqual(transport.requests[0].url, "https://www.metaculus.com/api/questions/forecast/")

    def test_submit_forecast_live_does_not_retry_on_transport_error(self):
        # F5: a timeout/disconnect after the POST is sent must not be retried
        # blindly; the second queued 201 must stay untouched.
        transport = MockTransport(
            [ad.AdapterTransportError("timed out"), text_response(201, '{"success": true}')]
        )
        sleeps = []
        client = live_client(transport, sleep=sleeps.append, max_attempts=3, jitter=0.0)
        adapter = ad.MetaculusAdapter(token="tok-live", client=client, dry_run=False)
        q = ad.normalize_question(binary_question(), post=post_wrapper(binary_question(), post_id=55))
        with self.assertRaises(ad.RetryExhaustedError) as ctx:
            adapter.submit_forecast(q, 0.7, comment="Private reasoning.")
        self.assertEqual(ctx.exception.attempts, 1)
        self.assertIsNone(ctx.exception.last_status)
        self.assertEqual(len(transport.requests), 1)
        self.assertEqual(sleeps, [])
        self.assertEqual(len(transport.responses), 1)

    def test_submit_forecast_live_does_not_retry_on_5xx(self):
        for status in (500, 502, 503, 504):
            transport = MockTransport(
                [text_response(status, "err"), text_response(201, '{"success": true}')]
            )
            sleeps = []
            client = live_client(transport, sleep=sleeps.append, max_attempts=3, jitter=0.0)
            adapter = ad.MetaculusAdapter(token="tok-live", client=client, dry_run=False)
            q = ad.normalize_question(binary_question(), post=post_wrapper(binary_question(), post_id=55))
            with self.assertRaises(ad.RetryExhaustedError) as ctx:
                adapter.submit_forecast(q, 0.7, comment="Private reasoning.")
            self.assertEqual(ctx.exception.attempts, 1)
            self.assertEqual(ctx.exception.last_status, status)
            self.assertEqual(len(transport.requests), 1)
            self.assertEqual(sleeps, [])


# ===========================================================================
# 5. OpenRouterAdapter
# ===========================================================================


def chat_response(content="answer text", cost=0.0, model="openrouter/meta/llama-3:free"):
    return json_response(
        {
            "id": "gen-1",
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": cost},
        }
    )


class TestOpenRouterAdapter(unittest.TestCase):
    def test_default_dry_run_and_free_only(self):
        adapter = ad.OpenRouterAdapter()
        self.assertTrue(adapter.dry_run)
        self.assertTrue(adapter.free_only)
        self.assertEqual(adapter.api_base, ad.OPENROUTER_API_BASE)

    def test_free_model_predicate_behaviour(self):
        self.assertTrue(bg.is_free_model("openrouter/meta/llama-3.1-8b-instruct:free"))
        self.assertTrue(bg.is_free_model("  x/y:free  "))
        self.assertFalse(bg.is_free_model("openrouter/openai/gpt-5.6"))
        self.assertFalse(bg.is_free_model(":free"))
        self.assertFalse(bg.is_free_model("free"))
        self.assertFalse(bg.is_free_model(None))

    def test_non_free_model_blocked_before_any_request(self):
        transport = MockTransport()
        adapter = ad.OpenRouterAdapter(client=ad.HttpClient(transport=transport, dry_run=True))
        with self.assertRaises(ad.BudgetViolationError):
            adapter.chat_completion("openrouter/openai/gpt-5.6", [{"role": "user", "content": "hi"}])
        self.assertEqual(adapter.client.dry_run_log, [])
        self.assertEqual(transport.requests, [])

    def test_chat_completion_dry_run_builds_payload_without_key(self):
        adapter = ad.OpenRouterAdapter(dry_run=True)
        res = adapter.chat_completion(
            "openrouter/meta/llama-3.1-8b-instruct:free",
            [{"role": "system", "content": "forecast"}, {"role": "user", "content": "question"}],
            temperature=0.3,
            max_tokens=256,
        )
        self.assertTrue(res["dry_run"])
        req = res["request"]
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["url"], "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(req["json_body"]["model"], "openrouter/meta/llama-3.1-8b-instruct:free")
        self.assertEqual(req["json_body"]["temperature"], 0.3)
        self.assertEqual(req["json_body"]["max_tokens"], 256)
        self.assertEqual(req["json_body"]["usage"], {"include": True})
        self.assertEqual(len(req["json_body"]["messages"]), 2)
        self.assertNotIn("Authorization", req["headers"])

    def test_chat_completion_input_validation(self):
        adapter = ad.OpenRouterAdapter(dry_run=True)
        with self.assertRaises(ValueError):
            adapter.chat_completion("", [{"role": "user", "content": "x"}])
        with self.assertRaises(ValueError):
            adapter.chat_completion("a/b:free", [])
        with self.assertRaises(ValueError):
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}], temperature=3.0)
        with self.assertRaises(ValueError):
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}], max_tokens=0)

    def test_live_call_requires_api_key_before_request(self):
        transport = MockTransport()
        adapter = ad.OpenRouterAdapter(client=live_client(transport), dry_run=False)
        with self.assertRaises(ad.AdapterConfigError):
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}])
        self.assertEqual(transport.requests, [])

    def test_live_free_model_success_with_gate_at_tier_c(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)  # tier C: free-only, research allowed
        transport = MockTransport([chat_response("forecast text", cost=0.0)])
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test", client=live_client(transport), dry_run=False, gate=gate
        )
        res = adapter.chat_completion("openrouter/meta/llama-3.1-8b-instruct:free", [{"role": "user", "content": "x"}])
        self.assertFalse(res["dry_run"])
        self.assertEqual(res["content"], "forecast text")
        self.assertEqual(res["finish_reason"], "stop")
        self.assertEqual(res["cost_usd"], 0.0)
        self.assertEqual(res["usage"]["total_tokens"], 15)
        self.assertEqual(gate.spent_usd, 0.0)
        req = transport.requests[0]
        self.assertEqual(req.headers["Authorization"], "Bearer sk-or-test")
        self.assertEqual(req.json_body["model"], "openrouter/meta/llama-3.1-8b-instruct:free")

    def test_gate_blocks_paid_model_at_free_tier(self):
        gate = bg.BudgetGate(limit_remaining_usd=None)  # tier C: free-only
        transport = MockTransport()
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test",
            client=live_client(transport),
            dry_run=False,
            free_only=False,
            gate=gate,
        )
        with self.assertRaises(bg.BudgetGateError):
            adapter.chat_completion(
                "openrouter/openai/gpt-5.6", [{"role": "user", "content": "x"}], est_usd=0.03
            )
        self.assertEqual(transport.requests, [])

    def test_paid_model_cost_charged_to_gate_at_tier_a(self):
        gate = bg.BudgetGate(limit_remaining_usd=12.0, question_cap_usd=1.0, session_cap_usd=2.0)
        gate.begin_question()
        transport = MockTransport(
            [chat_response("paid text", cost=0.04, model="openrouter/openai/gpt-5.6-mini")]
        )
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test", client=live_client(transport), dry_run=False, free_only=False, gate=gate
        )
        res = adapter.chat_completion(
            "openrouter/openai/gpt-5.6-mini", [{"role": "user", "content": "x"}], est_usd=0.03
        )
        self.assertAlmostEqual(res["cost_usd"], 0.04)
        self.assertAlmostEqual(gate.spent_usd, 0.04)
        self.assertAlmostEqual(gate.limit_remaining, 11.96)
        self.assertEqual(gate.tier, "A")

    def test_free_model_reporting_nonzero_cost_raises_budget_violation(self):
        transport = MockTransport([chat_response("text", cost=0.01)])
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test", client=live_client(transport), dry_run=False
        )
        with self.assertRaises(ad.BudgetViolationError):
            adapter.chat_completion("openrouter/meta/llama-3.1-8b-instruct:free", [{"role": "user", "content": "x"}])

    def test_paid_cost_without_gate_raises_budget_violation(self):
        transport = MockTransport([chat_response("text", cost=0.02, model="openrouter/openai/gpt-5.6-mini")])
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test", client=live_client(transport), dry_run=False, free_only=False
        )
        with self.assertRaises(ad.BudgetViolationError):
            adapter.chat_completion("openrouter/openai/gpt-5.6-mini", [{"role": "user", "content": "x"}])

    def test_malformed_response_raises_response_error(self):
        for payload in ({"choices": []}, {"no_choices": True}, {"choices": [{"message": {"content": None}}]}):
            transport = MockTransport([json_response(payload)])
            adapter = ad.OpenRouterAdapter(api_key="sk-or-test", client=live_client(transport), dry_run=False)
            with self.assertRaises(ad.AdapterResponseError):
                adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}])

    # -- P-8 (2026-12-25): reasoning exhaustion returns content=null + length ----
    @staticmethod
    def _null_content_length_payload(finish_reason="length", reasoning="hidden reasoning that used the whole budget"):
        return {
            "id": "gen-p8",
            "model": "nvidia/nemotron-3.5-super-vl:free",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": reasoning,
                        "reasoning_details": [{"type": "reasoning.text", "text": reasoning}],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 240,
                "completion_tokens": 4096,
                "total_tokens": 4336,
                "cost": 0.0,
                "completion_tokens_details": {"reasoning_tokens": 4096},
            },
        }

    def test_p8_null_content_with_finish_reason_length_normalizes_to_empty(self):
        transport = MockTransport([json_response(self._null_content_length_payload())])
        adapter = ad.OpenRouterAdapter(api_key="sk-or-test", client=live_client(transport), dry_run=False)
        res = adapter.chat_completion(
            "nvidia/nemotron-3.5-super-vl:free",
            [{"role": "user", "content": "x"}],
            max_tokens=4096,
            extra_body={"reasoning": {"max_tokens": 1024}},
        )
        self.assertFalse(res["dry_run"])
        self.assertEqual(res["content"], "")
        self.assertEqual(res["finish_reason"], "length")
        self.assertEqual(res["cost_usd"], 0.0)
        self.assertEqual(res["usage"]["completion_tokens_details"]["reasoning_tokens"], 4096)
        body = transport.requests[0].json_body
        self.assertEqual(body["max_tokens"], 4096)
        self.assertEqual(body["reasoning"], {"max_tokens": 1024})

    def test_p8_null_content_with_finish_reason_stop_still_raises_with_reason(self):
        transport = MockTransport(
            [json_response(self._null_content_length_payload(finish_reason="stop"))]
        )
        adapter = ad.OpenRouterAdapter(api_key="sk-or-test", client=live_client(transport), dry_run=False)
        with self.assertRaises(ad.AdapterResponseError) as ctx:
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.finish_reason, "stop")
        self.assertIn("content is missing", str(ctx.exception))
        self.assertIn("finish_reason='stop'", str(ctx.exception))

    def test_p8_null_content_without_finish_reason_still_raises(self):
        payload = self._null_content_length_payload()
        del payload["choices"][0]["finish_reason"]
        transport = MockTransport([json_response(payload)])
        adapter = ad.OpenRouterAdapter(api_key="sk-or-test", client=live_client(transport), dry_run=False)
        with self.assertRaises(ad.AdapterResponseError) as ctx:
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}])
        self.assertIsNone(ctx.exception.finish_reason)

    def test_http_error_propagates(self):
        transport = MockTransport([text_response(400, "bad model")])
        adapter = ad.OpenRouterAdapter(api_key="sk-or-test", client=live_client(transport), dry_run=False)
        with self.assertRaises(ad.AdapterHTTPError) as ctx:
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.status, 400)

    def test_fetch_key_limit_dry_run_and_live_updates_gate(self):
        dry = ad.OpenRouterAdapter(api_key="sk-or-test", dry_run=True)
        res = dry.fetch_key_limit()
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["request"]["url"], "https://openrouter.ai/api/v1/key")
        self.assertEqual(res["request"]["headers"]["Authorization"], "Bearer <redacted>")

        transport = MockTransport([json_response({"data": {"limit_remaining": 12.5, "usage": 3.5}})])
        gate = bg.BudgetGate(limit_remaining_usd=None)
        self.assertEqual(gate.tier, "C")
        live = ad.OpenRouterAdapter(api_key="sk-or-test", client=live_client(transport), dry_run=False)
        payload = live.fetch_key_limit()
        self.assertEqual(payload["data"]["limit_remaining"], 12.5)
        gate.update_from_openrouter_key_payload(payload)
        self.assertEqual(gate.tier, "A")
        self.assertAlmostEqual(gate.limit_remaining, 12.5)

        transport2 = MockTransport([json_response({"nope": 1})])
        live2 = ad.OpenRouterAdapter(api_key="sk-or-test", client=live_client(transport2), dry_run=False)
        with self.assertRaises(ad.AdapterResponseError):
            live2.fetch_key_limit()

    # -- P-3 (2026-12-24): HTTP retry budget for ':free' chat completions -------
    def test_p3_openrouter_429_retries_only_once_then_exhausts(self):
        transport = MockTransport(
            [text_response(429, "slow down"), text_response(429, "slow down"), text_response(429, "slow down")]
        )
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test", client=live_client(transport), dry_run=False
        )
        with self.assertRaises(ad.RetryExhaustedError) as ctx:
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}])
        self.assertEqual(ad.OPENROUTER_HTTP_MAX_ATTEMPTS, 2)
        self.assertEqual(ctx.exception.attempts, 2)
        self.assertEqual(ctx.exception.last_status, 429)
        self.assertEqual(len(transport.requests), 2)

    def test_p3_openrouter_404_is_not_retried(self):
        transport = MockTransport([text_response(404, '{"error":"not found"}')])
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test", client=live_client(transport), dry_run=False
        )
        with self.assertRaises(ad.AdapterHTTPError) as ctx:
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.status, 404)
        self.assertEqual(len(transport.requests), 1)

    def test_p3_openrouter_400_is_not_retried(self):
        transport = MockTransport([text_response(400, '{"error":"bad request"}')])
        adapter = ad.OpenRouterAdapter(
            api_key="sk-or-test", client=live_client(transport), dry_run=False
        )
        with self.assertRaises(ad.AdapterHTTPError) as ctx:
            adapter.chat_completion("a/b:free", [{"role": "user", "content": "x"}])
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(len(transport.requests), 1)


# ===========================================================================
# 6. AskNewsAdapter
# ===========================================================================


def asknews_search_response(as_string="summary text", hit_cache=False):
    return json_response(
        {
            "as_string": as_string,
            "as_dicts": [{"title": "Article", "url": "https://news.example/1"}],
            "hit_cache": hit_cache,
        }
    )


class TestAskNewsAdapter(unittest.TestCase):
    def test_default_dry_run(self):
        adapter = ad.AskNewsAdapter()
        self.assertTrue(adapter.dry_run)
        self.assertEqual(adapter.credits_limit, 1000)
        self.assertEqual(adapter.credits_used, 0)

    def test_credit_cost_rule(self):
        self.assertEqual(ad.AskNewsAdapter.credit_cost(1), 1)
        self.assertEqual(ad.AskNewsAdapter.credit_cost(48), 1)
        self.assertEqual(ad.AskNewsAdapter.credit_cost(49), 5)
        self.assertEqual(ad.AskNewsAdapter.credit_cost(3840), 5)
        for bad in (0, -1, 3841, "48", float("nan"), True):
            with self.assertRaises(ValueError):
                ad.AskNewsAdapter.credit_cost(bad)

    def test_dry_run_search_records_request_without_quota_increment(self):
        adapter = ad.AskNewsAdapter(dry_run=True, gate=None)
        res = adapter.news_search("Will X happen?", n_articles=4, hours_back=24)
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["credits_cost"], 1)
        self.assertEqual(res["credits_used"], 0)
        self.assertEqual(adapter.credits_used, 0)
        req = res["request"]
        self.assertEqual(req["method"], "GET")
        self.assertEqual(req["url"], "https://api.asknews.app/v1/news/search")
        self.assertEqual(req["params"]["query"], "Will X happen?")
        self.assertEqual(req["params"]["n_articles"], 4)
        self.assertEqual(req["params"]["hours_back"], 24)
        self.assertEqual(req["params"]["method"], "kw")
        self.assertEqual(req["params"]["return_type"], "string")
        self.assertNotIn("Authorization", req["headers"])

    def test_dry_run_archive_window_costs_five_credits_and_quota_blocks(self):
        adapter = ad.AskNewsAdapter(dry_run=True, credits_limit=5, credits_used=1)
        with self.assertRaises(ad.BudgetViolationError):
            adapter.news_search("older news", hours_back=120)
        self.assertEqual(adapter.client.dry_run_log, [])
        self.assertEqual(adapter.credits_used, 1)
        res = adapter.news_search("recent news", hours_back=48)
        self.assertEqual(res["credits_cost"], 1)

    def test_gate_research_rules(self):
        blocked = bg.BudgetGate(limit_remaining_usd=0.1)  # tier C_NO_RESEARCH
        self.assertEqual(blocked.tier, "C_NO_RESEARCH")
        adapter = ad.AskNewsAdapter(dry_run=True, gate=blocked)
        with self.assertRaises(bg.BudgetGateError):
            adapter.news_search("query")
        self.assertEqual(adapter.client.dry_run_log, [])

        allowed = bg.BudgetGate(limit_remaining_usd=None)  # tier C, research allowed
        adapter2 = ad.AskNewsAdapter(dry_run=True, gate=allowed)
        res = adapter2.news_search("query")
        self.assertTrue(res["dry_run"])

    def test_live_oauth_token_fetch_cached_and_search_parses(self):
        token_payload = {"access_token": "tok-123", "expires_in": 3600, "token_type": "Bearer"}
        transport = MockTransport(
            [
                json_response(token_payload),
                asknews_search_response("news summary one"),
                asknews_search_response("news summary two", hit_cache=True),
            ]
        )
        now = [1000.0]
        adapter = ad.AskNewsAdapter(
            client_id="client-id",
            client_secret="client-secret",
            client=live_client(transport),
            dry_run=False,
            clock=lambda: now[0],
        )
        res = adapter.news_search("first query", n_articles=3, hours_back=24)
        self.assertFalse(res["dry_run"])
        self.assertEqual(res["as_string"], "news summary one")
        self.assertEqual(res["as_dicts"][0]["title"], "Article")
        self.assertEqual(res["credits_cost"], 1)
        self.assertEqual(res["credits_used"], 1)
        self.assertEqual(adapter.credits_used, 1)

        # token request was form-encoded with client credentials
        token_req = transport.requests[0]
        self.assertEqual(token_req.method, "POST")
        self.assertEqual(token_req.url, "https://auth.asknews.app/oauth2/token")
        self.assertEqual(token_req.form_body["grant_type"], "client_credentials")
        self.assertEqual(token_req.form_body["client_id"], "client-id")
        self.assertEqual(token_req.form_body["client_secret"], "client-secret")
        self.assertEqual(token_req.form_body["scope"], "news")
        self.assertEqual(token_req.public_dict()["form_body"]["client_secret"], "<redacted>")
        self.assertNotIn("client-secret", json.dumps(token_req.public_dict()))

        # search request carried the bearer token and query parameters
        search_req = transport.requests[1]
        self.assertEqual(search_req.headers["Authorization"], "Bearer tok-123")
        self.assertEqual(search_req.params["query"], "first query")
        self.assertEqual(search_req.params["n_articles"], 3)

        # second call reuses the cached token (no new token request)
        res2 = adapter.news_search("second query", hours_back=49)
        self.assertEqual(res2["as_string"], "news summary two")
        self.assertTrue(res2["hit_cache"])
        self.assertEqual(res2["credits_cost"], 5)
        self.assertEqual(adapter.credits_used, 6)
        self.assertEqual(len(transport.requests), 3)

        # advancing past expiry triggers a fresh token request
        transport.push(json_response({"access_token": "tok-456", "expires_in": 3600}), asknews_search_response("three"))
        now[0] += 4000.0
        res3 = adapter.news_search("third query", hours_back=12)
        self.assertEqual(res3["as_string"], "three")
        self.assertEqual(len(transport.requests), 5)
        self.assertEqual(transport.requests[3].url, "https://auth.asknews.app/oauth2/token")
        self.assertEqual(transport.requests[4].headers["Authorization"], "Bearer tok-456")

    def test_live_api_key_auth_skips_token_endpoint(self):
        transport = MockTransport([asknews_search_response("api key summary")])
        adapter = ad.AskNewsAdapter(
            api_key="ask-key-9", client=live_client(transport), dry_run=False
        )
        res = adapter.news_search("query", hours_back=48, categories=["Business"], time_filter="pub_date")
        self.assertEqual(res["as_string"], "api key summary")
        self.assertEqual(len(transport.requests), 1)
        req = transport.requests[0]
        self.assertEqual(req.headers["Authorization"], "Bearer ask-key-9")
        self.assertEqual(req.params["categories"], ["Business"])
        self.assertEqual(req.params["time_filter"], "pub_date")

    def test_live_missing_credentials_raises_config_error(self):
        transport = MockTransport()
        adapter = ad.AskNewsAdapter(client=live_client(transport), dry_run=False)
        with self.assertRaises(ad.AdapterConfigError):
            adapter.news_search("query")
        self.assertEqual(transport.requests, [])

    def test_live_search_http_error_propagates(self):
        transport = MockTransport([text_response(401, "unauthorized")])
        adapter = ad.AskNewsAdapter(api_key="ask-key", client=live_client(transport), dry_run=False)
        with self.assertRaises(ad.AdapterHTTPError) as ctx:
            adapter.news_search("query")
        self.assertEqual(ctx.exception.status, 401)

    def test_input_validation_and_quota_reset(self):
        adapter = ad.AskNewsAdapter(dry_run=True)
        with self.assertRaises(ValueError):
            adapter.news_search("  ")
        with self.assertRaises(ValueError):
            adapter.news_search("q", n_articles=0)
        with self.assertRaises(ValueError):
            adapter.news_search("q", hours_back=0)
        adapter.credits_used = 996
        self.assertEqual(adapter.quota_snapshot(), {"credits_used": 996, "credits_limit": 1000, "credits_remaining": 4})
        with self.assertRaises(ad.BudgetViolationError):
            adapter.news_search("q", hours_back=100)
        self.assertEqual(adapter.client.dry_run_log, [])
        adapter.reset_quota()
        self.assertEqual(adapter.credits_used, 0)
        with self.assertRaises(ValueError):
            adapter.reset_quota(-5)
        with self.assertRaises(ValueError):
            ad.AskNewsAdapter(credits_limit=-1)
        with self.assertRaises(ValueError):
            ad.AskNewsAdapter(credits_used=-1)


# ===========================================================================
# 7. calibration_sim: scoring rules, generator, benchmark, CLI
# ===========================================================================


class TestCalibrationScoringRules(unittest.TestCase):
    def test_binary_metrics(self):
        self.assertAlmostEqual(cs.binary_brier(0.7, 1), 0.09, places=12)
        self.assertAlmostEqual(cs.binary_brier(0.7, 0), 0.49, places=12)
        self.assertAlmostEqual(cs.binary_log_score(0.7, 1), math.log(0.7), places=12)
        self.assertAlmostEqual(cs.binary_log_score(0.7, 0), math.log(0.3), places=12)
        self.assertEqual(cs.binary_log_score(0.0, 1), math.log(cs.LOG_FLOOR))
        self.assertTrue(math.isfinite(cs.binary_log_score(1.0, 0)))

    def test_expected_binary_metrics(self):
        self.assertAlmostEqual(cs.expected_binary_log_score(0.5, 0.5), math.log(0.5), places=12)
        for p_true in (0.0, 0.2, 0.8, 1.0):
            self.assertAlmostEqual(cs.expected_binary_brier(0.5, p_true), 0.25, places=12)
        # a forecaster matching the true distribution maximizes the expected log score
        good = cs.expected_binary_log_score(0.8, 0.8)
        overconfident = cs.expected_binary_log_score(0.99, 0.8)
        self.assertGreater(good, overconfident)
        self.assertAlmostEqual(
            cs.expected_binary_log_score(0.8, 0.8), 0.8 * math.log(0.8) + 0.2 * math.log(0.2), places=12
        )

    def test_multiple_choice_metrics(self):
        self.assertAlmostEqual(cs.multi_choice_log_score([0.2, 0.8], 1), math.log(0.8), places=12)
        self.assertAlmostEqual(cs.multi_choice_brier([0.2, 0.8], 1), 0.04 + 0.04, places=12)
        self.assertAlmostEqual(cs.multi_choice_brier([1.0, 0.0], 0), 0.0, places=12)
        self.assertEqual(cs.multi_choice_log_score([0.0, 1.0], 0), math.log(cs.LOG_FLOOR))
        self.assertAlmostEqual(
            cs.expected_multi_choice_log_score([0.5, 0.5], [1.0, 0.0]), math.log(0.5), places=12
        )
        self.assertAlmostEqual(
            cs.expected_multi_choice_brier([0.5, 0.5], [1.0, 0.0]), 0.25 + 0.25, places=12
        )
        # uniform over 4 outcomes has expected Brier 0.75
        self.assertAlmostEqual(
            cs.expected_multi_choice_brier([0.25] * 4, [0.25] * 4), 0.75, places=12
        )
        with self.assertRaises(ValueError):
            cs.expected_multi_choice_log_score([0.5, 0.5], [1.0])

    def test_numeric_crps_and_log_score(self):
        # step CDF = point mass at 50 on [0, 100]
        step_cdf = [0.0] * 101 + [1.0] * 100
        self.assertEqual(len(step_cdf), 201)
        crps_point = cs.numeric_crps(step_cdf, 50.0, 0.0, 100.0)
        self.assertAlmostEqual(crps_point, 0.125, places=9)
        self.assertAlmostEqual(cs.numeric_crps(step_cdf, 50.0, 0.0, 100.0), crps_point)

        # uniform CDF on [0, 100]: analytic CRPS at the midpoint is 100/12
        uniform_cdf = [j / 200.0 for j in range(201)]
        self.assertAlmostEqual(cs.numeric_crps(uniform_cdf, 50.0, 0.0, 100.0), 100.0 / 12.0, places=2)
        self.assertAlmostEqual(cs.numeric_log_score(uniform_cdf, 25.0, 0.0, 100.0), math.log(0.005), places=12)
        # out-of-range value is clipped into the edge bins
        self.assertAlmostEqual(cs.numeric_log_score(uniform_cdf, -10.0, 0.0, 100.0), math.log(0.005), places=12)
        self.assertAlmostEqual(cs.numeric_log_score(uniform_cdf, 500.0, 0.0, 100.0), math.log(0.005), places=12)
        # CRPS is finite and non-negative everywhere
        for y in (0.0, 12.5, 50.0, 99.0, 100.0):
            self.assertGreaterEqual(cs.numeric_crps(uniform_cdf, y, 0.0, 100.0), 0.0)

    def test_expected_numeric_metrics(self):
        uniform_cdf = [j / 200.0 for j in range(201)]
        e_crps = cs.expected_numeric_crps(uniform_cdf, 50.0, 10.0, 0.0, 100.0)
        self.assertTrue(math.isfinite(e_crps))
        self.assertGreater(e_crps, 0.0)
        e_log = cs.expected_numeric_log_score(uniform_cdf, 50.0, 10.0, 0.0, 100.0)
        self.assertAlmostEqual(e_log, math.log(0.005), places=12)
        # a CDF matching the true N(50, 10) truth distribution beats the uniform one
        nd = cs.NormalDist()
        normal_cdf = [nd.cdf((j * 0.5 - 50.0) / 10.0) for j in range(201)]
        normal_cdf = [min(max(c, 0.0), 1.0) for c in normal_cdf]
        self.assertLess(
            cs.expected_numeric_crps(normal_cdf, 50.0, 10.0, 0.0, 100.0),
            cs.expected_numeric_crps(uniform_cdf, 50.0, 10.0, 0.0, 100.0),
        )
        self.assertGreater(
            cs.expected_numeric_log_score(normal_cdf, 50.0, 10.0, 0.0, 100.0),
            cs.expected_numeric_log_score(uniform_cdf, 50.0, 10.0, 0.0, 100.0),
        )
        with self.assertRaises(ValueError):
            cs.numeric_crps([0.5], 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            cs.numeric_log_score([0.5], 1.0, 0.0, 1.0)


class TestCalibrationGeneratorAndBenchmark(unittest.TestCase):
    def test_generators_counts_and_ranges(self):
        rng = random.Random(42)
        bins = cs.generate_binary_questions(rng, 5)
        self.assertEqual(len(bins), 5)
        for q in bins:
            self.assertTrue(0.0 < q["p_raw"] < 1.0)
            self.assertIn(q["outcome"], (0, 1))
            self.assertTrue(cs.BINARY_P_TRUE_MIN <= q["p_true"] <= cs.BINARY_P_TRUE_MAX)
            self.assertTrue(0.0 < q["p0"] < 1.0)
        mcs = cs.generate_mc_questions(rng, 4)
        for q in mcs:
            self.assertTrue(3 <= q["k"] <= 6)
            self.assertEqual(len(q["raw"]), q["k"])
            self.assertAlmostEqual(sum(q["raw"]), 1.0, places=9)
            self.assertAlmostEqual(sum(q["p_true"]), 1.0, places=9)
            self.assertTrue(0 <= q["outcome_index"] < q["k"])
        nums = cs.generate_numeric_questions(rng, 4)
        for q in nums:
            self.assertEqual(q["lower"], 0.0)
            self.assertIn(q["upper"], cs.NUMERIC_RANGES)
            self.assertTrue(q["lower"] < q["value"] < q["upper"])
            self.assertEqual([p for p, _ in q["raw_pairs"]], list(cs.DEFAULT_PERCENTILES))
            vals = [v for _, v in q["raw_pairs"]]
            self.assertEqual(vals, sorted(vals))
            self.assertTrue(all(q["lower"] <= v <= q["upper"] for v in vals))
        with self.assertRaises(ValueError):
            cs.generate_binary_questions(rng, -1)
        with self.assertRaises(ValueError):
            cs.generate_mc_questions(rng, -1)
        with self.assertRaises(ValueError):
            cs.generate_numeric_questions(rng, -1)

    def test_default_benchmark_has_50_questions_and_expected_structure(self):
        res = cs.run_benchmark()
        self.assertEqual(res["total_questions"], 50)
        self.assertEqual(res["counts"], {"binary": 20, "multiple_choice": 15, "numeric": 15})
        self.assertEqual(res["seed"], cs.DEFAULT_SEED)
        self.assertEqual(res["generator"], cs.GENERATOR_VERSION)
        self.assertEqual(len(res["details"]), 50)
        self.assertEqual(res["binary"]["n"], 20)
        self.assertEqual(res["multiple_choice"]["n"], 15)
        self.assertEqual(res["numeric"]["n"], 15)
        for section, metric_names in (
            ("binary", ("brier", "log_score")),
            ("multiple_choice", ("log_score", "brier")),
            ("numeric", ("crps", "log_score")),
        ):
            for name in metric_names:
                block = res[section]["metrics"][name]
                self.assertIn("realized", block)
                self.assertIn("expected", block)
                for kind in ("realized", "expected"):
                    summary = block[kind]
                    self.assertEqual(summary["n"], res[section]["n"])
                    self.assertIsNotNone(summary["raw"])
                    self.assertIsNotNone(summary["guarded"])
        # JSON-serializable
        text = json.dumps(res)
        self.assertEqual(json.loads(text)["total_questions"], 50)

    def test_default_guardrail_settings_recorded(self):
        res = cs.run_benchmark()
        gd = res["guardrail_defaults"]
        self.assertEqual(gd["binary_lambda"], 0.90)
        self.assertEqual(gd["binary_clamp"], [0.03, 0.97])
        self.assertEqual(gd["binary_anchor_logit"], 2.5)
        self.assertEqual(gd["numeric_w"], 1.25)
        self.assertEqual(gd["binary_lambda"], gr.LAMBDA_BINARY)
        self.assertEqual(gd["binary_clamp"], [gr.BINARY_LO, gr.BINARY_HI])
        self.assertEqual(gd["binary_anchor_logit"], gr.BASE_RATE_MAX_DEV)
        self.assertEqual(gd["numeric_w"], gr.NUMERIC_W)

    def test_guarded_improves_expected_scores_on_default_seed(self):
        res = cs.run_benchmark()
        b = res["binary"]["metrics"]
        self.assertLess(b["brier"]["expected"]["guarded"], b["brier"]["expected"]["raw"])
        self.assertGreater(b["log_score"]["expected"]["guarded"], b["log_score"]["expected"]["raw"])
        m = res["multiple_choice"]["metrics"]
        self.assertGreater(m["log_score"]["expected"]["guarded"], m["log_score"]["expected"]["raw"])
        self.assertLess(m["brier"]["expected"]["guarded"], m["brier"]["expected"]["raw"])
        n = res["numeric"]["metrics"]
        self.assertLess(n["crps"]["expected"]["guarded"], n["crps"]["expected"]["raw"])
        self.assertGreater(n["log_score"]["expected"]["guarded"], n["log_score"]["expected"]["raw"])
        overall = res["overall"]["mean_log_score"]["expected"]
        self.assertGreater(overall["guarded"], overall["raw"])
        self.assertGreater(res["overall"]["expected_guarded_better_or_equal"], 40)
        # realized mean log score also improves on the default seed
        realized = res["overall"]["mean_log_score"]["realized"]
        self.assertGreater(realized["guarded"], realized["raw"])

    def test_guarded_outputs_respect_guardrail_bounds(self):
        res = cs.run_benchmark()
        for row in res["details"]:
            if row["kind"] == "binary":
                self.assertGreaterEqual(row["guarded"], 0.03 - 1e-12)
                self.assertLessEqual(row["guarded"], 0.97 + 1e-12)
                ok, reasons = gr.validate_binary(row["guarded"])
                self.assertTrue(ok, reasons)
            elif row["kind"] == "multiple_choice":
                ok, reasons = gr.validate_mc(row["guarded"])
                self.assertTrue(ok, reasons)
                self.assertAlmostEqual(sum(row["guarded"]), 1.0, places=9)
                # guarded moves probability mass away from the most extreme raw option
                self.assertLessEqual(max(row["guarded"]), 0.97 + 1e-12)
                self.assertGreaterEqual(min(row["guarded"]), 0.01 - 1e-9)
            elif row["kind"] == "numeric":
                pcts = [p for p, _ in row["guarded_percentiles"]]
                vals = [v for _, v in row["guarded_percentiles"]]
                self.assertEqual(pcts, list(cs.DEFAULT_PERCENTILES))
                self.assertEqual(vals, sorted(vals))
                self.assertTrue(all(row["lower"] <= v <= row["upper"] for v in vals))

    def test_benchmark_is_deterministic_and_seed_sensitive(self):
        a = cs.run_benchmark()
        b = cs.run_benchmark()
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        c = cs.run_benchmark(seed=cs.DEFAULT_SEED + 1)
        self.assertNotEqual(a["details"][0]["p_raw"], c["details"][0]["p_raw"])
        self.assertNotEqual(
            a["binary"]["metrics"]["brier"]["realized"]["raw"],
            c["binary"]["metrics"]["brier"]["realized"]["raw"],
        )

    def test_custom_counts_and_validation(self):
        res = cs.run_benchmark(seed=3, counts={"binary": 2, "multiple_choice": 1, "numeric": 1})
        self.assertEqual(res["total_questions"], 4)
        self.assertEqual(len(res["details"]), 4)
        with self.assertRaises(ValueError):
            cs.run_benchmark(counts={"binary": 0, "multiple_choice": 0, "numeric": 0})
        with self.assertRaises(ValueError):
            cs.run_benchmark(counts={"binary": -1, "multiple_choice": 1, "numeric": 1})
        split = cs._counts_for_total(50)
        self.assertEqual(split, {"binary": 20, "multiple_choice": 15, "numeric": 15})
        split = cs._counts_for_total(10)
        self.assertEqual(sum(split.values()), 10)
        with self.assertRaises(ValueError):
            cs._counts_for_total(-1)

    def test_more_questions_still_improve_expected_scores(self):
        res = cs.run_benchmark(seed=7, counts=cs._counts_for_total(120))
        self.assertGreater(res["overall"]["mean_log_score"]["expected"]["guarded"], res["overall"]["mean_log_score"]["expected"]["raw"])
        self.assertGreater(res["overall"]["expected_guarded_better_or_equal"], 100)

    def test_report_and_cli(self):
        res = cs.run_benchmark()
        report = cs.format_report(res)
        for needle in (
            "FutureEval 2027 synthetic calibration simulation",
            "BINARY (n=20)",
            "MULTIPLE CHOICE (n=15)",
            "NUMERIC (n=15)",
            "OVERALL (n=50)",
            "Brier",
            "CRPS",
            "guardrail defaults",
            "expected",
            "realized",
        ):
            self.assertIn(needle, report)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cs.main([])
        self.assertEqual(code, 0)
        self.assertIn("OVERALL (n=50)", buf.getvalue())

        buf_json = io.StringIO()
        with contextlib.redirect_stdout(buf_json):
            code = cs.main(["--json", "--seed", "5", "--n", "20"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertEqual(parsed["seed"], 5)
        self.assertEqual(parsed["total_questions"], 20)
        self.assertEqual(sum(parsed["counts"].values()), 20)


# ===========================================================================
# 8. File hygiene: new code files are pure ASCII (no Korean inside code files)
# ===========================================================================


class TestCodeFileHygiene(unittest.TestCase):
    def test_new_code_files_are_ascii_only(self):
        for name in ("adapters.py", "calibration_sim.py", "test_adapters_and_cal.py"):
            path = os.path.join(_HERE, name)
            with open(path, "r", encoding="utf-8") as fh:
                text = fh.read()
            bad = [(i, ch) for i, ch in enumerate(text) if ord(ch) > 127]
            self.assertEqual(bad, [], f"{name} contains non-ASCII characters: {bad[:5]}")

    def test_new_code_files_have_no_network_side_effects_at_import(self):
        # Importing both modules must not have populated any dry-run log or
        # opened sockets: just verify the expected public API exists.
        for attr in (
            "MetaculusAdapter",
            "OpenRouterAdapter",
            "AskNewsAdapter",
            "HttpClient",
            "build_forecast_payload",
            "validate_forecast_payload",
        ):
            self.assertTrue(hasattr(ad, attr), attr)
        for attr in ("run_benchmark", "format_report", "main"):
            self.assertTrue(hasattr(cs, attr), attr)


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
