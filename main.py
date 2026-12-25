#!/usr/bin/env python3
"""FutureEval 2027 forecasting bot - end-to-end dry-run pipeline (stdlib only).

One question, one pass:

    question intake (MetaculusAdapter, fixture in dry-run)
      -> research brief (AskNewsAdapter, BudgetGate-gated, skipped at C_NO_RESEARCH)
      -> blind base rate P0 for binary questions (1 call, no news)
      -> 3-forecaster ensemble (OpenRouterAdapter, ':free' models only;
         the BudgetGate tier plan decides how many forecasters run)
      -> aggregate.py (equal-weight pooling)
      -> guardrails.py (deterministic anti-overconfidence rules)
      -> calibration_750.py (OPTIONAL, --calibration-750, default off: binary only,
         ridge blend of base rate + evidence -> bounded Platt -> extremal cap)
      -> Metaculus forecast schema validation (adapters.validate_forecast_payload)
      -> live only: POST forecast + private comment (MetaculusAdapter.submit_forecast)
      -> one deterministic JSONL line in the run report

Modes
-----
* ``--dry-run`` (default): no network calls and NO forecast POSTs. The open
  question list is loaded from the mock fixture (``fixtures/minibench_mock_6q.json``)
  through the same flatten/normalize path the adapter uses for live posts.
  The OpenRouter/AskNews adapters run in dry-run mode, so every request is
  validated and recorded (credentials redacted) but never sent; missing
  completion text and news snippets come from deterministic offline stand-ins
  (``DryRunLLM`` and the fixture's ``mock_research`` strings). The forecast
  payload that would be submitted is validated and written to the JSONL report
  with ``"submitted": false``.
* ``--live``: hard-guarded. It runs only when the environment variable
  ``METACULUS_ALLOW_LIVE=1`` is set explicitly AND the required secrets are
  present (``METACULUS_TOKEN``, ``OPENROUTER_API_KEY``; AskNews credentials are
  optional as a pair) AND no personal paid-provider key is in the environment.
  Live mode reads open questions with ``MetaculusAdapter.list_open_questions``,
  refreshes the BudgetGate balance from ``OpenRouterAdapter.fetch_key_limit``,
  and submits each validated forecast with one private comment.

Strict $0 rules
---------------
* OpenRouter is always constructed with ``free_only=True`` and the roster only
  contains ``:free`` model ids; any other model raises BudgetViolationError
  before a request is built.
* The BudgetGate tier plan (from ``limit_remaining``) governs the pipeline:
  the number of forecasters (3 at B/A, 2 at A2, 1 at C/C_NO_RESEARCH) and
  whether AskNews research is allowed (off at C_NO_RESEARCH).
* A failed question is skipped and logged with its error; it is never replaced
  by a 50% fallback or another default.

CLI
---
    python3 main.py                                   # dry-run, full 6-question fixture
    python3 main.py --max-questions 2 --out logs/report.jsonl
    python3 main.py --limit-remaining-usd 0.25        # exercise tier C_NO_RESEARCH
    METACULUS_ALLOW_LIVE=1 python3 main.py --live     # live (also needs secrets)

Idempotency (one forecast per question)
---------------------------------------
This scaffold follows the Metaculus bot-tournament rule of one forecast per
question with a persisted submission state (``state_store.py``, default
``logs/submission_state.json``, override with ``--state-path``). In the live
path only: a question whose ``question_id`` is already recorded with
``submitted: true`` is skipped (``skipped: true``, ``skip_reason:
"already_submitted"``) before any model call, and a question is written to the
state file only after the Metaculus API accepted the submission (HTTP 200/201).
A failed submit is recorded as ``failed`` and stays retryable on the next
20-minute run. Dry-run never reads or writes the state file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Mapping, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:  # allow importing the sibling modules from any cwd
    sys.path.insert(0, _HERE)

import adapters as ad  # noqa: E402
import aggregate as aggregate  # noqa: E402
import budget_gate as bg  # noqa: E402
import calibration_750 as cal750  # noqa: E402
import guardrails as gr  # noqa: E402
import state_store as ss  # noqa: E402

__all__ = [
    "LIVE_ENV_FLAG",
    "REQUIRED_LIVE_SECRETS",
    "DEFAULT_FIXTURE_PATH",
    "DEFAULT_OUT_PATH",
    "DEFAULT_STATE_PATH",
    "DEFAULT_FORECASTER_MODELS",
    "FALLBACK_FORECASTER_MODELS",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_REASONING_MAX_TOKENS",
    "REASONING_CAP_MODELS",
    "DEFAULT_DAILY_CALL_CAP",
    "DEFAULT_MAX_FALLBACKS",
    "DEFAULT_RUN_BUDGET_SECONDS",
    "STATE_RESET_ENV_FLAG",
    "FORECAST_TYPES",
    "SUPPORTED_TYPES",
    "ResponseParseError",
    "EmptyLengthCompletionError",
    "LiveGuardError",
    "DailyCallCapError",
    "DailyCallTracker",
    "ModelCircuitBreaker",
    "classify_submit_failure",
    "DryRunLLM",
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
]

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

LIVE_ENV_FLAG = "METACULUS_ALLOW_LIVE"
STATE_RESET_ENV_FLAG = "METACULUS_ALLOW_STATE_RESET"
REQUIRED_LIVE_SECRETS = ("METACULUS_TOKEN", "OPENROUTER_API_KEY")
ASKNEWS_SECRETS = ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET")

DEFAULT_FIXTURE_PATH = os.path.join(_HERE, "fixtures", "minibench_mock_6q.json")
DEFAULT_OUT_PATH = os.path.join(_HERE, "logs", "run_report.jsonl")
DEFAULT_STATE_PATH = ss.DEFAULT_STATE_PATH

# Three independent forecaster model families on OpenRouter ':free' variants
# (zero cost). Every entry MUST end with ':free' (enforced by the adapter and
# by OpenRouterAdapter.check_model_allowed). IDs are the exact model slugs from
# the public catalog GET https://openrouter.ai/api/v1/models (no 'openrouter/'
# prefix: the slug is sent verbatim in the chat-completions request body).
# Verified live on 2026-12-23 against the public OpenRouter model catalog (GET
# https://openrouter.ai/api/v1/models): the previous placeholders
# (gpt-oss-120b:free, llama-3.3-70b-instruct:free, qwen3-235b-a22b:free) are no
# longer offered as ':free' variants.
# 2026-12-24 (P-1): nvidia/nemotron-3-ultra-550b-a55b:free answers HTTP 404
# ("Function ... not found for account"), so slot 1 is now
# nvidia/nemotron-3.5-super-vl:free (probed live 2026-12-24: HTTP 200, content
# in 18.9 s / 657 tokens at max_tokens=1024).
# 2026-12-25 (P-4): the live smoke retest showed glm-5.3 and gemma-4-31b at
# HTTP 429 and flint-v1.1 at 200 with finish_reason=length after 229 s and
# empty content. The roster is now the three nvidia ':free' models that each
# answered finish_reason=stop with visible content in the 2026-12-25 probe
# (super-vl 17.3 s, lightning 21.4 s, nano-omni 10.0 s, all cost 0).
DEFAULT_FORECASTER_MODELS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
)

# ':free' fallbacks if a primary model is retired or rate-limited. Both were
# HTTP 429 on 2026-12-25 (fail in ~0.1 s, cheap) and revive when the shared
# pool recovers. recursive/flint-v1.1:free was REMOVED (P-4): it spent 4096
# completion tokens on hidden reasoning and returned empty content in 229 s.
FALLBACK_FORECASTER_MODELS: tuple[str, ...] = (
    "z-ai/glm-5.3:free",
    "google/gemma-4-31b-it:free",
)

# Metaculus forecast_type values requested from GET /api/posts/.
# "discrete" is a scaled finite-numeric question (options is null; scaling carries
# range_min/range_max and inbound_outcome_count) submitted as a continuous_cdf of
# length inbound_outcome_count + 1 -- see adapters/guardrails discrete helpers.
FORECAST_TYPES: tuple[str, ...] = ("binary", "multiple_choice", "numeric", "discrete")
SUPPORTED_TYPES: tuple[str, ...] = ("binary", "multiple_choice", "numeric", "discrete")

# BudgetGate caps (strict $0: only the tournament-issued :free path runs here).
QUESTION_CAP_USD = 1.0
SESSION_CAP_USD = 2.0

# Metaculus listing and AskNews research parameters.
LIST_LIMIT = 50
LIST_MAX_PAGES = 3
RESEARCH_ARTICLES = 5
RESEARCH_HOURS_BACK = 48  # 1 AskNews credit per search within 48h
RESEARCH_QUERY_MAX_CHARS = 400
RESEARCH_BRIEF_MAX_CHARS = 2000

# Prompt/response controls.
# F7: reasoning-capable ':free' models can spend tokens on hidden reasoning
# before the visible answer; 900 was too low (empty content -> parse failure).
DEFAULT_TEMPERATURE = 0.3
# 2026-12-24 (P-2): raised 2048 -> 4096. Reasoning ':free' models spend the
# hidden-reasoning tokens out of max_tokens (flint-v1.1 used 2048 reasoning
# tokens and returned no content at max_tokens=2048); 4096 leaves room for
# reasoning plus the visible answer.
DEFAULT_MAX_TOKENS = 4096
# P-8 (2026-12-25): the ':free' Nemotron models are reasoning-enabled by default
# and spend max_tokens on hidden reasoning first. With the whole 4096 budget
# spent on reasoning, OpenRouter returned HTTP 200 with finish_reason="length"
# and message.content=null (live smoke 2026-12-25: 6 of 11 calls, 382.5 s =
# ~61% of the run). reasoning.max_tokens caps the hidden reasoning budget:
# probed live 2026-12-25 - super-vl (cap 256: 6.8 s) and lightning (cap 256:
# 5.3 s) both answered finish_reason=stop with reasoning_tokens == cap and
# non-empty content; nano-omni advertises supports_max_tokens=true. 1024 leaves
# at least 3072 of max_tokens for the visible step-by-step answer + final format.
DEFAULT_REASONING_MAX_TOKENS = 1024
# Models that reason by default get the cap. glm-5.3 is reasoning-mandatory
# (default effort "max"), so it is capped too. gemma-4-31b-it is reasoning-off
# by default and is NOT capped: sending reasoning.max_tokens could turn
# reasoning on for it. Every entry ends with ':free' like the roster.
REASONING_CAP_MODELS: frozenset[str] = frozenset(DEFAULT_FORECASTER_MODELS) | frozenset(
    {"z-ai/glm-5.3:free"}
)
# F6: how many fallback models to try per failed model slot.
DEFAULT_MAX_FALLBACKS = 2
# F8: hard cap on OpenRouter calls per UTC day (50/day ':free' limit -> 40
# with a safety buffer). Persisted in the state file as daily_calls.
DEFAULT_DAILY_CALL_CAP = 40
# P-7: run wall-clock budget in seconds. Once this much time has elapsed since
# the pipeline started, no new question is started: each remaining question is
# written as a skipped record (skip_reason "run_budget_exhausted") and the run
# exits normally with its report. The 35-minute GitHub job timeout stays as a
# safety net only. 0 (--run-budget-seconds 0) disables the budget.
DEFAULT_RUN_BUDGET_SECONDS = 25 * 60
RAW_EXCERPT_CHARS = 400
COMMENT_MAX_CHARS = 4000
DEFAULT_AS_OF = "2026-12-28"
PERCENTILES: tuple[int, ...] = (10, 20, 40, 60, 80, 90)

# Normal quantiles for the deterministic dry-run numeric responder (P10..P90).
_NORMAL_Z = {
    10: -1.2815515655446004,
    20: -0.8416212335729143,
    40: -0.2533471031357997,
    60: 0.2533471031357997,
    80: 0.8416212335729143,
    90: 1.2815515655446004,
}

# Metaculus tournament slug for the live listing filter (set from the official
# MiniBench 2027 announcement; can also come from METACULUS_TOURNAMENT_SLUG).
DEFAULT_TOURNAMENT_SLUG = ""

# 750 calibration layer (calibration_750.py): OFF by default so the existing
# pipeline output is unchanged. Enabled with --calibration-750; the extremal
# cap defaults to 0.02 (conservative) and 0.05 selects the overconfidence
# stress mode.
DEFAULT_CALIBRATION_750_ENABLED = False
DEFAULT_CALIBRATION_750_CAP = cal750.DEFAULT_EXTREMAL_CAP

# Robust v2 aggregation candidates (opt-in; default keeps the shipped behavior).
BINARY_AGGREGATE_METHODS: tuple[str, ...] = (
    "linear",
    "median",
    "log",
    "trimmed_log",
    "adaptive",
)
DEFAULT_BINARY_AGGREGATE = "linear"
NUMERIC_AGGREGATE_METHODS: tuple[str, ...] = ("mean", "robust_mean")
DEFAULT_NUMERIC_AGGREGATE = "mean"

SYSTEM_PROMPT_FORECASTER = (
    "You are a professional forecaster interviewing for a job. Use only the information provided. "
    "Think through the question step by step, then give your final forecast in the requested format."
)
SYSTEM_PROMPT_BASE_RATE = (
    "You are a superforecaster. Answer BEFORE seeing any news and return only the requested JSON object."
)

_NUMBER_TOKEN = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_PROBABILITY_RE = re.compile(r"Probability\s*[:=]\s*(" + _NUMBER_TOKEN + r")\s*%", re.IGNORECASE)
_PERCENTILE_RE = re.compile(
    r"\bP\s*(10|20|40|60|80|90)\s*[:=]\s*(" + _NUMBER_TOKEN + r")", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ResponseParseError(ValueError):
    """Raised when a model completion cannot be parsed into a forecast."""


class LiveGuardError(RuntimeError):
    """Raised when --live is requested without the explicit opt-in and secrets."""


class DailyCallCapError(RuntimeError):
    """Raised when the per-UTC-day OpenRouter call budget is exhausted."""


class EmptyLengthCompletionError(ResponseParseError):
    """Empty content with finish_reason == 'length' (hidden reasoning hit max_tokens).

    P-5: a ':free' reasoning model can spend every max_token on hidden
    reasoning and stop at the cap with no visible content (observed live:
    flint-v1.1 returned empty content after 229 s). Re-calling the same model
    in the same run only burns daily calls and minutes, so the circuit breaker
    treats this as a hard failure (run-level block).
    """

    def __init__(
        self,
        message: str,
        *,
        model: str | None = None,
        finish_reason: str | None = "length",
        max_tokens: int | None = None,
    ) -> None:
        super().__init__(message)
        self.model = model
        self.finish_reason = finish_reason
        self.max_tokens = max_tokens


def _is_uncertain_submit_status(status: Any) -> bool:
    """True for HTTP statuses that leave the submit outcome unknown.

    A timeout/disconnect (no status) or a 5xx other than 503 means the server
    may already have stored the forecast. 408/425 are also ambiguous. 4xx
    (including 429) and 503 are definite rejections: nothing was accepted.
    """
    try:
        code = int(status)
    except (TypeError, ValueError):
        return True
    if code in (408, 425):
        return True
    if code >= 500 and code != 503:
        return True
    return False


def classify_submit_failure(exc: BaseException) -> str:
    """Classify a submit exception: 'uncertain' (result unknown) or 'failed' (not accepted)."""
    if isinstance(exc, ad.RetryExhaustedError):
        if exc.last_status is None:
            return "uncertain"
        return "uncertain" if _is_uncertain_submit_status(exc.last_status) else "failed"
    if isinstance(exc, ad.AdapterTransportError):
        return "uncertain"
    if isinstance(exc, ad.AdapterHTTPError):
        return "uncertain" if _is_uncertain_submit_status(exc.status) else "failed"
    return "failed"


class DailyCallTracker:
    """Hard daily OpenRouter call cap persisted in the state store (UTC day).

    ``consume()`` must be called before every OpenRouter request: it increments
    and persists the counter first, and raises :class:`DailyCallCapError` when
    another call would exceed the cap (no call is sent).
    """

    def __init__(self, state_store: "ss.SubmissionStateStore", cap: int) -> None:
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError(f"daily call cap must be a positive integer, got {cap!r}")
        self.state_store = state_store
        self.cap = cap

    @property
    def used(self) -> int:
        return self.state_store.openrouter_calls_today()

    @property
    def remaining(self) -> int:
        return max(0, self.cap - self.used)

    def consume(self, n: int = 1) -> int:
        used = self.used
        if used + n > self.cap:
            raise DailyCallCapError(
                f"daily OpenRouter call cap reached ({used}/{self.cap}); stopping further calls"
            )
        return self.state_store.record_openrouter_call(n)


class ModelCircuitBreaker:
    """Run-level circuit breaker for hard OpenRouter model failures (F9, P-5).

    A ':free' model that fails hard once - HTTP 400/404 (the model is unusable
    on OpenRouter right now), HTTP 429 after the client's retries (the shared
    upstream pool is rate limiting), or P-5: empty content with
    finish_reason == "length" (hidden reasoning exhausted max_tokens and no
    visible answer was produced) - is opened for the rest of the run, so later
    slots and later questions do not spend daily calls on the same failing
    model. Non-hard failures (parse errors on non-empty content, timeouts, 5xx)
    leave the model closed.
    """

    HARD_STATUSES = frozenset({400, 404, 429})

    def __init__(self) -> None:
        self.opened: dict[str, str] = {}

    def is_open(self, model: str) -> bool:
        return model in self.opened

    def record_failure(self, model: str, exc: BaseException) -> bool:
        """Open the circuit for ``model`` if ``exc`` is a hard failure."""
        reason = _hard_failure_reason(exc)
        if reason is None:
            return False
        self.opened.setdefault(str(model), reason)
        return True

    def available(self, candidates: Sequence[str]) -> list[str]:
        return [m for m in candidates if m not in self.opened]

    def snapshot(self) -> dict[str, str]:
        return dict(self.opened)


def _is_empty_length_completion(content: Any, finish_reason: Any) -> bool:
    """P-5: True when a completion has no visible content and stopped at the token cap."""
    text = content if isinstance(content, str) else ""
    return not text.strip() and finish_reason == "length"


def _hard_failure_reason(exc: BaseException) -> str | None:
    """Reason string for a hard model failure (opens the breaker), else ``None``.

    Hard: HTTP 400/404/429 after the adapter's retries (F9) and P-5 empty
    content with finish_reason == "length" (raised as
    :class:`EmptyLengthCompletionError` by ``_complete``).
    """
    if isinstance(exc, EmptyLengthCompletionError):
        return "empty content (finish_reason=length)"
    if isinstance(exc, ad.AdapterHTTPError):
        status = exc.status
    elif isinstance(exc, ad.RetryExhaustedError):
        status = exc.last_status
    else:
        return None
    if status in ModelCircuitBreaker.HARD_STATUSES:
        return f"HTTP {status}"
    return None


def _model_candidates(
    primary: str,
    roster: Sequence[str],
    fallback_models: Sequence[str],
    max_fallbacks: int,
) -> list[str]:
    """Candidate model chain for one ensemble slot: primary, then fallbacks."""
    candidates = [primary]
    if max_fallbacks <= 0:
        return candidates
    roster_set = set(roster)
    added = 0
    for model in fallback_models or ():
        if added >= max_fallbacks:
            break
        if not isinstance(model, str) or not model.strip():
            continue
        if model in candidates or model in roster_set:
            continue
        candidates.append(model)
        added += 1
    return candidates


# ---------------------------------------------------------------------------
# Deterministic dry-run helpers
# ---------------------------------------------------------------------------


def _hash_unit(seed: str) -> float:
    """Deterministic float in [0, 1) from a string seed (SHA-256)."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


class DryRunLLM:
    """Deterministic offline stand-in for OpenRouter completions (dry-run only).

    ``OpenRouterAdapter.chat_completion`` in dry-run mode records the exact
    request body but returns no completion text. This class produces a
    completion string in the same format a live model is instructed to answer
    with, so the full prompt -> parse -> aggregate -> guardrail -> validate
    path runs with zero network calls. Values are pseudo-random but fixed for
    a given (kind, question id, model, sample) seed via SHA-256. They are
    NOT real forecasts.
    """

    def __init__(self, salt: str = "futureeval-2027-dryrun") -> None:
        self.salt = str(salt)

    def _seed(self, kind: str, question: Mapping[str, Any], model: str, sample: int = 0) -> str:
        return f"{self.salt}|{kind}|{question.get('id')}|{model}|{sample}"

    def respond(self, *, kind: str, question: Mapping[str, Any], model: str, sample: int = 0) -> str:
        seed = self._seed(kind, question, model, sample)
        if kind == "base_rate":
            return self._base_rate_text(question, seed)
        return self._prediction_text(question, seed)

    @staticmethod
    def _base_rate_text(question: Mapping[str, Any], seed: str) -> str:
        p0_percent = int(15 + 70 * _hash_unit(seed + "|p0"))
        payload = {
            "reference_class": f"Comparable short-horizon questions on {question.get('type')} outcomes",
            "p0_percent": p0_percent,
            "reasoning": "Dry-run base rate from the reference class alone; no recent news was used.",
        }
        return json.dumps(payload, sort_keys=True)

    @staticmethod
    def _prediction_text(question: Mapping[str, Any], seed: str) -> str:
        qtype = question.get("type")
        if qtype == "binary":
            p = 0.01 + 0.98 * _hash_unit(seed + "|p")
            pct = round(p * 100.0, 1)
            return (
                "Status quo scenario: conditions stay close to the reference class base rate.\n"
                "No/Yes scenarios: moderate moves in either direction are possible.\n"
                f"Probability: {pct:.1f}%"
            )
        if qtype == "multiple_choice":
            options = [str(o) for o in (question.get("options") or [])]
            weights = [0.05 + _hash_unit(seed + f"|opt|{i}") for i in range(len(options))]
            total = sum(weights) or 1.0
            lines = []
            for option, weight in zip(options, weights):
                pct = round(100.0 * weight / total, 1)
                lines.append(f"{option}: {pct:.1f}%")
            return "\n".join(lines)
        if qtype in ("numeric", "discrete"):
            lower, upper = _percentile_bounds(question)
            span = upper - lower
            center = lower + span * (0.25 + 0.5 * _hash_unit(seed + "|center"))
            sigma = span * (0.08 + 0.12 * _hash_unit(seed + "|sigma"))
            lines = []
            for pct in PERCENTILES:
                value = center + _NORMAL_Z[pct] * sigma
                value = min(max(value, lower + span * 0.01), upper - span * 0.01)
                lines.append(f"P{pct}: {round(value, 2)}")
            return "\n".join(lines)
        raise ResponseParseError(f"unsupported question type for dry-run text: {qtype!r}")


# ---------------------------------------------------------------------------
# Response parsing (shared by dry-run and live completions)
# ---------------------------------------------------------------------------


def _percentile_bounds(question: Mapping[str, Any]) -> tuple[float, float]:
    """Percentile elicitation bounds: nominal_min/max for discrete, else range."""
    if question.get("type") == "discrete":
        nmin = question.get("nominal_min")
        nmax = question.get("nominal_max")
        if (
            isinstance(nmin, (int, float))
            and not isinstance(nmin, bool)
            and isinstance(nmax, (int, float))
            and not isinstance(nmax, bool)
            and float(nmin) < float(nmax)
        ):
            return float(nmin), float(nmax)
    return float(question["range_min"]), float(question["range_max"])


def _parse_number_token(token: str, what: str) -> float:
    if "e" in token.lower():
        raise ResponseParseError(f"{what}: scientific notation is not accepted ({token!r})")
    value = float(token)
    if not math.isfinite(value):
        raise ResponseParseError(f"{what}: non-finite number ({token!r})")
    return value


def parse_probability_response(text: str) -> float:
    """Parse a binary completion: the last 'Probability: ZZ%' line -> probability."""
    if not isinstance(text, str) or not text.strip():
        raise ResponseParseError("empty completion text")
    matches = _PROBABILITY_RE.findall(text)
    if not matches:
        raise ResponseParseError("no 'Probability: <number>%' line found")
    value = _parse_number_token(matches[-1], "probability")
    if value < 0.0 or value > 100.0:
        raise ResponseParseError(f"probability percentage out of range [0, 100]: {value!r}")
    return value / 100.0


def parse_category_response(text: str, options: Sequence[str]) -> dict[str, float]:
    """Parse 'Option: ZZ%' lines for every option -> {option: probability}."""
    if not isinstance(text, str) or not text.strip():
        raise ResponseParseError("empty completion text")
    labels = [str(o) for o in options]
    if not labels:
        raise ResponseParseError("question has no options to parse against")
    out: dict[str, float] = {}
    for label in labels:
        escaped = re.escape(label)
        line_re = re.compile(
            r"(?im)^\s*[-*]?\s*[\"']?" + escaped + r"[\"']?\s*[:=]\s*(" + _NUMBER_TOKEN + r")\s*%"
        )
        match = line_re.search(text)
        if match is None:
            inline_re = re.compile(
                r"(?i)(?<![A-Za-z0-9_])"
                + escaped
                + r"(?![A-Za-z0-9_])[\"']?\s*[:=]\s*("
                + _NUMBER_TOKEN
                + r")\s*%"
            )
            match = inline_re.search(text)
        if match is None:
            raise ResponseParseError(f"missing probability for option {label!r}")
        value = _parse_number_token(match.group(1), f"option {label!r}")
        if value < 0.0 or value > 100.0:
            raise ResponseParseError(f"probability for option {label!r} out of range [0, 100]: {value!r}")
        out[label] = value / 100.0
    if sum(out.values()) <= 0.0:
        raise ResponseParseError("option probabilities sum to zero")
    return out


def parse_percentile_response(text: str) -> list[tuple[float, float]]:
    """Parse 'P10: x' .. 'P90: x' lines -> sorted [(percentile, value), ...]."""
    if not isinstance(text, str) or not text.strip():
        raise ResponseParseError("empty completion text")
    stripped = text.strip()
    # Thousands separators (e.g. "1,000,000") are stripped when they group
    # exactly three digits; without this the number regex stops at the comma
    # ("1,000" -> 1).
    stripped = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", stripped)
    found: dict[int, float] = {}
    for match in _PERCENTILE_RE.finditer(stripped):
        pct = int(match.group(1))
        found[pct] = _parse_number_token(match.group(2), f"P{pct}")
    missing = [p for p in PERCENTILES if p not in found]
    if missing:
        raise ResponseParseError(f"missing percentile lines: {missing}")
    pairs = [(float(pct), found[pct]) for pct in PERCENTILES]
    for i in range(1, len(pairs)):
        if pairs[i][1] < pairs[i - 1][1]:
            raise ResponseParseError(
                "percentiles are not monotone non-decreasing: "
                f"P{int(pairs[i - 1][0])}={pairs[i - 1][1]} > P{int(pairs[i][0])}={pairs[i][1]}"
            )
    return pairs


def parse_base_rate_response(text: str) -> dict[str, Any]:
    """Parse the blind base-rate JSON: {\"reference_class\", \"p0_percent\", \"reasoning\"}."""
    if not isinstance(text, str) or not text.strip():
        raise ResponseParseError("empty completion text")
    stripped = text.strip()
    obj: Any = None
    try:
        obj = json.loads(stripped)
    except ValueError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(stripped[start : end + 1])
            except ValueError:
                obj = None
    if not isinstance(obj, Mapping):
        raise ResponseParseError("base-rate response does not contain a JSON object")
    pct = obj.get("p0_percent")
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not math.isfinite(float(pct)):
        raise ResponseParseError(f"p0_percent must be a finite number, got {pct!r}")
    if float(pct) < 0.0 or float(pct) > 100.0:
        raise ResponseParseError(f"p0_percent must be within [0, 100], got {pct!r}")
    reference_class = obj.get("reference_class")
    reasoning = obj.get("reasoning")
    return {
        "p0": float(pct) / 100.0,
        "p0_percent": float(pct),
        "reference_class": reference_class if isinstance(reference_class, str) else None,
        "reasoning": reasoning if isinstance(reasoning, str) else None,
    }


def parse_forecast_response(question: Mapping[str, Any], text: str) -> Any:
    """Dispatch to the parser for the question type."""
    qtype = question.get("type")
    if qtype == "binary":
        return parse_probability_response(text)
    if qtype == "multiple_choice":
        return parse_category_response(text, question.get("options") or [])
    if qtype in ("numeric", "discrete"):
        return parse_percentile_response(text)
    raise ResponseParseError(f"unsupported question type for parsing: {qtype!r}")


# ---------------------------------------------------------------------------
# Prompt builders (architecture doc section 3: base rate + 3-forecaster prompts)
# ---------------------------------------------------------------------------


def _text_or_empty(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _parse_iso_date(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if len(text) == 10:
        text = text + "T00:00:00+00:00"
    elif text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _time_left_text(question: Mapping[str, Any], as_of: str) -> str:
    resolve_dt = _parse_iso_date(question.get("scheduled_resolve_time"))
    if resolve_dt is None:
        return "unknown"
    as_of_dt = _parse_iso_date(as_of)
    if as_of_dt is None:
        return f"resolution {resolve_dt.date().isoformat()}"
    days = max(0, (resolve_dt - as_of_dt).days)
    return f"about {days} days (resolution {resolve_dt.date().isoformat()})"


def _format_plain_number(value: float) -> str:
    """Format a bound in plain decimal notation (never ``1e+06`` / ``1e-06``)."""
    v = float(value)
    if not math.isfinite(v):
        return str(v)
    if v == 0.0:
        return "0"
    text = repr(v)
    if "e" in text or "E" in text:
        text = format(Decimal(text), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _question_cdf_grid(question: Mapping[str, Any]) -> list[float] | None:
    """CDF evaluation grid for a log-scaled numeric/discrete question.

    Returns ``None`` for a linear question (``zero_point`` null) and raises
    ``ValueError`` when a log-scaled question has no valid ``continuous_range``
    grid, so the caller never scores on the wrong grid.
    """
    grid, reasons = ad.log_scale_grid(question)
    if grid is None and reasons:
        raise ValueError(
            "log-scaled question has no valid continuous_range grid: " + "; ".join(reasons)
        )
    return grid


def _format_instructions(question: Mapping[str, Any]) -> str:
    qtype = question.get("type")
    if qtype == "binary":
        return (
            "Final answer format: end with one line\n"
            "Probability: ZZ%\n"
            "with a single probability between 0% and 100%."
        )
    if qtype == "multiple_choice":
        options = [str(o) for o in (question.get("options") or [])]
        example = "\n".join(f"{option}: <number>%" for option in options)
        return (
            "Final answer format: give a probability for EVERY option, one per line, "
            "using the exact option label:\n"
            + example
            + "\nDo not omit low-probability options; the percentages should sum to about 100%."
        )
    if qtype in ("numeric", "discrete"):
        unit = _text_or_empty(question.get("unit"))
        unit_note = f" Use the unit '{unit}'." if unit else ""
        outcome_note = ""
        if qtype == "discrete":
            lower, upper = _percentile_bounds(question)
            count = question.get("inbound_outcome_count")
            if isinstance(count, int) and not isinstance(count, bool) and count >= 1:
                count_txt = f"one of {count} discrete values"
            else:
                count_txt = "a discrete value"
            outcome_note = (
                f" The outcome is {count_txt} from {_format_plain_number(lower)} to "
                f"{_format_plain_number(upper)} (inclusive); "
                "place the percentiles inside that range."
            )
        return (
            "Final answer format: give six percentile lines, one per line:\n"
            "P10: <value>\nP20: <value>\nP40: <value>\nP60: <value>\nP80: <value>\nP90: <value>\n"
            "These are plausible values from the 10th to the 90th percentile. Make the 90/10 "
            "interval wide, keep P10 <= P20 <= P40 <= P60 <= P80 <= P90, and do not use "
            "scientific notation." + unit_note + outcome_note
        )
    return "Give your forecast in the requested format."


def build_base_rate_messages(question: Mapping[str, Any]) -> list[dict[str, str]]:
    """Blind reference-class base rate prompt (binary questions, before research)."""
    title = _text_or_empty(question.get("title"))
    resolution = _text_or_empty(question.get("resolution_criteria"))
    fine_print = _text_or_empty(question.get("fine_print"))
    user = (
        "You are a superforecaster. Answer BEFORE seeing any news.\n"
        f"Question: {title}\n"
        f"Resolution criteria: {resolution}\n"
        f"Fine print: {fine_print}\n\n"
        "1) Name the most relevant reference class of similar past questions/events.\n"
        "2) Give your base rate P0 (0-100%) for this question from that reference class alone "
        "(consider typical base rates: incumbents, status quo, deadlines, etc.).\n"
        "3) One paragraph why. Do NOT use any recent news.\n\n"
        "Return ONLY a JSON object: "
        '{"reference_class": "...", "p0_percent": <0-100>, "reasoning": "..."}'
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_BASE_RATE},
        {"role": "user", "content": user},
    ]


def build_forecast_messages(
    question: Mapping[str, Any],
    *,
    research_brief: str = "",
    p0: float | None = None,
    p0_reason: str = "",
    as_of: str = DEFAULT_AS_OF,
) -> list[dict[str, str]]:
    """Forecaster prompt (interview template + research brief + P0 anchor)."""
    title = _text_or_empty(question.get("title"))
    background = _text_or_empty(question.get("description"))
    resolution = _text_or_empty(question.get("resolution_criteria"))
    fine_print = _text_or_empty(question.get("fine_print"))
    fine_print_line = f"Fine print: {fine_print}" if fine_print else "Fine print: (none)"
    today = str(as_of)[:10]
    time_left = _time_left_text(question, as_of)
    brief = _text_or_empty(research_brief) or "No research brief was provided."
    p0_block = ""
    if p0 is not None:
        reason = _text_or_empty(p0_reason)
        p0_block = (
            "Blind reference-class base rate (from a forecaster who saw no news): "
            f"P0 = {round(float(p0) * 100.0, 1)}%"
            + (f" - {reason}" if reason else "")
            + "\n\n"
        )
    user = (
        "You are a professional forecaster interviewing for a job.\n"
        f"Your interview question is: {title}\n\n"
        f"Question background: {background}\n"
        f"Resolution criteria (these criteria have NOT yet been satisfied): {resolution}\n"
        f"{fine_print_line}\n\n"
        f"Today is {today}. Time left until resolution: {time_left}.\n\n"
        f"Your research assistant says: {brief}\n\n"
        f"{p0_block}"
        "Before answering write:\n"
        "(a) time left; (b) the status quo if nothing changed; (c) a No scenario; "
        "(d) a Yes scenario;\n"
        "(e) whether the evidence justifies moving away from the status quo or the base rate, "
        "and by how much in log-odds. Watch out for double-counting the same news item; good "
        "forecasters put extra weight on the status quo because the world changes slowly.\n\n"
        f"{_format_instructions(question)}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_FORECASTER},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Fixture loading (dry-run) and question helpers
# ---------------------------------------------------------------------------


def load_fixture(path: str) -> dict[str, Any]:
    """Load the mock Metaculus /api/posts/ JSON fixture.

    Returns ``{"questions": [normalized...], "meta": {...}, "mock_research": {qid: str}}``.
    Questions are normalized with ``adapters.flatten_post_questions``, the same
    code path used for live posts.
    """
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, Mapping):
        raise ValueError(f"fixture must be a JSON object: {path}")
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError(f"fixture must contain a 'results' list (Metaculus /api/posts/ shape): {path}")

    questions: list[dict[str, Any]] = []
    mock_research: dict[Any, str] = {}
    for post in results:
        if not isinstance(post, Mapping):
            continue
        raw_brief = post.get("mock_research")
        for question in ad.flatten_post_questions(post):
            questions.append(question)
            if isinstance(raw_brief, str) and raw_brief.strip():
                mock_research[question.get("id")] = raw_brief.strip()

    limit_val = payload.get("mock_limit_remaining_usd")
    if limit_val is not None:
        if (
            isinstance(limit_val, bool)
            or not isinstance(limit_val, (int, float))
            or not math.isfinite(float(limit_val))
        ):
            raise ValueError(f"mock_limit_remaining_usd must be a finite number or null, got {limit_val!r}")
    as_of = payload.get("mock_as_of")
    if as_of is not None and not isinstance(as_of, str):
        raise ValueError(f"mock_as_of must be a string or null, got {as_of!r}")

    meta = {
        "as_of": as_of,
        "limit_remaining_usd": None if limit_val is None else float(limit_val),
        "description": payload.get("description") if isinstance(payload.get("description"), str) else None,
        "count": payload.get("count"),
    }
    return {"questions": questions, "meta": meta, "mock_research": mock_research}


def _resolve_as_of(meta: Mapping[str, Any], questions: Sequence[Mapping[str, Any]]) -> str:
    as_of = meta.get("as_of")
    if isinstance(as_of, str) and len(as_of.strip()) >= 10:
        return as_of.strip()[:10]
    for question in questions:
        dt = _parse_iso_date(question.get("open_time"))
        if dt is not None:
            return dt.date().isoformat()
    return DEFAULT_AS_OF


def _research_query(question: Mapping[str, Any], max_chars: int = RESEARCH_QUERY_MAX_CHARS) -> str:
    parts = [
        _text_or_empty(question.get("title")),
        _text_or_empty(question.get("resolution_criteria")),
        _text_or_empty(question.get("description")),
    ]
    text = " ".join(part for part in parts if part).strip()
    if not text:
        text = f"question {question.get('id')}"
    return text[:max_chars]


def _utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


# ---------------------------------------------------------------------------
# Live guard: explicit env flag + required secrets + no paid provider keys
# ---------------------------------------------------------------------------


def _forbidden_env_names(env: Mapping[str, Any]) -> list[str]:
    """Paid-provider key names that must never be present for a live run.

    Same rule as ``budget_gate.audit_env_vars`` for paid provider keys (the
    forbidden list plus any non-allowed ``*_API_KEY`` name), scoped so that
    CI-runner variables such as ACTIONS_RUNTIME_TOKEN are not false positives.
    """
    bad: list[str] = []
    for name, value in env.items():
        if value in (None, ""):
            continue
        upper = str(name).upper()
        if upper in bg.ALLOWED_SECRET_ENV_VARS:
            continue
        if upper in bg.FORBIDDEN_PAID_KEY_ENV_VARS or upper.endswith("_API_KEY"):
            bad.append(str(name))
    return sorted(set(bad))


def check_live_guard(env: Mapping[str, Any] | None) -> list[str]:
    """Return a list of problems that block ``--live`` (empty list = allowed)."""
    env = {} if env is None else env
    problems: list[str] = []
    flag = env.get(LIVE_ENV_FLAG)
    if flag != "1":
        problems.append(
            f"{LIVE_ENV_FLAG}=1 is required for --live (got {flag!r}); "
            "run without --live for the offline dry run"
        )
    for name in REQUIRED_LIVE_SECRETS:
        value = env.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"missing required secret: {name}")
    asknews_parts = []
    for name in ASKNEWS_SECRETS:
        value = env.get(name)
        asknews_parts.append(isinstance(value, str) and bool(value.strip()))
    if any(asknews_parts) and not all(asknews_parts):
        problems.append(
            "ASKNEWS_CLIENT_ID and ASKNEWS_SECRET must be set together (or leave both unset to skip research)"
        )
    forbidden = _forbidden_env_names(env)
    if forbidden:
        problems.append("forbidden credential-like environment variables present: " + ", ".join(forbidden))
    return problems


# ---------------------------------------------------------------------------
# Completion helper (single place that talks to OpenRouter)
# ---------------------------------------------------------------------------


def _monotonic() -> float:
    """Monotonic seconds; tests patch this to drive the P-7 run budget."""
    return time.monotonic()


def _format_completion_log(
    model: str,
    kind: str,
    elapsed_s: float,
    finish_reason: Any,
    error_text: str,
) -> str:
    """P-6: one ASCII line per completion (model, elapsed, finish_reason, error)."""
    err = " ".join(str(error_text or "none").split())[:300]
    reason = "none" if finish_reason is None else " ".join(str(finish_reason).split())[:60]
    return (
        f"[futureeval-bot] complete model={model} kind={kind} "
        f"elapsed_s={elapsed_s:.1f} finish_reason={reason} error={err}"
    )


def _complete(
    openrouter: ad.OpenRouterAdapter,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    gate: bg.BudgetGate,
    kind: str,
    question: Mapping[str, Any],
    dry_llm: DryRunLLM,
    sample: int = 0,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int | None = DEFAULT_MAX_TOKENS,
    reasoning_max_tokens: int | None = DEFAULT_REASONING_MAX_TOKENS,
    call_tracker: "DailyCallTracker | None" = None,
) -> dict[str, Any]:
    """Run one chat completion through the adapter; dry-run substitutes content.

    ``call_tracker`` enforces the daily OpenRouter call cap: the counter is
    incremented (and persisted) before the request leaves the process.

    P-5: live empty content with finish_reason == "length" raises
    :class:`EmptyLengthCompletionError` (a hard failure for the breaker).
    P-8: for models in :data:`REASONING_CAP_MODELS`, the request carries
    ``reasoning: {"max_tokens": reasoning_max_tokens}`` so hidden reasoning
    cannot spend the whole max_tokens budget (OpenRouter would then return
    finish_reason=length with message.content=null; the adapter maps that null
    to empty text and P-5 classifies it).
    P-6: every completion prints one line with model, elapsed_s, finish_reason
    and error, flushed immediately, so a cancelled job still leaves the trail.
    """
    reasoning_body: dict[str, Any] | None = None
    if reasoning_max_tokens is not None:
        if (
            isinstance(reasoning_max_tokens, bool)
            or not isinstance(reasoning_max_tokens, int)
            or reasoning_max_tokens < 1
        ):
            raise ValueError(
                f"reasoning_max_tokens must be a positive integer, got {reasoning_max_tokens!r}"
            )
        if model in REASONING_CAP_MODELS:
            reasoning_body = {"reasoning": {"max_tokens": reasoning_max_tokens}}
    if call_tracker is not None:
        call_tracker.consume(1)
    started = _monotonic()
    finish_reason: Any = None
    error_text = "none"
    try:
        response = openrouter.chat_completion(
            model,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=reasoning_body,
            gate=gate,
            kind=kind,
            est_usd=0.0,
        )
        if openrouter.dry_run:
            content = dry_llm.respond(kind=kind, question=question, model=model, sample=sample)
            result = {
                "content": content,
                "dry_run": True,
                "model": model,
                "usd": 0.0,
                "usage": {},
                "finish_reason": None,
            }
        else:
            content = response.get("content", "")
            result = {
                "content": content,
                "dry_run": False,
                "model": response.get("model", model),
                "usd": float(response.get("cost_usd", 0.0) or 0.0),
                "usage": response.get("usage", {}) or {},
                "finish_reason": response.get("finish_reason"),
            }
        finish_reason = result.get("finish_reason")
        if _is_empty_length_completion(content, finish_reason):
            raise EmptyLengthCompletionError(
                f"model {model} returned empty content with finish_reason=length "
                f"(max_tokens={max_tokens} exhausted by hidden reasoning)",
                model=model,
                finish_reason=finish_reason,
                max_tokens=max_tokens,
            )
        return result
    except BaseException as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        if finish_reason is None:
            finish_reason = getattr(exc, "finish_reason", None)
        raise
    finally:
        elapsed = _monotonic() - started
        print(
            _format_completion_log(model, kind, elapsed, finish_reason, error_text),
            flush=True,
        )


# ---------------------------------------------------------------------------
# Aggregation -> guardrail -> validated payload
# ---------------------------------------------------------------------------


def _aggregate_guard_payload(
    record: dict[str, Any],
    question: Mapping[str, Any],
    parsed_forecasts: Sequence[Any],
    *,
    p0: float | None,
    cal_750: "cal750.Calibration750Config | None" = None,
    binary_method: str = DEFAULT_BINARY_AGGREGATE,
    numeric_method: str = DEFAULT_NUMERIC_AGGREGATE,
) -> tuple[dict[str, Any], Any]:
    """Aggregate the ensemble, apply guardrails, return (payload entry, guarded value).

    When ``cal_750`` is enabled (binary only), the guarded probability is the
    ``evidence`` input to the optional 750 calibration layer (ridge blend with
    the blind base rate ``p0`` -> bounded Platt -> extremal cap). The baseline
    guardrail value stays in ``record["guardrail"]["final"]`` and the 750
    audit (including the calibrated ``final``) goes to ``record["calibration_750"]``.
    If ``p0`` is missing the layer is skipped and the guardrail value is kept.
    """
    qtype = question.get("type")
    qid = question.get("id")
    n = len(parsed_forecasts)

    if qtype == "binary":
        predictions = [float(p) for p in parsed_forecasts]
        method = binary_method if binary_method in BINARY_AGGREGATE_METHODS else "linear"
        if method == "trimmed_log":
            agg_val = aggregate.trimmed_log_pool(predictions)[0]
        elif method == "adaptive":
            agg_val = aggregate.adaptive_binary_pool(predictions)[0]
        else:
            agg_val = aggregate.aggregate_binary(predictions, method=method)
        guarded, audit = gr.guard_binary(agg_val, p0=p0)
        record["aggregate"] = {
            "method": method,
            "n": n,
            "value": agg_val,
            "candidates": aggregate.binary_candidates(predictions),
        }
        record["guardrail"] = audit
        final_p = float(guarded)
        if cal_750 is not None and cal_750.enabled:
            if p0 is None:
                record["calibration_750"] = {
                    "layer": cal750.LAYER_NAME,
                    "enabled": True,
                    "applied": False,
                    "reason": "base_rate_missing",
                    "evidence": final_p,
                    "cap": cal_750.cap,
                    "final": final_p,
                }
            else:
                calibrated, cal_audit = cal750.calibrate_750(
                    final_p, p0, cap=cal_750.cap, use_platt=cal_750.use_platt
                )
                cal_audit["enabled"] = True
                cal_audit["applied"] = True
                cal_audit["baseline_guardrail_final"] = final_p
                record["calibration_750"] = cal_audit
                final_p = float(calibrated)
        entry = {"question": qid, "probability_yes": float(final_p)}
        return entry, float(final_p)

    if qtype == "multiple_choice":
        options = [str(o) for o in (question.get("options") or [])]
        vectors = [[float(forecast[option]) for option in options] for forecast in parsed_forecasts]
        agg_vec = aggregate.aggregate_mc(vectors, method="linear")
        guarded_vec, audit = gr.guard_mc(agg_vec)
        record["aggregate"] = {
            "method": "linear",
            "n": n,
            "value": {option: float(val) for option, val in zip(options, agg_vec)},
        }
        record["guardrail"] = audit
        dist = {option: float(val) for option, val in zip(options, guarded_vec)}
        entry = {"question": qid, "probability_yes_per_category": dist}
        return entry, dist

    if qtype == "discrete":
        # Scaled discrete question: finite numeric scale submitted as a
        # continuous_cdf of length inbound_outcome_count + 1 (same percentile ->
        # CDF pipeline as numeric, with the discrete grid and step limits).
        lower = float(question["range_min"])
        upper = float(question["range_max"])
        count = int(question["inbound_outcome_count"])
        grid = _question_cdf_grid(question)
        nmin = question.get("nominal_min")
        nmax = question.get("nominal_max")
        nominal_min = (
            float(nmin) if isinstance(nmin, (int, float)) and not isinstance(nmin, bool) else None
        )
        nominal_max = (
            float(nmax) if isinstance(nmax, (int, float)) and not isinstance(nmax, bool) else None
        )
        open_lower = bool(question.get("open_lower_bound", True))
        open_upper = bool(question.get("open_upper_bound", True))
        dist_list = list(parsed_forecasts)
        agg_method = "mean"
        trim_audit = None
        if numeric_method == "robust_mean" and len(dist_list) >= 3:
            agg_method = "robust_mean"
            kept, _dropped, trim_audit = aggregate.trim_numeric_outliers(dist_list)
            kept_rows = [dist_list[i] for i in kept]
        else:
            kept_rows = dist_list
        agg_res = aggregate.aggregate_numeric(
            kept_rows, lower, upper, n_bins=count, method="mean", grid=grid
        )
        guarded = gr.guard_discrete_cdf(
            agg_res["percentiles"],
            lower=lower,
            upper=upper,
            inbound_outcome_count=count,
            nominal_min=nominal_min,
            nominal_max=nominal_max,
            open_lower_bound=open_lower,
            open_upper_bound=open_upper,
            grid=grid,
        )
        cap = gr.discrete_max_step(count)
        cdf = ad.conform_cdf_to_bounds(
            guarded["cdf"],
            open_lower_bound=open_lower,
            open_upper_bound=open_upper,
            max_step=cap,
            expected_points=count + 1,
        )
        audit = dict(guarded["audit"])
        if trim_audit is not None:
            audit["trim"] = trim_audit
        record["aggregate"] = {
            "method": agg_method,
            "n": n,
            "outcome_count": count,
            "percentiles": [[float(p), float(v)] for p, v in agg_res["percentiles"]],
        }
        record["guardrail"] = audit
        entry = {"question": qid, "continuous_cdf": [float(v) for v in cdf]}
        return entry, entry["continuous_cdf"]

    if qtype == "numeric":
        lower = float(question["range_min"])
        upper = float(question["range_max"])
        grid = _question_cdf_grid(question)
        if numeric_method == "robust_mean":
            dist_res = aggregate.robust_numeric_pool(
                parsed_forecasts, lower, upper, method="mean", grid=grid
            )
            agg_meta = {
                "method": "robust_mean",
                "n": n,
                "percentiles": [[float(p), float(v)] for p, v in dist_res["percentiles"]],
                "trim": dist_res["audit"]["trim"],
            }
        else:
            agg_res = aggregate.aggregate_numeric(
                parsed_forecasts, lower, upper, method="mean", grid=grid
            )
            dist_res = gr.guard_numeric(
                agg_res["percentiles"], lower, upper, grid=grid
            )
            agg_meta = {
                "method": "mean",
                "n": n,
                "percentiles": [[float(p), float(v)] for p, v in agg_res["percentiles"]],
            }
        cdf = ad.conform_cdf_to_bounds(
            dist_res["cdf"],
            open_lower_bound=bool(question.get("open_lower_bound", True)),
            open_upper_bound=bool(question.get("open_upper_bound", True)),
        )
        record["aggregate"] = agg_meta
        record["guardrail"] = dist_res["audit"]
        entry = {"question": qid, "continuous_cdf": [float(v) for v in cdf]}
        return entry, entry["continuous_cdf"]

    raise ValueError(f"unsupported question type for aggregation: {qtype!r}")


# ---------------------------------------------------------------------------
# Private comment and JSONL record helpers
# ---------------------------------------------------------------------------


def _forecast_summary_text(qtype: Any, forecast: Any) -> str:
    if qtype == "binary":
        return f"{float(forecast):.4f}"
    if qtype == "multiple_choice":
        return ", ".join(f"{k}={float(v):.4f}" for k, v in forecast.items())
    if qtype in ("numeric", "discrete"):
        return ", ".join(f"P{int(p)}={float(v):g}" for p, v in forecast)
    return str(forecast)


def build_comment(record: Mapping[str, Any], question: Mapping[str, Any]) -> str:
    """Private comment text: model forecasts, aggregation, guardrail audit, budget."""
    qtype = question.get("type")
    lines = ["[futureeval-2027-bot] Forecast summary (private)"]
    lines.append(f"Question: {question.get('title')}")
    if record.get("p0") is not None:
        lines.append(f"Blind base rate P0: {float(record['p0']):.4f}")
    for model_entry in record.get("models", []):
        if model_entry.get("ok"):
            lines.append(
                f"- {model_entry['name']}: {_forecast_summary_text(qtype, model_entry['forecast'])}"
            )
    agg_rec = record.get("aggregate") or {}
    if qtype in ("numeric", "discrete"):
        agg_text = str(agg_rec.get("percentiles"))
    else:
        agg_text = _forecast_summary_text(qtype, agg_rec.get("value"))
    lines.append(f"Aggregate: method={agg_rec.get('method')} n={agg_rec.get('n')} value={agg_text}")
    audit = record.get("guardrail") or {}
    if qtype == "binary":
        keys = ("lambda", "after_shrink", "base_rate_cap", "final")
    elif qtype in ("numeric", "discrete"):
        keys = ("w", "max_step_after", "standardized", "final")
    else:
        keys = ("eps", "floor", "hi", "uniformized", "final")
    small = {key: audit.get(key) for key in keys if key in audit}
    lines.append("Guardrail audit: " + json.dumps(small, sort_keys=True, default=str))
    cal = record.get("calibration_750")
    if qtype == "binary" and isinstance(cal, Mapping):
        if cal.get("applied"):
            platt = cal.get("platt") or {}
            lines.append(
                "750 calibration: evidence={ev:.4f} base_rate={br:.4f} blended={bl:.4f} "
                "platt=(a={a}, b={b}) after_platt={ap:.4f} cap={cap} final={fin:.4f}".format(
                    ev=float(cal.get("evidence", 0.0)),
                    br=float(cal.get("base_rate", 0.0)),
                    bl=float(cal.get("blended", 0.0)),
                    a=platt.get("a"),
                    b=platt.get("b"),
                    ap=float(cal.get("after_platt", 0.0)),
                    cap=cal.get("cap"),
                    fin=float(cal.get("final", 0.0)),
                )
            )
        else:
            lines.append(
                "750 calibration: skipped (reason={reason})".format(reason=cal.get("reason"))
            )
    budget = record.get("budget") or {}
    lines.append(
        f"Budget: tier={budget.get('tier')} limit_remaining={budget.get('limit_remaining')} "
        f"spent_usd={budget.get('spent_usd')}"
    )
    return "\n".join(lines)[:COMMENT_MAX_CHARS]


def _new_record(
    run_id: str, question: Mapping[str, Any], *, dry_run: bool, as_of: str
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "question_id": question.get("id"),
        "post_id": question.get("post_id"),
        "type": question.get("type"),
        "title": question.get("title"),
        "dry_run": bool(dry_run),
        "as_of": as_of,
        "tier": None,
        "p0": None,
        "base_rate": None,
        "research": {
            "attempted": False,
            "skipped_reason": None,
            "credits_cost": 0,
            "brief_chars": 0,
            "source": None,
        },
        "models": [],
        "aggregate": None,
        "guardrail": None,
        "calibration_750": None,
        "payload": None,
        "validation": {"ok": False, "reasons": []},
        "submitted": False,
        "submit_http": None,
        "submit_status": None,
        "submit_uncertain": False,
        "skipped": False,
        "skip_reason": None,
        "daily_call_cap_reached": False,
        "error": None,
        "state_write_error": None,
        "budget": None,
    }


# ---------------------------------------------------------------------------
# Per-question pipeline
# ---------------------------------------------------------------------------


def process_question(
    question: Mapping[str, Any],
    *,
    run_id: str,
    dry_run: bool,
    as_of: str,
    research_hint: str | None,
    gate: bg.BudgetGate,
    metaculus: ad.MetaculusAdapter,
    openrouter: ad.OpenRouterAdapter,
    asknews: ad.AskNewsAdapter,
    dry_llm: DryRunLLM,
    model_roster: Sequence[str] = DEFAULT_FORECASTER_MODELS,
    state_store: ss.SubmissionStateStore | None = None,
    fallback_models: Sequence[str] = FALLBACK_FORECASTER_MODELS,
    max_fallbacks: int = DEFAULT_MAX_FALLBACKS,
    call_tracker: "DailyCallTracker | None" = None,
    breaker: "ModelCircuitBreaker | None" = None,
    cal_750: "cal750.Calibration750Config | None" = None,
    binary_method: str = DEFAULT_BINARY_AGGREGATE,
    numeric_method: str = DEFAULT_NUMERIC_AGGREGATE,
) -> dict[str, Any]:
    """Run one question through the pipeline and return its JSONL record."""
    record = _new_record(run_id, question, dry_run=dry_run, as_of=as_of)
    # One forecast per question: the live pipeline passes a state_store; a
    # question_id already recorded as submitted is skipped before any call.
    if state_store is not None and state_store.is_submitted(question.get("id")):
        record["skipped"] = True
        record["skip_reason"] = "already_submitted"
        record["budget"] = gate.snapshot()
        return record
    # An uncertain submit (timeout/5xx after the POST was sent) must not be
    # repeated automatically: a human has to check the question on Metaculus.
    if state_store is not None and state_store.is_uncertain(question.get("id")):
        record["skipped"] = True
        record["skip_reason"] = "submit_uncertain_manual_review"
        record["submit_uncertain"] = True
        record["budget"] = gate.snapshot()
        return record
    # F8: stop before any research/model call once the daily cap is exhausted.
    if call_tracker is not None and call_tracker.remaining <= 0:
        record["skipped"] = True
        record["skip_reason"] = "daily_call_cap_reached"
        record["daily_call_cap_reached"] = True
        record["error"] = (
            "DailyCallCapError: daily OpenRouter call cap reached "
            f"({call_tracker.used}/{call_tracker.cap})"
        )
        record["budget"] = gate.snapshot()
        return record
    try:
        _fill_question_record(
            record,
            question,
            dry_run=dry_run,
            as_of=as_of,
            research_hint=research_hint,
            gate=gate,
            metaculus=metaculus,
            openrouter=openrouter,
            asknews=asknews,
            dry_llm=dry_llm,
            model_roster=model_roster,
            state_store=state_store,
            fallback_models=fallback_models,
            max_fallbacks=max_fallbacks,
            call_tracker=call_tracker,
            breaker=breaker,
            cal_750=cal_750,
            binary_method=binary_method,
            numeric_method=numeric_method,
        )
    except DailyCallCapError as exc:
        record["skipped"] = True
        record["skip_reason"] = "daily_call_cap_reached"
        record["daily_call_cap_reached"] = True
        record["error"] = f"{type(exc).__name__}: {exc}"
        if record.get("budget") is None:
            record["budget"] = gate.snapshot()
    except Exception as exc:  # question-level isolation: log and move on
        record["skipped"] = True
        record["error"] = f"{type(exc).__name__}: {exc}"
        if record.get("budget") is None:
            record["budget"] = gate.snapshot()
    return record


def _fill_question_record(
    record: dict[str, Any],
    question: Mapping[str, Any],
    *,
    dry_run: bool,
    as_of: str,
    research_hint: str | None,
    gate: bg.BudgetGate,
    metaculus: ad.MetaculusAdapter,
    openrouter: ad.OpenRouterAdapter,
    asknews: ad.AskNewsAdapter,
    dry_llm: DryRunLLM,
    model_roster: Sequence[str],
    state_store: ss.SubmissionStateStore | None = None,
    fallback_models: Sequence[str] = FALLBACK_FORECASTER_MODELS,
    max_fallbacks: int = DEFAULT_MAX_FALLBACKS,
    call_tracker: "DailyCallTracker | None" = None,
    breaker: "ModelCircuitBreaker | None" = None,
    cal_750: "cal750.Calibration750Config | None" = None,
    binary_method: str = DEFAULT_BINARY_AGGREGATE,
    numeric_method: str = DEFAULT_NUMERIC_AGGREGATE,
) -> None:
    if breaker is None:
        breaker = ModelCircuitBreaker()
    ok_q, q_reasons = ad.validate_question_payload(question, require_open=True)
    if not ok_q:
        record["skipped"] = True
        record["error"] = "invalid question payload: " + "; ".join(q_reasons)
        record["tier"] = gate.tier
        record["budget"] = gate.snapshot()
        return

    # A log-scaled question (zero_point non-null) is only supported through its
    # continuous_range grid; skip it cleanly rather than score on a linear grid.
    if question.get("type") in ("numeric", "discrete") and ad.is_log_scaled_question(question):
        _grid, grid_reasons = ad.log_scale_grid(question)
        if _grid is None:
            record["skipped"] = True
            record["skip_reason"] = "log_scale_grid_invalid"
            record["error"] = "log-scaled question skipped: " + "; ".join(grid_reasons)
            record["tier"] = gate.tier
            record["budget"] = gate.snapshot()
            return

    plan = gate.begin_question()
    record["tier"] = plan.tier
    qtype = question.get("type")
    qid = question.get("id")

    # ---- research step: AskNews within the tier plan's permission ----
    brief = ""
    research = record["research"]
    if not plan.allow_research:
        research["skipped_reason"] = f"tier {plan.tier} disables research"
    else:
        query = _research_query(question)
        try:
            res = asknews.news_search(
                query,
                n_articles=RESEARCH_ARTICLES,
                hours_back=RESEARCH_HOURS_BACK,
                gate=gate,
            )
        except (bg.BudgetGateError, ad.AdapterError) as exc:
            research["skipped_reason"] = f"research unavailable: {exc}"
        else:
            research["attempted"] = True
            research["credits_cost"] = int(res.get("credits_cost") or 0)
            if dry_run:
                if isinstance(research_hint, str) and research_hint.strip():
                    brief = research_hint.strip()
                    research["source"] = "fixture_mock_research"
                else:
                    brief = (
                        f"Dry-run placeholder brief for question {qid}: "
                        "no live AskNews snippets were fetched."
                    )
                    research["source"] = "dry_run_placeholder"
            else:
                brief = _text_or_empty(res.get("as_string"))
                research["source"] = "asknews"
    brief = brief[:RESEARCH_BRIEF_MAX_CHARS]
    research["brief_chars"] = len(brief)
    record["research"] = research

    # ---- blind base-rate step: binary only, feeds the guardrail anchor ----
    p0: float | None = None
    p0_reason = ""
    if qtype == "binary":
        base_primary = model_roster[0]
        base_candidates = breaker.available(
            _model_candidates(base_primary, model_roster, fallback_models, max_fallbacks)
        )
        br_entry: dict[str, Any] = {
            "model": base_primary,
            "primary_model": base_primary,
            "ok": False,
            "p0": None,
            "reference_class": None,
            "finish_reason": None,
            "fallback_used": False,
            "attempts": [],
            "error": None,
        }
        br_messages = build_base_rate_messages(question)
        last_br_error = None
        for attempt_idx, candidate in enumerate(base_candidates):
            br_attempt: dict[str, Any] = {
                "model": candidate,
                "ok": False,
                "error": None,
                "finish_reason": None,
            }
            try:
                br_resp = _complete(
                    openrouter,
                    candidate,
                    br_messages,
                    gate=gate,
                    kind="base_rate",
                    question=question,
                    dry_llm=dry_llm,
                    call_tracker=call_tracker,
                )
                br_attempt["finish_reason"] = br_resp.get("finish_reason")
                parsed_br = parse_base_rate_response(br_resp["content"])
            except (ResponseParseError, ad.AdapterError, bg.BudgetGateError) as exc:
                last_br_error = str(exc)
                br_attempt["error"] = last_br_error
                if isinstance(exc, EmptyLengthCompletionError):
                    br_attempt["finish_reason"] = exc.finish_reason
                elif getattr(exc, "finish_reason", None) is not None:
                    # P-8: AdapterResponseError carries finish_reason now
                    br_attempt["finish_reason"] = exc.finish_reason
                br_entry["attempts"].append(br_attempt)
                # P-5: record_failure opens the breaker for hard failures only
                # (HTTP 400/404/429, or empty content with finish_reason=length).
                breaker.record_failure(candidate, exc)
                continue
            p0 = parsed_br["p0"]
            p0_reason = parsed_br.get("reference_class") or ""
            br_entry["ok"] = True
            br_entry["p0"] = p0
            br_entry["reference_class"] = parsed_br.get("reference_class")
            br_entry["model"] = candidate
            br_entry["finish_reason"] = br_attempt["finish_reason"]
            br_entry["fallback_used"] = attempt_idx > 0
            br_attempt["ok"] = True
            br_entry["attempts"].append(br_attempt)
            break
        else:
            br_entry["error"] = last_br_error or "base-rate call failed"
        record["base_rate"] = br_entry
        record["p0"] = p0

    # ---- 3-forecaster ensemble: the tier plan decides how many run ----
    # F6: each slot tries its primary model first, then the ':free' fallback
    # roster in order (up to max_fallbacks) when the primary call fails or its
    # answer cannot be parsed (404/429/timeout/empty content).
    n_models = max(1, min(int(plan.n_models), len(model_roster)))
    min_required = max(1, (n_models + 1) // 2)
    parsed_forecasts: list[Any] = []
    for idx in range(n_models):
        remaining_slots = n_models - idx - 1
        primary_model = model_roster[idx]
        # F9 circuit breaker: models that failed hard earlier in this run are
        # skipped so no daily calls are spent on them again.
        candidates = breaker.available(
            _model_candidates(primary_model, model_roster, fallback_models, max_fallbacks)
        )
        m_entry: dict[str, Any] = {
            "name": primary_model,
            "primary_model": primary_model,
            "sample": 0,
            "ok": False,
            "forecast": None,
            "usd": 0.0,
            "dry_run": bool(dry_run),
            "raw_excerpt": None,
            "finish_reason": None,
            "fallback_used": False,
            "attempts": [],
            "error": None,
        }
        messages = build_forecast_messages(
            question,
            research_brief=brief,
            p0=p0,
            p0_reason=p0_reason,
            as_of=as_of,
        )
        last_model_error = None
        for attempt_idx, candidate in enumerate(candidates):
            model_attempt: dict[str, Any] = {
                "model": candidate,
                "ok": False,
                "error": None,
                "finish_reason": None,
            }
            try:
                resp = _complete(
                    openrouter,
                    candidate,
                    messages,
                    gate=gate,
                    kind="prediction",
                    question=question,
                    dry_llm=dry_llm,
                    sample=0,
                    call_tracker=call_tracker,
                )
                model_attempt["finish_reason"] = resp.get("finish_reason")
                content = resp.get("content", "")
                forecast = parse_forecast_response(question, content)
            except (ResponseParseError, ad.AdapterError, bg.BudgetGateError) as exc:
                last_model_error = str(exc)
                model_attempt["error"] = last_model_error
                if isinstance(exc, EmptyLengthCompletionError):
                    model_attempt["finish_reason"] = exc.finish_reason
                elif getattr(exc, "finish_reason", None) is not None:
                    # P-8: AdapterResponseError carries finish_reason now
                    model_attempt["finish_reason"] = exc.finish_reason
                m_entry["attempts"].append(model_attempt)
                # P-5: record_failure opens the breaker for hard failures only
                # (HTTP 400/404/429, or empty content with finish_reason=length).
                breaker.record_failure(candidate, exc)
                continue
            m_entry["name"] = candidate
            m_entry["raw_excerpt"] = str(content)[:RAW_EXCERPT_CHARS]
            m_entry["usd"] = float(resp.get("usd", 0.0))
            m_entry["finish_reason"] = model_attempt["finish_reason"]
            m_entry["fallback_used"] = candidate != primary_model
            m_entry["ok"] = True
            m_entry["forecast"] = forecast
            m_entry["error"] = None
            model_attempt["ok"] = True
            m_entry["attempts"].append(model_attempt)
            parsed_forecasts.append(forecast)
            break
        else:
            m_entry["error"] = last_model_error or "model call failed"
        record["models"].append(m_entry)
        # F9 fail-fast: once the remaining slots can no longer reach the
        # minimum number of valid forecasts, stop spending calls on this question.
        if len(parsed_forecasts) + remaining_slots < min_required:
            break

    if len(parsed_forecasts) < min_required:
        record["skipped"] = True
        record["error"] = (
            f"insufficient valid model forecasts: {len(parsed_forecasts)}/{n_models} "
            f"(need {min_required})"
        )
        record["budget"] = gate.snapshot()
        return

    # ---- aggregate -> guardrails -> Metaculus payload validation ----
    # adapters.validate_forecast_payload is the Metaculus adapter schema
    # validator (MetaculusAdapter.submit_forecast runs the same check).
    entry, guarded_value = _aggregate_guard_payload(
        record,
        question,
        parsed_forecasts,
        p0=p0,
        cal_750=cal_750,
        binary_method=binary_method,
        numeric_method=numeric_method,
    )
    ok_payload, reasons = ad.validate_forecast_payload(entry, question)
    record["validation"] = {"ok": bool(ok_payload), "reasons": list(reasons)}
    record["payload"] = entry
    if not ok_payload:
        record["skipped"] = True
        record["error"] = "forecast payload validation failed: " + "; ".join(reasons)
        record["budget"] = gate.snapshot()
        return

    # ---- submission: live only; dry-run NEVER posts a forecast ----
    if dry_run:
        record["submitted"] = False
        record["submit_http"] = None
        record["budget"] = gate.snapshot()
        return

    comment = build_comment(record, question)
    try:
        submit_res = metaculus.submit_forecast(
            question,
            guarded_value,
            comment=comment,
            include_forecast_in_comment=True,
            conform_bounds=False,
        )
    except (ad.AdapterError, ValueError) as exc:
        record["submitted"] = False
        submit_outcome = classify_submit_failure(exc)
        record["submit_status"] = submit_outcome
        record["submit_uncertain"] = submit_outcome == "uncertain"
        if submit_outcome == "uncertain":
            record["error"] = (
                "submit uncertain (manual review required; not auto-retried): "
                f"{exc}"
            )
        else:
            record["error"] = f"submit failed: {exc}"
        if state_store is not None:
            try:
                if submit_outcome == "uncertain":
                    state_store.mark_uncertain(
                        qid,
                        run_id=record.get("run_id"),
                        error=record["error"],
                        post_id=question.get("post_id"),
                        title=question.get("title"),
                    )
                else:
                    state_store.mark_failed(
                        qid,
                        run_id=record.get("run_id"),
                        error=record["error"],
                        post_id=question.get("post_id"),
                        title=question.get("title"),
                    )
            except (ss.StateStoreError, OSError, ValueError) as state_exc:
                record["state_write_error"] = f"{type(state_exc).__name__}: {state_exc}"
    else:
        record["submitted"] = True
        record["submit_status"] = "submitted"
        record["submit_http"] = submit_res.get("status")
        # Persist only after the API accepted the submission (HTTP 2xx is
        # enforced by MetaculusAdapter.submit_forecast; anything else raises).
        if state_store is not None:
            try:
                state_store.mark_submitted(
                    qid,
                    run_id=record.get("run_id"),
                    submit_http=record["submit_http"],
                    post_id=question.get("post_id"),
                    title=question.get("title"),
                )
            except (ss.StateStoreError, OSError, ValueError) as state_exc:
                record["state_write_error"] = f"{type(state_exc).__name__}: {state_exc}"
    record["budget"] = gate.snapshot()


# ---------------------------------------------------------------------------
# Pipeline runner and CLI
# ---------------------------------------------------------------------------


def _record_json_line(record: Mapping[str, Any]) -> str:
    """One deterministic JSONL line for a run-report record (ASCII only)."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


def run_pipeline(
    args: argparse.Namespace,
    env: Mapping[str, Any] | None = None,
    *,
    clock: Any = None,
) -> dict[str, Any]:
    """Run the dry-run (default) or live pipeline and write the JSONL report.

    Returns ``{"records": [...], "summary": {...}, "requests": {...}}`` where
    ``requests`` holds the public (redacted) dry-run request records per
    adapter. In dry-run no request leaves the process and no forecast is
    submitted; the report lines carry ``"submitted": false``.

    P-6: each question record is appended to the report and flushed as soon as
    the question finishes, so a cancelled/timed-out job still leaves its JSONL.
    P-7: after the run wall-clock budget (``--run-budget-seconds``, default 25
    minutes) no new question is started; remaining questions become skipped
    records (``skip_reason "run_budget_exhausted"``) and the run exits normally.
    ``clock`` is an optional monotonic-seconds callable for tests.
    """
    env_map = {} if env is None else dict(env)
    dry_run = not bool(getattr(args, "live", False))
    # P-7: the run wall-clock budget is measured from pipeline entry (listing
    # and key-limit calls included) up to the question loop.
    active_clock = _monotonic if clock is None else clock
    run_started = active_clock()

    max_questions = getattr(args, "max_questions", None)
    if max_questions is not None:
        if isinstance(max_questions, bool) or not isinstance(max_questions, int) or max_questions < 1:
            raise ValueError(f"max_questions must be a positive integer, got {max_questions!r}")

    out_path = getattr(args, "out", None) or DEFAULT_OUT_PATH
    raw_tournament = getattr(args, "tournament", None)
    if not isinstance(raw_tournament, str) or not raw_tournament.strip():
        raw_tournament = env_map.get("METACULUS_TOURNAMENT_SLUG")
    if not isinstance(raw_tournament, str) or not raw_tournament.strip():
        raw_tournament = DEFAULT_TOURNAMENT_SLUG
    tournament = (
        raw_tournament.strip()
        if isinstance(raw_tournament, str) and raw_tournament.strip()
        else None
    )
    tournaments = [tournament] if tournament else None

    daily_call_cap = getattr(args, "daily_call_cap", DEFAULT_DAILY_CALL_CAP)
    if daily_call_cap is None:
        daily_call_cap = DEFAULT_DAILY_CALL_CAP
    if isinstance(daily_call_cap, bool) or not isinstance(daily_call_cap, int) or daily_call_cap < 1:
        raise ValueError(f"daily_call_cap must be a positive integer, got {daily_call_cap!r}")

    # Optional 750 calibration layer (binary only). OFF unless --calibration-750
    # is passed; a cap other than the 0.02/0.05 defaults is rejected by the parser.
    cal_750_enabled = bool(getattr(args, "calibration_750", DEFAULT_CALIBRATION_750_ENABLED))
    cal_750_cap = getattr(args, "calibration_750_cap", DEFAULT_CALIBRATION_750_CAP)
    if cal_750_cap is None:
        cal_750_cap = DEFAULT_CALIBRATION_750_CAP
    cal_750 = cal750.Calibration750Config(enabled=cal_750_enabled, cap=cal_750_cap)
    binary_method = getattr(args, "binary_aggregate", DEFAULT_BINARY_AGGREGATE) or DEFAULT_BINARY_AGGREGATE
    if binary_method not in BINARY_AGGREGATE_METHODS:
        raise ValueError(f"unknown binary aggregate method: {binary_method!r}")
    numeric_method = getattr(args, "numeric_aggregate", DEFAULT_NUMERIC_AGGREGATE) or DEFAULT_NUMERIC_AGGREGATE
    if numeric_method not in NUMERIC_AGGREGATE_METHODS:
        raise ValueError(f"unknown numeric aggregate method: {numeric_method!r}")
    active_daily_call_cap: int | None = None
    call_tracker: "DailyCallTracker | None" = None

    dry_llm = DryRunLLM()

    if dry_run:
        fixture_path = getattr(args, "fixture", None) or DEFAULT_FIXTURE_PATH
        loaded = load_fixture(fixture_path)
        questions = loaded["questions"]
        meta = loaded["meta"]
        mock_research = loaded["mock_research"]

        limit_value = getattr(args, "limit_remaining_usd", None)
        if limit_value is None:
            limit_value = meta.get("limit_remaining_usd")
        gate = bg.BudgetGate(
            limit_remaining_usd=limit_value,
            question_cap_usd=QUESTION_CAP_USD,
            session_cap_usd=SESSION_CAP_USD,
        )

        metaculus = ad.MetaculusAdapter(dry_run=True)
        openrouter = ad.OpenRouterAdapter(dry_run=True, free_only=True, gate=gate)
        asknews = ad.AskNewsAdapter(dry_run=True, gate=gate)

        as_of = _resolve_as_of(meta, questions)

        # Record the listing request the live run would issue (never sent).
        metaculus.list_open_questions(
            tournaments=tournaments,
            forecast_types=list(FORECAST_TYPES),
            limit=LIST_LIMIT,
            max_pages=LIST_MAX_PAGES,
            include_descriptions=True,
        )
        # Dry-run never reads or writes the submission state file.
        state_store = None
        state_path = None
    else:
        problems = check_live_guard(env_map)
        if problems:
            raise LiveGuardError("; ".join(problems))
        # F2: never forecast on every open Metaculus post when no tournament
        # filter is configured (would submit to up to 150 unrelated posts).
        if not tournament:
            raise ValueError(
                "live run requires a tournament filter: pass --tournament <slug> "
                "or set METACULUS_TOURNAMENT_SLUG (refusing to forecast on all open posts)"
            )
        state_path = os.path.abspath(getattr(args, "state_path", None) or DEFAULT_STATE_PATH)
        state_store = ss.SubmissionStateStore(state_path)
        # F4: fail closed when the state was corrupt and no valid backup was
        # available (quarantined, empty state); an operator must explicitly
        # opt in to a reset after confirming the history is lost.
        if state_store.unrecovered_corruption and env_map.get(STATE_RESET_ENV_FLAG) != "1":
            raise ss.StateStoreError(
                "submission state was corrupt and no valid backup was available "
                f"(quarantined: {state_store.quarantined_path}); refusing the live run "
                "to avoid duplicate submissions "
                f"(set {STATE_RESET_ENV_FLAG}=1 only after manually confirming the "
                "submission history is lost)"
            )
        active_daily_call_cap = daily_call_cap
        call_tracker = DailyCallTracker(state_store, active_daily_call_cap)
        gate = bg.BudgetGate(
            limit_remaining_usd=None,
            question_cap_usd=QUESTION_CAP_USD,
            session_cap_usd=SESSION_CAP_USD,
        )
        metaculus = ad.MetaculusAdapter(token=(env_map.get("METACULUS_TOKEN") or "").strip(), dry_run=False)
        openrouter = ad.OpenRouterAdapter(
            api_key=(env_map.get("OPENROUTER_API_KEY") or "").strip(),
            dry_run=False,
            free_only=True,
            gate=gate,
        )
        asknews = ad.AskNewsAdapter(
            client_id=(env_map.get("ASKNEWS_CLIENT_ID") or "").strip() or None,
            client_secret=(env_map.get("ASKNEWS_SECRET") or "").strip() or None,
            dry_run=False,
            gate=gate,
        )
        gate.update_from_openrouter_key_payload(openrouter.fetch_key_limit())
        listing = metaculus.list_open_questions(
            tournaments=tournaments,
            forecast_types=list(FORECAST_TYPES),
            limit=LIST_LIMIT,
            max_pages=LIST_MAX_PAGES,
            include_descriptions=True,
        )
        questions = [q for q in listing.get("questions", []) if q.get("type") in SUPPORTED_TYPES]
        meta = {"as_of": _utc_today(), "limit_remaining_usd": gate.limit_remaining}
        mock_research = {}
        as_of = meta["as_of"]

    if max_questions is not None:
        questions = questions[:max_questions]

    run_id = hashlib.sha256(
        "|".join(str(q.get("id")) for q in questions).encode("utf-8")
    ).hexdigest()[:12]

    run_budget_seconds = getattr(args, "run_budget_seconds", DEFAULT_RUN_BUDGET_SECONDS)
    if run_budget_seconds is None:
        run_budget_seconds = DEFAULT_RUN_BUDGET_SECONDS
    if (
        isinstance(run_budget_seconds, bool)
        or not isinstance(run_budget_seconds, (int, float))
        or not math.isfinite(float(run_budget_seconds))
        or float(run_budget_seconds) < 0.0
    ):
        raise ValueError(
            f"run_budget_seconds must be a non-negative number, got {run_budget_seconds!r}"
        )
    active_budget: float | None = (
        float(run_budget_seconds) if float(run_budget_seconds) > 0.0 else None
    )

    records: list[dict[str, Any]] = []
    circuit_breaker = ModelCircuitBreaker()
    budget_skipped = 0
    budget_exhausted = False

    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    # P-6: append+flush each question record right after the question finishes.
    with open(out_abs, "w", encoding="utf-8", newline="\n") as fh:
        for question in questions:
            if active_budget is not None and (active_clock() - run_started) >= active_budget:
                budget_exhausted = True
                budget_skipped += 1
                record = _new_record(run_id, question, dry_run=dry_run, as_of=as_of)
                record["skipped"] = True
                record["skip_reason"] = "run_budget_exhausted"
                record["error"] = (
                    f"run wall-clock budget exceeded ({active_budget:.0f}s); "
                    "question deferred to next run"
                )
                record["budget"] = gate.snapshot()
            else:
                record = process_question(
                    question,
                    run_id=run_id,
                    dry_run=dry_run,
                    as_of=as_of,
                    research_hint=mock_research.get(question.get("id")),
                    gate=gate,
                    metaculus=metaculus,
                    openrouter=openrouter,
                    asknews=asknews,
                    dry_llm=dry_llm,
                    state_store=state_store,
                    fallback_models=FALLBACK_FORECASTER_MODELS,
                    max_fallbacks=DEFAULT_MAX_FALLBACKS,
                    call_tracker=call_tracker,
                    breaker=circuit_breaker,
                    cal_750=cal_750,
                    binary_method=binary_method,
                    numeric_method=numeric_method,
                )
            records.append(record)
            fh.write(_record_json_line(record))
            fh.flush()
    run_elapsed = active_clock() - run_started

    requests = {
        "metaculus": [r.public_dict() for r in metaculus.client.dry_run_log],
        "openrouter": [r.public_dict() for r in openrouter.client.dry_run_log],
        "asknews": [r.public_dict() for r in asknews.client.dry_run_log],
    }
    validated = sum(1 for r in records if (r.get("validation") or {}).get("ok"))
    submitted = sum(1 for r in records if r.get("submitted"))
    skipped = sum(1 for r in records if r.get("skipped"))
    already_submitted = sum(1 for r in records if r.get("skip_reason") == "already_submitted")
    uncertain_skipped = sum(
        1 for r in records if r.get("skip_reason") == "submit_uncertain_manual_review"
    )
    cap_reached = any(r.get("skip_reason") == "daily_call_cap_reached" for r in records)
    errors = sum(1 for r in records if r.get("error"))
    if state_store is not None:
        daily_used = state_store.openrouter_calls_today()
        daily_remaining = max(0, active_daily_call_cap - daily_used) if active_daily_call_cap else None
        if active_daily_call_cap is not None and daily_used >= active_daily_call_cap:
            cap_reached = True
    else:
        daily_used = 0
        daily_remaining = None
    summary = {
        "mode": "dry_run" if dry_run else "live",
        "run_id": run_id,
        "tier": gate.tier,
        "limit_remaining_usd": gate.limit_remaining,
        "questions_loaded": len(questions),
        "questions_processed": len(records),
        "validated_payloads": validated,
        "submitted": submitted,
        "skipped": skipped,
        "already_submitted_skipped": already_submitted,
        "uncertain_manual_review_skipped": uncertain_skipped,
        "errors": errors,
        "out": out_abs,
        "state_path": state_path,
        "state_warnings": list(state_store.warnings) if state_store is not None else [],
        "state_recovered_from_backup": bool(
            state_store is not None and state_store.recovered_from_backup
        ),
        "state_quarantined_path": (
            state_store.quarantined_path if state_store is not None else None
        ),
        "daily_call_cap": active_daily_call_cap,
        "daily_calls_used": daily_used,
        "daily_calls_remaining": daily_remaining,
        "daily_call_cap_reached": bool(cap_reached),
        "run_budget_seconds": active_budget,
        "run_budget_exhausted": bool(budget_exhausted),
        "run_budget_skipped_questions": budget_skipped,
        "run_elapsed_seconds": round(max(0.0, run_elapsed), 3),
        "as_of": as_of,
        "tier_changes": [dict(change) for change in gate.tier_changes],
        "request_counts": {name: len(reqs) for name, reqs in requests.items()},
        "gate_plan": asdict(gate.plan),
        "calibration_750": cal_750.to_dict(),
        "binary_aggregate": binary_method,
        "numeric_aggregate": numeric_method,
    }
    return {"records": records, "summary": summary, "requests": requests}


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {text!r}")
    return value


def _non_negative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a non-negative number, got {text!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError(f"expected a non-negative finite number, got {text!r}")
    return value


def _extremal_cap(text: str) -> float:
    """CLI cap parser: conservative 0.02 (default) or stress 0.05, any (0, 0.5)."""
    try:
        value = cal750.resolve_cap(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected an extremal cap in (0, 0.5) (0.02 conservative, 0.05 stress), got {text!r}"
        ) from exc
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "FutureEval 2027 forecasting bot: dry-run by default (no network, no submissions); "
            "live mode is hard-guarded behind METACULUS_ALLOW_LIVE=1 and the live secrets."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="offline dry run (default): fixture questions, no network calls, no forecast POSTs",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="live run; requires METACULUS_ALLOW_LIVE=1 plus the required secrets",
    )
    parser.add_argument(
        "--fixture",
        default=DEFAULT_FIXTURE_PATH,
        help="mock Metaculus /api/posts/ JSON fixture used in dry-run (default: fixtures/minibench_mock_6q.json)",
    )
    parser.add_argument(
        "--max-questions",
        type=_positive_int,
        default=None,
        help="process at most N questions (smoke runs: e.g. --max-questions 2)",
    )
    parser.add_argument(
        "--run-budget-seconds",
        type=_non_negative_int,
        default=DEFAULT_RUN_BUDGET_SECONDS,
        help=(
            "run wall-clock budget in seconds: once exceeded, no new question is started; "
            "the remaining questions are recorded as skipped (skip_reason "
            "'run_budget_exhausted') and the run exits normally "
            f"(default: {DEFAULT_RUN_BUDGET_SECONDS}; 0 disables the budget)"
        ),
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_PATH,
        help="path of the JSONL run report (default: logs/run_report.jsonl)",
    )
    parser.add_argument(
        "--limit-remaining-usd",
        type=_non_negative_float,
        default=None,
        help="dry-run only: override the fixture's mock_limit_remaining_usd to exercise budget tiers",
    )
    parser.add_argument(
        "--tournament",
        default=None,
        help="Metaculus tournament slug (live listing filter; recorded in the dry-run listing request)",
    )
    parser.add_argument(
        "--state-path",
        default=None,
        help=(
            "live only: persisted submission-state JSON for one-forecast-per-question "
            "idempotency (default: logs/submission_state.json; dry-run never reads or writes it)"
        ),
    )
    parser.add_argument(
        "--daily-call-cap",
        type=_positive_int,
        default=DEFAULT_DAILY_CALL_CAP,
        help=(
            "live only: hard cap on OpenRouter calls per UTC day, persisted in the "
            f"state file (default: {DEFAULT_DAILY_CALL_CAP}); remaining questions are "
            "deferred to the next UTC day (dry-run makes no live calls)"
        ),
    )
    parser.add_argument(
        "--calibration-750",
        action="store_true",
        default=DEFAULT_CALIBRATION_750_ENABLED,
        help=(
            "enable the optional 750 calibration layer for binary questions "
            "(ridge blend of base rate + evidence, bounded Platt, extremal cap); "
            "default off: the guardrail-only output is submitted unchanged"
        ),
    )
    parser.add_argument(
        "--calibration-750-cap",
        type=_extremal_cap,
        default=DEFAULT_CALIBRATION_750_CAP,
        help=(
            "extremal cap for --calibration-750 (0, 0.5); "
            f"{cal750.CAP_CONSERVATIVE} = conservative default, "
            f"{cal750.CAP_STRESS} = overconfidence stress mode "
            "(alias names: conservative, stress); ignored while the layer is off"
        ),
    )
    parser.add_argument(
        "--binary-aggregate",
        choices=list(BINARY_AGGREGATE_METHODS),
        default=DEFAULT_BINARY_AGGREGATE,
        help=(
            "binary ensemble aggregation: linear (default, shipped behavior), median, "
            "log, trimmed_log (outlier-trimmed log-odds pool), adaptive (trimmed "
            "log-odds + disagreement shrink); the shadow candidates are always "
            "recorded under aggregate.candidates"
        ),
    )
    parser.add_argument(
        "--numeric-aggregate",
        choices=list(NUMERIC_AGGREGATE_METHODS),
        default=DEFAULT_NUMERIC_AGGREGATE,
        help=(
            "numeric CDF aggregation: mean (default, shipped behavior) or robust_mean "
            "(drop a far-median model when n >= 3, then mean-CDF pool + guard_numeric)"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None, env: Mapping[str, Any] | None = None) -> int:
    """CLI entry point. Exit code 0 on a completed run, 2 on refusal/fatal error."""
    env_map: Mapping[str, Any] = os.environ if env is None else env
    parser = build_parser()
    args = parser.parse_args(argv)

    if bool(getattr(args, "live", False)):
        problems = check_live_guard(env_map)
        if problems:
            for problem in problems:
                print(f"[futureeval-bot] LIVE BLOCKED: {problem}", file=sys.stderr)
            print(
                "[futureeval-bot] refusing --live; use the default --dry-run for the offline pipeline",
                file=sys.stderr,
            )
            return 2

    try:
        outcome = run_pipeline(args, env_map)
    except LiveGuardError as exc:
        print(f"[futureeval-bot] LIVE BLOCKED: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, ad.AdapterError, bg.BudgetGateError, ss.StateStoreError) as exc:
        print(f"[futureeval-bot] fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    summary = outcome["summary"]
    for warning in summary.get("state_warnings") or []:
        print(f"[futureeval-bot] STATE WARNING: {warning}", file=sys.stderr)
    print(
        "[futureeval-bot] mode={mode} run_id={run_id} tier={tier} limit_remaining={limit} "
        "questions={loaded} validated={validated} submitted={submitted} skipped={skipped} "
        "already_submitted={already} errors={errors} out={out} "
        "run_budget_exhausted={budget_hit} run_budget_skipped={budget_skip} elapsed_s={elapsed}".format(
            mode=summary["mode"],
            run_id=summary["run_id"],
            tier=summary["tier"],
            limit=summary["limit_remaining_usd"],
            loaded=summary["questions_loaded"],
            validated=summary["validated_payloads"],
            submitted=summary["submitted"],
            skipped=summary["skipped"],
            already=summary.get("already_submitted_skipped", 0),
            errors=summary["errors"],
            out=summary["out"],
            budget_hit=summary.get("run_budget_exhausted"),
            budget_skip=summary.get("run_budget_skipped_questions"),
            elapsed=summary.get("run_elapsed_seconds"),
        )
    )
    if summary.get("run_budget_exhausted"):
        print(
            "[futureeval-bot] run wall-clock budget exhausted: no new question was started; "
            "remaining questions deferred to the next run"
        )
    if summary["mode"] == "dry_run":
        print("[futureeval-bot] dry-run: 0 forecast POSTs sent; payloads were validated only")
    else:
        print(
            "[futureeval-bot] daily_calls={used}/{cap} remaining={rem} cap_reached={hit} "
            "uncertain_manual_review={unc} state_recovered_from_backup={rec} state_warnings={warn}".format(
                used=summary.get("daily_calls_used"),
                cap=summary.get("daily_call_cap"),
                rem=summary.get("daily_calls_remaining"),
                hit=summary.get("daily_call_cap_reached"),
                unc=summary.get("uncertain_manual_review_skipped", 0),
                rec=summary.get("state_recovered_from_backup"),
                warn=len(summary.get("state_warnings") or []),
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
