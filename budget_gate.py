"""Zero-cost budget gate: tier downgrade gate + overspend prevention + $0 enforcement.

Pure Python 3 standard library only. No network calls: the caller feeds the
gate the ``limit_remaining`` value read from the OpenRouter key endpoint
(``GET https://openrouter.ai/api/v1/key`` -> ``data.limit_remaining``) and the
gate never talks to anything itself.

Tier ladder (default thresholds, evaluated on ``limit_remaining`` in USD):

    remaining >= $20     tier B            3 models, critic escalation allowed, research
    $10 <= remaining     tier A            3 models, no critic, research
    $3  <= remaining     tier A2           2 models, no critic, research
    $0.50 <= remaining   tier C            single :free model only ($0), research
    remaining < $0.50    tier C_NO_RESEARCH single :free model only ($0), skip research
    remaining unknown    tier C            conservative: free-only, never paid

Strict $0 rules enforced by the gate:
  * a paid (non ``:free``) call is only authorized when the current tier allows
    paid credit AND the balance is known AND the charge fits inside
    ``limit_remaining``, the per-question cap and the session cap;
  * every charge is atomic: a refused charge leaves all counters untouched;
  * ``audit_env_vars`` flags personal paid API keys in the environment/secrets.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

__all__ = [
    "TIER_B",
    "TIER_A",
    "TIER_A2",
    "TIER_C",
    "TIER_C_NO_RESEARCH",
    "DEFAULT_THRESHOLDS",
    "PAID_CAPABLE_TIERS",
    "FORBIDDEN_PAID_KEY_ENV_VARS",
    "ALLOWED_SECRET_ENV_VARS",
    "BudgetGateError",
    "BudgetGate",
    "TierPlan",
    "is_free_model",
    "tier_for_limit",
    "plan_for_tier",
    "audit_env_vars",
]

TIER_B = "B"
TIER_A = "A"
TIER_A2 = "A2"
TIER_C = "C"
TIER_C_NO_RESEARCH = "C_NO_RESEARCH"

MONEY_TOL = 1e-9

DEFAULT_THRESHOLDS: dict[str, float] = {
    "b_min": 20.0,   # >= $20 -> tier B (full pipeline; critic escalation allowed)
    "a_min": 10.0,   # >= $10 -> tier A (3 models, no critic)
    "a2_min": 3.0,   # >= $3  -> tier A2 (2 models)
    "c_min": 0.5,    # >= $0.50 -> tier C (single :free model); below -> skip research
}

# Tiers that may spend donated credit at all. Everything else is free-only.
PAID_CAPABLE_TIERS = frozenset({TIER_A2, TIER_A, TIER_B})

FREE_MODEL_SUFFIX = ":free"

# Personal paid provider keys that must never be placed in repository secrets.
FORBIDDEN_PAID_KEY_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "PERPLEXITY_API_KEY",
    "EXA_API_KEY",
    "TAVILY_API_KEY",
    "SERPAPI_API_KEY",
    "SERP_API_KEY",
    "BRAVE_API_KEY",
    "BING_API_KEY",
    "GOOGLE_CSE_API_KEY",
)

# The only secrets the bot is allowed to use (all free / tournament-issued).
# OPENROUTER_API_KEY must be the tournament-issued key, never a personal one.
ALLOWED_SECRET_ENV_VARS = frozenset(
    {
        "METACULUS_TOKEN",
        "OPENROUTER_API_KEY",
        "ASKNEWS_CLIENT_ID",
        "ASKNEWS_SECRET",
    }
)

CALL_KINDS = frozenset({"base_rate", "prediction", "critic", "parser", "research"})


class BudgetGateError(RuntimeError):
    """Raised when an action would break the zero-cost / no-overspend rule."""


@dataclass(frozen=True)
class TierPlan:
    """What the current tier permits for one question."""

    tier: str
    n_models: int
    allow_critic: bool
    allow_research: bool
    free_only: bool
    allow_paid: bool


def _amount(value: Any, name: str, *, allow_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not allow_negative and out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return out


def _validate_thresholds(thresholds: Mapping[str, float] | None) -> dict[str, float]:
    merged = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        unknown = set(thresholds) - set(merged)
        if unknown:
            raise ValueError(f"unknown threshold keys: {sorted(unknown)}")
        for key, val in thresholds.items():
            merged[key] = _amount(val, f"thresholds[{key!r}]")
    b, a, a2, c = merged["b_min"], merged["a_min"], merged["a2_min"], merged["c_min"]
    if not (b > a > a2 > c > 0.0):
        raise ValueError(
            "thresholds must satisfy 0 < c_min < a2_min < a_min < b_min, "
            f"got {merged!r}"
        )
    return merged


def is_free_model(model_name: Any) -> bool:
    """True for OpenRouter ``:free`` model variants (the only zero-cost models)."""
    if not isinstance(model_name, str):
        return False
    return model_name.strip().endswith(FREE_MODEL_SUFFIX) and len(model_name.strip()) > len(FREE_MODEL_SUFFIX)


def tier_for_limit(
    limit_remaining_usd: float | None,
    thresholds: Mapping[str, float] | None = None,
) -> str:
    """Map ``limit_remaining`` (USD) to the budget tier.

    ``None`` (unknown balance) maps to tier C: free-only, never paid.
    """
    t = _validate_thresholds(thresholds) if thresholds is not None else DEFAULT_THRESHOLDS
    if limit_remaining_usd is None:
        return TIER_C
    r = _amount(limit_remaining_usd, "limit_remaining_usd", allow_negative=True)
    if r >= t["b_min"]:
        return TIER_B
    if r >= t["a_min"]:
        return TIER_A
    if r >= t["a2_min"]:
        return TIER_A2
    if r >= t["c_min"]:
        return TIER_C
    return TIER_C_NO_RESEARCH


def plan_for_tier(tier: str, want_critic: bool = False) -> TierPlan:
    """Build the ``TierPlan`` for a tier name."""
    if tier == TIER_B:
        return TierPlan(tier, 3, bool(want_critic), True, False, True)
    if tier == TIER_A:
        return TierPlan(tier, 3, False, True, False, True)
    if tier == TIER_A2:
        return TierPlan(tier, 2, False, True, False, True)
    if tier == TIER_C:
        return TierPlan(tier, 1, False, True, True, False)
    if tier == TIER_C_NO_RESEARCH:
        return TierPlan(tier, 1, False, False, True, False)
    raise ValueError(f"unknown tier: {tier!r}")


class BudgetGate:
    """Tracks ``limit_remaining`` and enforces tier downgrades and the $0 rule.

    Typical loop per run::

        gate = BudgetGate(limit_remaining_usd=None, session_cap_usd=2.0,
                          question_cap_usd=1.0)
        gate.update_from_openrouter_key_payload(payload)  # data.limit_remaining
        plan = gate.begin_question()
        if plan.allow_research:
            ...                                   # AskNews (free quota)
        gate.authorize("prediction", model=name, est_usd=0.03)
        gate.charge(0.031, label=f"{name} used 0.031 USD")
        ...
        entry = gate.snapshot()                   # JSON-serializable audit data
    """

    def __init__(
        self,
        limit_remaining_usd: float | None = None,
        *,
        thresholds: Mapping[str, float] | None = None,
        question_cap_usd: float | None = 1.0,
        session_cap_usd: float | None = None,
    ) -> None:
        if limit_remaining_usd is None:
            self.limit_remaining: float | None = None
        else:
            self.limit_remaining = max(
                0.0, _amount(limit_remaining_usd, "limit_remaining_usd", allow_negative=True)
            )
        self.starting_remaining: float | None = self.limit_remaining
        self.thresholds = _validate_thresholds(thresholds)

        if question_cap_usd is not None:
            question_cap_usd = _amount(question_cap_usd, "question_cap_usd")
            if question_cap_usd <= 0.0:
                raise ValueError("question_cap_usd must be > 0 or None")
        self.question_cap_usd: float | None = question_cap_usd
        if session_cap_usd is not None:
            session_cap_usd = _amount(session_cap_usd, "session_cap_usd")
            if session_cap_usd <= 0.0:
                raise ValueError("session_cap_usd must be > 0 or None")
        self.session_cap_usd: float | None = session_cap_usd

        self.spent_usd = 0.0
        self.question_spent_usd = 0.0
        self.questions = 0
        self.history: list[dict[str, Any]] = []
        self.tier_changes: list[dict[str, Any]] = []
        self._last_tier: str | None = self.tier

    # -- balance / tier -----------------------------------------------------

    @property
    def tier(self) -> str:
        return tier_for_limit(self.limit_remaining, self.thresholds)

    @property
    def plan(self) -> TierPlan:
        return plan_for_tier(self.tier)

    def plan_question(self, *, want_critic: bool = False) -> TierPlan:
        """Plan for the next question (``critic`` only if tier B and requested)."""
        return plan_for_tier(self.tier, want_critic=want_critic)

    def begin_question(self) -> TierPlan:
        """Start a new question: reset the per-question cap counter."""
        self.question_spent_usd = 0.0
        self.questions += 1
        return self.plan

    def _record_tier_change(self, trigger: str) -> None:
        tier = self.tier
        if self._last_tier is None:
            self._last_tier = tier
            return
        if tier != self._last_tier:
            self.tier_changes.append(
                {
                    "from": self._last_tier,
                    "to": tier,
                    "trigger": trigger,
                    "limit_remaining": self.limit_remaining,
                }
            )
            self._last_tier = tier

    def refresh(self, limit_remaining_usd: float | None) -> TierPlan:
        """Set ``limit_remaining`` to a freshly-read value (``None`` = unknown)."""
        if limit_remaining_usd is None:
            self.limit_remaining = None
        else:
            self.limit_remaining = max(
                0.0,
                _amount(limit_remaining_usd, "limit_remaining_usd", allow_negative=True),
            )
        self._record_tier_change("refresh")
        return self.plan

    def update_from_openrouter_key_payload(self, payload: Mapping[str, Any] | None) -> TierPlan:
        """Parse ``GET https://openrouter.ai/api/v1/key`` response and refresh.

        Accepts ``{"data": {"limit_remaining": <usd or null>}}`` (or the inner
        dict directly). Missing/invalid values are treated as "unknown", which
        forces the free-only tier C. A negative value (overdraft display) is
        clamped to 0.
        """
        remaining: float | None = None
        if isinstance(payload, Mapping):
            data = payload.get("data", payload)
            if isinstance(data, Mapping):
                val = data.get("limit_remaining")
                if (
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(float(val))
                ):
                    remaining = max(0.0, float(val))
        return self.refresh(remaining)

    # -- spending checks ----------------------------------------------------

    def check_spend(self, usd: float, *, label: str = "") -> None:
        """Raise :class:`BudgetGateError` if spending ``usd`` is not allowed now."""
        amount = _amount(usd, "usd")
        if amount <= 0.0:
            return  # zero-cost call: always allowed
        tier = self.tier
        if tier not in PAID_CAPABLE_TIERS:
            raise BudgetGateError(
                f"paid spend of ${amount:.6f} blocked: tier {tier} is free-only "
                f"(remaining={self.limit_remaining!r}, a2_min=${self.thresholds['a2_min']})"
            )
        if self.limit_remaining is None:
            raise BudgetGateError(
                "paid spend blocked: limit_remaining is unknown; refresh it from the key endpoint first"
            )
        if amount > self.limit_remaining + MONEY_TOL:
            raise BudgetGateError(
                f"overspend prevented: ${amount:.6f} exceeds limit_remaining ${self.limit_remaining:.6f}"
            )
        if (
            self.question_cap_usd is not None
            and self.question_spent_usd + amount > self.question_cap_usd + MONEY_TOL
        ):
            raise BudgetGateError(
                f"per-question cap exceeded: ${self.question_spent_usd:.6f} + ${amount:.6f} "
                f"> ${self.question_cap_usd:.6f}"
            )
        if (
            self.session_cap_usd is not None
            and self.spent_usd + amount > self.session_cap_usd + MONEY_TOL
        ):
            raise BudgetGateError(
                f"session cap exceeded: ${self.spent_usd:.6f} + ${amount:.6f} "
                f"> ${self.session_cap_usd:.6f}"
            )

    def can_spend(self, usd: float) -> bool:
        """Boolean version of :meth:`check_spend` (never raises)."""
        try:
            self.check_spend(usd)
        except BudgetGateError:
            return False
        return True

    def charge(self, usd: float, *, label: str = "") -> float | None:
        """Atomically charge ``usd`` against ``limit_remaining``.

        Raises :class:`BudgetGateError` and leaves all state untouched if the
        charge is not allowed. Returns the new ``limit_remaining``.
        """
        amount = _amount(usd, "usd")
        if amount > 0.0:
            self.check_spend(amount, label=label)
            assert self.limit_remaining is not None  # guaranteed by check_spend
            self.limit_remaining = max(0.0, self.limit_remaining - amount)
            self.spent_usd += amount
            self.question_spent_usd += amount
            self.history.append(
                {
                    "label": label,
                    "usd": amount,
                    "remaining_after": self.limit_remaining,
                    "tier": self.tier,
                }
            )
            self._record_tier_change("charge")
        return self.limit_remaining

    def authorize(
        self,
        kind: str,
        *,
        model: str | None = None,
        est_usd: float = 0.0,
    ) -> None:
        """Authorize a planned call against the current tier without charging.

        ``kind``: ``"base_rate" | "prediction" | "critic" | "parser" | "research"``.
        Adaptive rules: research is skipped at ``C_NO_RESEARCH``; critic escalation
        is only allowed at tier B; at free-only tiers only ``:free`` models pass.
        Paid models are checked with :meth:`check_spend` (and charged separately
        with :meth:`charge` once the real cost is known).
        """
        if kind not in CALL_KINDS:
            raise ValueError(f"unknown call kind: {kind!r}")
        plan = self.plan
        if kind == "research":
            if not plan.allow_research:
                raise BudgetGateError(
                    f"research skipped at tier {plan.tier} (limit_remaining={self.limit_remaining!r})"
                )
            return
        if kind == "critic" and plan.tier != TIER_B:
            raise BudgetGateError(
                f"critic escalation is only allowed at tier {TIER_B}, current tier {plan.tier}"
            )
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model name is required for model calls")
        if plan.free_only and not is_free_model(model):
            raise BudgetGateError(
                f"tier {plan.tier} is free-only: use a ':free' model, got {model!r}"
            )
        if is_free_model(model):
            return  # zero-cost model call: always allowed
        self.check_spend(_amount(est_usd, "est_usd"), label=f"authorize:{kind}")

    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable state for the audit log."""
        return {
            "limit_remaining": self.limit_remaining,
            "starting_remaining": self.starting_remaining,
            "spent_usd": self.spent_usd,
            "tier": self.tier,
            "plan": asdict(self.plan),
            "question_spent_usd": self.question_spent_usd,
            "questions": self.questions,
            "question_cap_usd": self.question_cap_usd,
            "session_cap_usd": self.session_cap_usd,
            "paid_spend_in_session": self.spent_usd > 0.0,
            "tier_changes": [dict(t) for t in self.tier_changes],
        }


# ---------------------------------------------------------------------------
# Environment / secrets audit (strict $0 rule)
# ---------------------------------------------------------------------------


def audit_env_vars(env: Mapping[str, Any] | Iterable[str]) -> dict[str, Any]:
    """Flag paid-provider keys in the bot environment or repository secrets.

    Accepts a mapping (name -> value; empty values are ignored) or an iterable
    of variable names. Allowed: only ``ALLOWED_SECRET_ENV_VARS``. Any other
    variable whose name looks like a credential (``*_API_KEY``, ``*_TOKEN``,
    ``*_SECRET``, ``*_SECRET_KEY``) or is in ``FORBIDDEN_PAID_KEY_ENV_VARS`` is
    reported as a violation.

    Returns ``{"ok": bool, "violations": [...], "allowed_present": [...]}``.
    """
    if isinstance(env, Mapping):
        names = [str(k) for k, v in env.items() if v not in (None, "")]
    else:
        names = [str(k) for k in env if k]
    violations: list[str] = []
    allowed: list[str] = []
    for raw_name in names:
        name = raw_name.strip()
        upper = name.upper()
        if upper in ALLOWED_SECRET_ENV_VARS:
            allowed.append(upper)
            continue
        looks_like_credential = upper.endswith(
            ("_API_KEY", "_TOKEN", "_SECRET", "_SECRET_KEY")
        )
        if upper in FORBIDDEN_PAID_KEY_ENV_VARS or looks_like_credential:
            violations.append(name)
    return {
        "ok": len(violations) == 0,
        "violations": sorted(set(violations)),
        "allowed_present": sorted(set(allowed)),
    }
