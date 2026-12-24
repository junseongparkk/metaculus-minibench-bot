"""Optional 750 calibration layer for binary forecasts (pure Python 3 stdlib).

Fitted numbers come from an out-of-sample backtest on ``n = 1,316`` resolved
binary questions (2015-2024 public Metaculus mirror) with a ridge fit on
``n = 2,050`` rows. Layer version: ``calibration_750_v1``.

Binary pipeline (in order)
--------------------------
1. Ridge logistic blend of the blind base rate and the ensemble evidence::

       logit(p_blend) = -1.227 + 0.484 * logit(base_rate)
                               + 0.992 * logit(evidence)

   Ridge penalty ``l2 = 1.0``, fitted ``n = 2,050``.

2. Bounded Platt calibration in logit space::

       logit(p_platt) = a * logit(p_blend) + b

   with ``a`` clipped to ``[0.7, 1.3]`` and ``b`` clipped to
   ``[-0.25, 0.25]``. Fitted ``a = 1.246``, ``b = -0.25`` (the unconstrained
   ``b = -1.250`` is clipped to the lower bound).

3. Extremal cap: clip the probability into ``[cap, 1 - cap]``.

   * ``cap = 0.02``: default, conservative (``CAP_CONSERVATIVE``).
   * ``cap = 0.05``: overconfidence stress mode (``CAP_STRESS``), used when
     the live bot is observed to be overconfident. Under a 1.6x logit
     overconfidence stress the worst-case loss improves from 3.91 to 3.00.

Backtest summary (opening-CP evidence placeholder)
---------------------------------------------------
* log loss:  -0.4961 (baseline) -> -0.4833 (blend) -> -0.4745 (blend + Platt + cap)
* ECE:        0.0752 -> 0.0648 -> 0.0313
* worst loss: 4.61 -> 3.00 (with the stress cap 0.05)

Honest limitation
-----------------
The 750 backtest used the opening community prediction as the ``evidence``
input; no LLM evidence layer was available under the zero-cost/no-key rule.
The live MiniBench round must measure the real LLM evidence layer against the
baseline (guardrail-only) before this layer is trusted for the main $50K
season. Nothing here is enabled by default: ``main.py`` only calls it when
``--calibration-750`` is passed, so the existing pipeline output is unchanged.

Edge handling
-------------
Probabilities of exactly 0 or 1 are clipped symmetrically to the same
``EPS = 1e-9`` used by ``guardrails.logit`` before the logit is taken. NaN,
infinite, boolean, non-numeric or out-of-range values raise ``ValueError``.
All functions are deterministic and side-effect free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from guardrails import logit, sigmoid

__all__ = [
    "RIDGE_INTERCEPT",
    "RIDGE_BETA_BASE_RATE",
    "RIDGE_BETA_EVIDENCE",
    "RIDGE_L2",
    "RIDGE_FIT_N",
    "PLATT_A_FITTED",
    "PLATT_B_FITTED",
    "PLATT_A_MIN",
    "PLATT_A_MAX",
    "PLATT_B_MIN",
    "PLATT_B_MAX",
    "PLATT_FIT_L2",
    "PLATT_UNCONSTRAINED_B",
    "CAP_CONSERVATIVE",
    "CAP_STRESS",
    "DEFAULT_EXTREMAL_CAP",
    "LAYER_NAME",
    "Calibration750Config",
    "validate_cap",
    "resolve_cap",
    "clip_platt_params",
    "ridge_blend",
    "platt_calibrate",
    "extremal_cap",
    "calibrate_750",
]

# ---------------------------------------------------------------------------
# Fitted constants (750 layer)
# ---------------------------------------------------------------------------

RIDGE_INTERCEPT = -1.227
RIDGE_BETA_BASE_RATE = 0.484
RIDGE_BETA_EVIDENCE = 0.992
RIDGE_L2 = 1.0
RIDGE_FIT_N = 2050

PLATT_A_FITTED = 1.246
PLATT_B_FITTED = -0.25
PLATT_A_MIN = 0.7
PLATT_A_MAX = 1.3
PLATT_B_MIN = -0.25
PLATT_B_MAX = 0.25
PLATT_FIT_L2 = 1e-3
PLATT_UNCONSTRAINED_B = -1.250

CAP_CONSERVATIVE = 0.02
CAP_STRESS = 0.05
DEFAULT_EXTREMAL_CAP = CAP_CONSERVATIVE

LAYER_NAME = "calibration_750_v1"

_CAP_ALIASES = {
    "conservative": CAP_CONSERVATIVE,
    "default": CAP_CONSERVATIVE,
    "0.02": CAP_CONSERVATIVE,
    "stress": CAP_STRESS,
    "overconfidence": CAP_STRESS,
    "0.05": CAP_STRESS,
}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _prob(value: Any, name: str) -> float:
    out = _finite(value, name)
    if out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")
    return out


def validate_cap(cap: Any) -> float:
    """Validate an extremal cap: finite and strictly inside ``(0, 0.5)``."""
    cap_f = _finite(cap, "cap")
    if not (0.0 < cap_f < 0.5):
        raise ValueError(f"cap must be in (0, 0.5), got {cap!r}")
    return cap_f


def resolve_cap(value: Any) -> float:
    """Resolve a cap given as a number or a documented alias.

    Aliases: ``"conservative"`` / ``"default"`` -> 0.02, ``"stress"`` /
    ``"overconfidence"`` -> 0.05. Numeric strings such as ``"0.02"`` are
    parsed as floats. Anything else must already be a valid number in (0, 0.5).
    """
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _CAP_ALIASES:
            return validate_cap(_CAP_ALIASES[key])
        try:
            parsed = float(key)
        except ValueError as exc:
            raise ValueError(f"unknown cap alias: {value!r}") from exc
        return validate_cap(parsed)
    return validate_cap(value)


def _bounds(pair: Any, name: str) -> tuple[float, float]:
    if isinstance(pair, (str, bytes)):
        raise ValueError(f"{name} must be a (lo, hi) pair, got {pair!r}")
    try:
        items = list(pair)
    except TypeError as exc:
        raise ValueError(f"{name} must be a (lo, hi) pair, got {pair!r}") from exc
    if len(items) != 2:
        raise ValueError(f"{name} must have exactly 2 entries, got {pair!r}")
    lo = _finite(items[0], f"{name}[0]")
    hi = _finite(items[1], f"{name}[1]")
    if lo > hi:
        raise ValueError(f"{name} must satisfy lo <= hi, got {pair!r}")
    return lo, hi


def clip_platt_params(
    a: float = PLATT_A_FITTED,
    b: float = PLATT_B_FITTED,
    *,
    a_bounds: tuple[float, float] = (PLATT_A_MIN, PLATT_A_MAX),
    b_bounds: tuple[float, float] = (PLATT_B_MIN, PLATT_B_MAX),
) -> tuple[float, float]:
    """Clip Platt parameters into their bounded box and return ``(a, b)``."""
    a_f = _finite(a, "a")
    b_f = _finite(b, "b")
    a_lo, a_hi = _bounds(a_bounds, "a_bounds")
    b_lo, b_hi = _bounds(b_bounds, "b_bounds")
    if a_lo <= 0.0:
        raise ValueError(f"a_bounds lower bound must be > 0 (monotonicity), got {a_bounds!r}")
    return min(max(a_f, a_lo), a_hi), min(max(b_f, b_lo), b_hi)


# ---------------------------------------------------------------------------
# Step 1: ridge logistic blend
# ---------------------------------------------------------------------------


def ridge_blend(
    base_rate: float,
    evidence: float,
    *,
    intercept: float = RIDGE_INTERCEPT,
    beta_base_rate: float = RIDGE_BETA_BASE_RATE,
    beta_evidence: float = RIDGE_BETA_EVIDENCE,
) -> float:
    """Ridge logistic blend ``sigmoid(intercept + b0*logit(base_rate) + b1*logit(evidence))``.

    ``base_rate`` and ``evidence`` must be probabilities in ``[0, 1]``;
    0 and 1 are clipped symmetrically to ``[EPS, 1 - EPS]`` (``EPS = 1e-9``)
    before the logit, matching ``guardrails.logit``. NaN / infinite /
    non-numeric / out-of-range inputs raise ``ValueError``.
    """
    p0 = _prob(base_rate, "base_rate")
    pe = _prob(evidence, "evidence")
    c0 = _finite(intercept, "intercept")
    c1 = _finite(beta_base_rate, "beta_base_rate")
    c2 = _finite(beta_evidence, "beta_evidence")
    z = c0 + c1 * logit(p0) + c2 * logit(pe)
    return sigmoid(z)


# ---------------------------------------------------------------------------
# Step 2: bounded Platt calibration
# ---------------------------------------------------------------------------


def platt_calibrate(
    p: float,
    a: float = PLATT_A_FITTED,
    b: float = PLATT_B_FITTED,
    *,
    a_bounds: tuple[float, float] = (PLATT_A_MIN, PLATT_A_MAX),
    b_bounds: tuple[float, float] = (PLATT_B_MIN, PLATT_B_MAX),
) -> float:
    """Bounded Platt calibration: ``sigmoid(clip(a) * logit(p) + clip(b))``.

    Defaults are the fitted 750 values (``a = 1.246``, ``b = -0.25``).
    ``a`` is clipped to ``a_bounds`` (default ``[0.7, 1.3]``) and ``b`` to
    ``b_bounds`` (default ``[-0.25, 0.25]``). Since ``a > 0`` the map is
    strictly increasing in ``p``.
    """
    p_in = _prob(p, "p")
    a_c, b_c = clip_platt_params(a, b, a_bounds=a_bounds, b_bounds=b_bounds)
    return sigmoid(a_c * logit(p_in) + b_c)


# ---------------------------------------------------------------------------
# Step 3: extremal cap
# ---------------------------------------------------------------------------


def extremal_cap(p: float, cap: float = DEFAULT_EXTREMAL_CAP) -> float:
    """Clip ``p`` into ``[cap, 1 - cap]``.

    ``cap = 0.02`` is the default conservative cap; ``cap = 0.05`` is the
    overconfidence stress mode. ``cap`` must be in ``(0, 0.5)``.
    """
    p_in = _prob(p, "p")
    cap_f = validate_cap(cap)
    return min(max(p_in, cap_f), 1.0 - cap_f)


# ---------------------------------------------------------------------------
# Full 750 binary calibration
# ---------------------------------------------------------------------------


def calibrate_750(
    evidence: float,
    base_rate: float,
    *,
    cap: float = DEFAULT_EXTREMAL_CAP,
    platt_a: float = PLATT_A_FITTED,
    platt_b: float = PLATT_B_FITTED,
    use_platt: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Full 750 calibration: ridge blend -> bounded Platt -> extremal cap.

    Returns ``(final_probability, audit)``. Audit keys:
    ``layer``, ``evidence``, ``base_rate``, ``ridge`` (coefficients),
    ``blended``, ``platt`` (clipped ``a``, ``b`` and bounds; ``None`` when
    ``use_platt`` is False), ``after_platt``, ``cap`` and ``final``.
    """
    ev = _prob(evidence, "evidence")
    br = _prob(base_rate, "base_rate")
    cap_f = validate_cap(cap)

    blended = ridge_blend(br, ev)
    if use_platt:
        a_c, b_c = clip_platt_params(platt_a, platt_b)
        after_platt = platt_calibrate(blended, platt_a, platt_b)
        platt_audit: Mapping[str, Any] | None = {
            "a": a_c,
            "b": b_c,
            "a_bounds": [PLATT_A_MIN, PLATT_A_MAX],
            "b_bounds": [PLATT_B_MIN, PLATT_B_MAX],
        }
    else:
        after_platt = blended
        platt_audit = None
    final = extremal_cap(after_platt, cap_f)

    audit: dict[str, Any] = {
        "layer": LAYER_NAME,
        "evidence": ev,
        "base_rate": br,
        "ridge": {
            "intercept": RIDGE_INTERCEPT,
            "beta_base_rate": RIDGE_BETA_BASE_RATE,
            "beta_evidence": RIDGE_BETA_EVIDENCE,
            "l2": RIDGE_L2,
            "fit_n": RIDGE_FIT_N,
        },
        "blended": blended,
        "platt": dict(platt_audit) if platt_audit is not None else None,
        "after_platt": after_platt,
        "cap": cap_f,
        "final": final,
    }
    return final, audit


# ---------------------------------------------------------------------------
# Config toggle used by main.py (default OFF: backward compatible)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration750Config:
    """Optional toggle for the 750 calibration layer in ``main.py``.

    ``enabled=False`` (the default) leaves the pipeline output unchanged.
    ``cap`` must be in ``(0, 0.5)``; use ``0.02`` (default conservative) or
    ``0.05`` (overconfidence stress mode).
    """

    enabled: bool = False
    cap: float = DEFAULT_EXTREMAL_CAP
    use_platt: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be a bool, got {self.enabled!r}")
        if not isinstance(self.use_platt, bool):
            raise ValueError(f"use_platt must be a bool, got {self.use_platt!r}")
        object.__setattr__(self, "cap", validate_cap(self.cap))

    def to_dict(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "cap": self.cap, "use_platt": self.use_platt}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Calibration750Config":
        return cls(
            enabled=bool(data.get("enabled", False)),
            cap=data.get("cap", DEFAULT_EXTREMAL_CAP),
            use_platt=bool(data.get("use_platt", True)),
        )
