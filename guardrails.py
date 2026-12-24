"""Deterministic anti-overconfidence guardrails for a forecasting bot.

Pure Python 3 standard library only: no network, no third-party packages,
no tokens and no paid APIs. Every function is deterministic and side-effect
free, so the whole module can be unit-tested offline.

Default parameters
------------------
binary           logit shrinkage lambda = 0.90, hard clamp [0.03, 0.97],
                 base-rate anchor: max log-odds deviation 2.5 (logit units)
multiple choice  smoothing eps = 0.05, per-option floor 0.01, per-option cap 0.97
discrete         legacy ordered-category PMF guard (smoothing/floor/edge minimum) and
                 the scaled-discrete CDF guard: the Metaculus discrete question is a
                 finite numeric scale submitted as a continuous_cdf of length
                 inbound_outcome_count + 1 (one CDF point per outcome bucket edge)
                 with min step 0.01/count and max step 0.2 * 200/count (API rule)
numeric          tail widening w = 1.25 about the median, clip to [lower, upper],
                 CDF sampled on a 201-point (200-bin) uniform grid, max single-bin
                 probability mass 0.20, and 1% probability mass outside each bound

Every guard returns the guarded value together with an audit dictionary so the
caller can record exactly which rule fired (see ``audit`` keys in each docstring).
Validation helpers return ``(ok, reasons)``; distribution builders raise
:class:`GuardrailError` when a distribution cannot be produced safely, so the
caller can skip the question instead of submitting a 50% fallback.
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "GuardrailError",
    "EPS",
    "LAMBDA_BINARY",
    "BINARY_LO",
    "BINARY_HI",
    "BASE_RATE_MAX_DEV",
    "MC_EPS",
    "MC_FLOOR",
    "MC_HI",
    "DISCRETE_EDGE_MIN",
    "NUMERIC_W",
    "NUMERIC_BINS",
    "NUMERIC_MAX_STEP",
    "NUMERIC_TAIL_MASS",
    "DEFAULT_PERCENTILES",
    "logit",
    "sigmoid",
    "clip",
    "guard_binary",
    "validate_binary",
    "guard_mc",
    "validate_mc",
    "guard_discrete",
    "validate_discrete",
    "API_MAX_CDF_STEP",
    "DISCRETE_DEFAULT_OUTCOME_COUNT",
    "DISCRETE_MIN_MASS_RATIO",
    "discrete_min_step",
    "discrete_api_max_step",
    "discrete_max_step",
    "widen_percentiles",
    "cdf_from_percentiles",
    "standardize_cdf",
    "validate_numeric",
    "cdf_to_percentiles",
    "guard_numeric",
    "guard_discrete_cdf",
    "validate_discrete_cdf",
]

# ---------------------------------------------------------------------------
# Constants (defaults from the bot architecture)
# ---------------------------------------------------------------------------

EPS = 1e-9

LAMBDA_BINARY = 0.90
BINARY_LO = 0.03
BINARY_HI = 0.97
BASE_RATE_MAX_DEV = 2.5  # logit units

MC_EPS = 0.05
MC_FLOOR = 0.01
MC_HI = 0.97

DISCRETE_EDGE_MIN = 0.02

# Scaled discrete questions (Metaculus type "discrete"): options is null and the
# question is a finite numeric scale with inbound_outcome_count outcome buckets.
# The forecast is a continuous_cdf of length inbound_outcome_count + 1.
# API rules (Metaculus OpenAPI "How to generate a continuous cdf"):
#   * every step >= 0.01 / inbound_outcome_count (1% mass spread uniformly)
#   * every step <= 0.2 * (200 / inbound_outcome_count); API hard ceiling 0.59
#   * closed lower bound: cdf[0] == 0.0; open lower: cdf[0] >= 0.001
#   * closed upper bound: cdf[-1] == 1.0; open upper: cdf[-1] <= 0.999
DISCRETE_DEFAULT_OUTCOME_COUNT = 200
DISCRETE_MIN_MASS_RATIO = 0.01
DISCRETE_MAX_PMF = 0.20
API_MAX_CDF_STEP = 0.59       # API hard ceiling between adjacent CDF values

NUMERIC_W = 1.25
NUMERIC_BINS = 200            # 201-point CDF grid
NUMERIC_MAX_STEP = 0.20       # max probability mass in one bin
NUMERIC_TAIL_MASS = 0.01      # mass outside each bound (below lower / above upper)
DEFAULT_PERCENTILES = (10, 20, 40, 60, 80, 90)


class GuardrailError(ValueError):
    """Raised when a guarded distribution cannot be built or fails validation."""


# ---------------------------------------------------------------------------
# Low-level numeric helpers
# ---------------------------------------------------------------------------


def _finite(value: Any, name: str) -> float:
    """Return ``value`` as a finite float or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _prob(value: Any, name: str = "p") -> float:
    """Validate a probability in ``[0, 1]`` and return it as a float."""
    out = _finite(value, name)
    if out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")
    return out


def _prob_vector(values: Any, name: str = "probs") -> list[float]:
    """Validate a non-empty sequence of non-negative finite weights.

    Weights need not sum to 1 (the guards normalize them first) and may exceed
    1 (e.g. raw counts); negative or non-finite entries are rejected.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a sequence of probabilities")
    out: list[float] = []
    for i, v in enumerate(values):
        fv = _finite(v, f"{name}[{i}]")
        if fv < 0.0:
            raise ValueError(f"{name}[{i}] must be >= 0, got {v!r}")
        out.append(fv)
    if not out:
        raise ValueError(f"{name} must not be empty")
    return out


def logit(p: float) -> float:
    """Log-odds of ``p``; ``0`` and ``1`` are clipped to ``EPS`` first."""
    p = min(max(_finite(p, "p"), EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    """Numerically stable logistic function (no overflow for large |x|)."""
    x = _finite(x, "x")
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def clip(p: float, lo: float = BINARY_LO, hi: float = BINARY_HI) -> float:
    """Clamp ``p`` into ``[lo, hi]``."""
    return min(max(p, lo), hi)


# ---------------------------------------------------------------------------
# Binary guardrail
# ---------------------------------------------------------------------------


def guard_binary(
    p: float,
    p0: float | None = None,
    lam: float = LAMBDA_BINARY,
    lo: float = BINARY_LO,
    hi: float = BINARY_HI,
    max_dev: float = BASE_RATE_MAX_DEV,
) -> tuple[float, dict[str, Any]]:
    """Guard a binary probability.

    Steps: (1) logit shrinkage ``p' = sigmoid(lam * logit(p))``;
    (2) blind base-rate anchor: if ``p0`` is given and
    ``|logit(p') - logit(clip(p0))| > max_dev``, pull ``p'`` back to exactly
    ``max_dev`` logit units away from the anchor; (3) hard clamp to ``[lo, hi]``.

    Returns ``(guarded_probability, audit)`` with audit keys:
    ``raw``, ``lambda``, ``after_shrink``, ``base_rate_cap``, ``final``.
    """
    p = _prob(p, "p")
    lam_f = _finite(lam, "lam")
    if not (0.0 < lam_f <= 1.0):
        raise ValueError(f"lam must be in (0, 1], got {lam!r}")
    lo_f = _finite(lo, "lo")
    hi_f = _finite(hi, "hi")
    if not (0.0 < lo_f < hi_f < 1.0):
        raise ValueError(f"clamp bounds must satisfy 0 < lo < hi < 1, got lo={lo!r}, hi={hi!r}")
    max_dev_f = _finite(max_dev, "max_dev")
    if max_dev_f < 0.0:
        raise ValueError(f"max_dev must be >= 0, got {max_dev!r}")

    audit: dict[str, Any] = {
        "raw": p,
        "lambda": lam_f,
        "after_shrink": None,
        "base_rate_cap": False,
        "final": None,
    }

    p1 = sigmoid(lam_f * logit(p))  # 1) logit shrinkage toward 50%
    audit["after_shrink"] = p1

    if p0 is not None:
        p0_f = _prob(p0, "p0")
        p0c = clip(p0_f, lo_f, hi_f)
        audit["p0_clamped"] = p0c
        dev = logit(p1) - logit(p0c)
        if abs(dev) > max_dev_f:  # 2) base-rate anchor soft cap
            p1 = sigmoid(logit(p0c) + math.copysign(max_dev_f, dev))
            audit["base_rate_cap"] = True

    out = clip(p1, lo_f, hi_f)  # 3) hard clamp
    audit["final"] = out
    return out, audit


def validate_binary(
    p: float, lo: float = BINARY_LO, hi: float = BINARY_HI, tol: float = 1e-12
) -> tuple[bool, list[str]]:
    """Check that a guarded binary probability is finite and inside the clamp."""
    reasons: list[str] = []
    try:
        val = _prob(p, "p")
    except ValueError as exc:
        return False, [str(exc)]
    if val < lo - tol:
        reasons.append(f"probability {val} below clamp lower bound {lo}")
    if val > hi + tol:
        reasons.append(f"probability {val} above clamp upper bound {hi}")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# Simplex projection with per-option bounds (shared by MC / discrete guards)
# ---------------------------------------------------------------------------


def _project_simplex_box(
    weights: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
    tol: float = 1e-12,
) -> list[float]:
    """Project ``weights`` onto ``{q : sum(q) = 1, lo_i <= q_i <= hi_i}``.

    Water-filling: scale the free entries to the remaining mass, pin any entry
    that falls outside its bounds, and repeat. Feasibility (``sum(lo) <= 1 <=
    sum(hi)``) is checked up front; the result sums to 1 within float tolerance.
    """
    k = len(weights)
    if k == 0:
        raise ValueError("weights must not be empty")
    if len(lo) != k or len(hi) != k:
        raise ValueError("weights, lo, hi must have the same length")
    total_lo = sum(lo)
    total_hi = sum(hi)
    if total_lo > 1.0 + 1e-12:
        raise ValueError("lower bounds are infeasible: sum(lo) > 1")
    if total_hi < 1.0 - 1e-12:
        raise ValueError("upper bounds are infeasible: sum(hi) < 1")

    w = [max(0.0, float(x)) for x in weights]
    free: list[int] = list(range(k))
    fixed: dict[int, float] = {}
    remaining = 1.0

    for _ in range(k + 1):
        if not free:
            break
        s = sum(w[i] for i in free)
        if s <= 0.0:
            share = remaining / len(free)
            scaled = {i: share for i in free}
        else:
            scaled = {i: remaining * w[i] / s for i in free}
        violators = [i for i in free if scaled[i] < lo[i] - tol or scaled[i] > hi[i] + tol]
        if not violators:
            for i in free:
                fixed[i] = scaled[i]
            remaining = 0.0
            free = []
            break
        for i in violators:
            bound = lo[i] if scaled[i] < lo[i] - tol else hi[i]
            fixed[i] = bound
            remaining -= bound
            free.remove(i)

    if free:  # last resort: spread whatever is left equally
        share = remaining / len(free)
        for i in free:
            fixed[i] = max(lo[i], min(hi[i], share))

    q = [fixed[i] for i in range(k)]
    drift = 1.0 - sum(q)
    if abs(drift) > 1e-9:
        raise GuardrailError(f"box projection did not converge (sum={sum(q)!r})")
    if drift != 0.0:
        # absorb floating-point dust on an entry that has room in the right direction
        if drift > 0:
            j = max(range(k), key=lambda idx: hi[idx] - q[idx])
        else:
            j = max(range(k), key=lambda idx: q[idx] - lo[idx])
        q[j] += drift
    return q


# ---------------------------------------------------------------------------
# Multiple-choice guardrail
# ---------------------------------------------------------------------------


def _normalize_probs(probs: Sequence[float]) -> tuple[list[float], bool]:
    """Normalize a probability vector; all-zero input becomes uniform."""
    total = sum(probs)
    k = len(probs)
    if total <= 0.0:
        return [1.0 / k] * k, True
    return [x / total for x in probs], False


def guard_mc(
    probs: Sequence[float],
    floor: float = MC_FLOOR,
    eps: float = MC_EPS,
    hi: float = MC_HI,
) -> tuple[list[float], dict[str, Any]]:
    """Guard a multiple-choice probability vector.

    Steps: normalize -> smoothing ``q_i = (1 - eps) * p_i + eps / K`` -> per-option
    floor -> renormalize inside the box ``[floor, hi]`` (excess over ``hi`` is
    redistributed to options that still have room).

    If ``floor * K >= 1`` the floor is infeasible and the vector becomes uniform
    (the only distribution satisfying the floor); the audit records this with
    ``uniformized = True``.

    Returns ``(guarded_probs, audit)`` with audit keys: ``raw``, ``eps``, ``floor``,
    ``hi``, ``after_smoothing``, ``uniformized``, ``final``.
    """
    vec = _prob_vector(probs, "probs")
    k = len(vec)
    floor_f = _finite(floor, "floor")
    eps_f = _finite(eps, "eps")
    hi_f = _finite(hi, "hi")
    if not (0.0 <= floor_f < 1.0):
        raise ValueError(f"floor must be in [0, 1), got {floor!r}")
    if not (0.0 <= eps_f <= 1.0):
        raise ValueError(f"eps must be in [0, 1], got {eps!r}")
    if not (0.0 < hi_f <= 1.0):
        raise ValueError(f"hi must be in (0, 1], got {hi!r}")

    audit: dict[str, Any] = {
        "raw": list(vec),
        "eps": eps_f,
        "floor": floor_f,
        "hi": hi_f,
        "after_smoothing": None,
        "uniformized": False,
        "final": None,
    }

    if k == 1:
        audit["final"] = [1.0]
        return [1.0], audit

    if floor_f * k >= 1.0 - 1e-12:
        q = [1.0 / k] * k
        audit["uniformized"] = True
        audit["final"] = q
        return q, audit

    if hi_f * k < 1.0 - 1e-12:
        raise ValueError(f"hi={hi!r} is infeasible for K={k} options (hi * K < 1)")

    p, _zero = _normalize_probs(vec)
    q_sm = [(1.0 - eps_f) * x + eps_f / k for x in p]
    audit["after_smoothing"] = q_sm

    q = _project_simplex_box(q_sm, [floor_f] * k, [hi_f] * k)
    audit["final"] = q
    return q, audit


def validate_mc(
    q: Sequence[float],
    floor: float = MC_FLOOR,
    hi: float = MC_HI,
    tol: float = 1e-9,
) -> tuple[bool, list[str]]:
    """Check a guarded MC vector: finite, sums to 1, floor/hi respected."""
    reasons: list[str] = []
    try:
        vec = _prob_vector(q, "q")
    except ValueError as exc:
        return False, [str(exc)]
    k = len(vec)
    if abs(sum(vec) - 1.0) > tol:
        reasons.append(f"sum of probabilities is {sum(vec)!r}, expected 1")
    eff_floor = min(floor, 1.0 / k)
    if min(vec) < eff_floor - tol:
        reasons.append(f"minimum option probability {min(vec)!r} below floor {eff_floor!r}")
    if max(vec) > hi + tol:
        reasons.append(f"maximum option probability {max(vec)!r} above cap {hi!r}")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# Discrete guardrail (ordered categories)
# ---------------------------------------------------------------------------


def guard_discrete(
    probs: Sequence[float],
    eps: float = MC_EPS,
    floor: float = MC_FLOOR,
    edge_min: float = DISCRETE_EDGE_MIN,
    hi: float = MC_HI,
) -> tuple[list[float], dict[str, Any]]:
    """Guard a discrete (ordered-category) PMF.

    Same smoothing and floor as MC, plus a minimum ``edge_min`` (default 2%)
    on both the lowest and the highest category so the tails of the discrete
    distribution are never empty.
    """
    vec = _prob_vector(probs, "probs")
    k = len(vec)
    floor_f = _finite(floor, "floor")
    eps_f = _finite(eps, "eps")
    edge_f = _finite(edge_min, "edge_min")
    hi_f = _finite(hi, "hi")
    if not (0.0 <= floor_f < 1.0):
        raise ValueError(f"floor must be in [0, 1), got {floor!r}")
    if not (0.0 <= eps_f <= 1.0):
        raise ValueError(f"eps must be in [0, 1], got {eps!r}")
    if not (0.0 <= edge_f < 1.0):
        raise ValueError(f"edge_min must be in [0, 1), got {edge_min!r}")
    if not (0.0 < hi_f <= 1.0):
        raise ValueError(f"hi must be in (0, 1], got {hi!r}")

    audit: dict[str, Any] = {
        "raw": list(vec),
        "eps": eps_f,
        "floor": floor_f,
        "edge_min": edge_f,
        "hi": hi_f,
        "after_smoothing": None,
        "uniformized": False,
        "final": None,
    }

    if k == 1:
        audit["final"] = [1.0]
        return [1.0], audit

    end_lo = max(edge_f, floor_f)
    if k == 2:
        lo = [end_lo, end_lo]
    else:
        lo = [floor_f] * k
        lo[0] = end_lo
        lo[-1] = end_lo

    if sum(lo) >= 1.0 - 1e-12:
        q = [1.0 / k] * k
        audit["uniformized"] = True
        audit["final"] = q
        return q, audit

    if hi_f * k < 1.0 - 1e-12:
        raise ValueError(f"hi={hi!r} is infeasible for K={k} categories (hi * K < 1)")

    p, _zero = _normalize_probs(vec)
    q_sm = [(1.0 - eps_f) * x + eps_f / k for x in p]
    audit["after_smoothing"] = q_sm

    q = _project_simplex_box(q_sm, lo, [hi_f] * k)
    audit["final"] = q
    return q, audit


def validate_discrete(
    q: Sequence[float],
    floor: float = MC_FLOOR,
    edge_min: float = DISCRETE_EDGE_MIN,
    hi: float = MC_HI,
    tol: float = 1e-9,
) -> tuple[bool, list[str]]:
    """Check a guarded discrete PMF: sum 1, floor, edge minimum, cap."""
    reasons: list[str] = []
    try:
        vec = _prob_vector(q, "q")
    except ValueError as exc:
        return False, [str(exc)]
    k = len(vec)
    if abs(sum(vec) - 1.0) > tol:
        reasons.append(f"sum of probabilities is {sum(vec)!r}, expected 1")
    eff_floor = min(floor, 1.0 / k)
    if min(vec) < eff_floor - tol:
        reasons.append(f"minimum category probability {min(vec)!r} below floor {eff_floor!r}")
    req_edge = min(max(edge_min, floor), 1.0 / k)
    if vec[0] < req_edge - tol:
        reasons.append(f"first category probability {vec[0]!r} below edge minimum {req_edge!r}")
    if vec[-1] < req_edge - tol:
        reasons.append(f"last category probability {vec[-1]!r} below edge minimum {req_edge!r}")
    if max(vec) > hi + tol:
        reasons.append(f"maximum category probability {max(vec)!r} above cap {hi!r}")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# Numeric guardrails: percentile widening + CDF standardization
# ---------------------------------------------------------------------------


def _percentile_pairs(pairs: Any, name: str = "pairs") -> list[tuple[float, float]]:
    """Validate ``[(percentile, value), ...]`` and return a sorted list."""
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Iterable):
        raise ValueError(f"{name} must be an iterable of (percentile, value) pairs")
    out: list[tuple[float, float]] = []
    seen: set[float] = set()
    for i, item in enumerate(pairs):
        if isinstance(item, (str, bytes)) or not isinstance(item, Iterable):
            raise ValueError(f"{name}[{i}] must be a (percentile, value) pair")
        item = list(item)
        if len(item) != 2:
            raise ValueError(f"{name}[{i}] must have exactly 2 elements (percentile, value)")
        pct = _finite(item[0], f"{name}[{i}].percentile")
        val = _finite(item[1], f"{name}[{i}].value")
        if not (0.0 < pct < 100.0):
            raise ValueError(f"percentile must be in (0, 100), got {pct!r}")
        if pct in seen:
            raise ValueError(f"duplicate percentile {pct!r} in {name}")
        seen.add(pct)
        out.append((pct, val))
    if not out:
        raise ValueError(f"{name} must not be empty")
    out.sort(key=lambda t: t[0])
    return out


def widen_percentiles(
    pairs: Sequence[tuple[float, float]],
    w: float = NUMERIC_W,
    lower: float | None = None,
    upper: float | None = None,
) -> list[tuple[float, float]]:
    """Widen a percentile set about its median (numeric tail widening).

    ``pairs``: ``[(percentile, value), ...]`` e.g. P10..P90.
    Each deviation from the median is multiplied by ``w`` and then clipped to
    ``[lower, upper]`` when given. The median is the P50 value when present,
    else the mean of P40/P60, else the middle of the sorted values.
    Output is sorted by percentile and monotone non-decreasing in value.
    """
    norm = _percentile_pairs(pairs)
    w_f = _finite(w, "w")
    if w_f <= 0.0:
        raise ValueError(f"w must be > 0, got {w!r}")
    lo_f = None if lower is None else _finite(lower, "lower")
    hi_f = None if upper is None else _finite(upper, "upper")
    if lo_f is not None and hi_f is not None and lo_f > hi_f:
        raise ValueError(f"lower ({lo_f!r}) must be <= upper ({hi_f!r})")

    vals = dict(norm)
    if 50.0 in vals:
        med = vals[50.0]
    elif 40.0 in vals and 60.0 in vals:
        med = 0.5 * (vals[40.0] + vals[60.0])
    else:
        ordered = sorted(vals.values())
        med = ordered[len(ordered) // 2]

    widened: list[tuple[float, float]] = []
    for pct, v in norm:
        v2 = med + w_f * (v - med)
        if lo_f is not None:
            v2 = max(v2, lo_f)
        if hi_f is not None:
            v2 = min(v2, hi_f)
        widened.append((pct, v2))

    # defensive monotonicity repair (non-decreasing value as percentile rises)
    fixed: list[tuple[float, float]] = []
    for pct, v in widened:
        if fixed and v < fixed[-1][1]:
            v = fixed[-1][1]
        fixed.append((pct, v))
    return fixed


def _cdf_grid(
    grid: Sequence[float], lower: float, upper: float, n_bins: int
) -> list[float]:
    """Validate an explicit CDF evaluation grid (``continuous_range``).

    The grid must hold ``n_bins + 1`` finite, strictly increasing values whose
    endpoints match ``lower`` and ``upper`` (within 1e-6 of the scale).
    """
    if isinstance(grid, (str, bytes)) or not isinstance(grid, Iterable):
        raise ValueError("grid must be a sequence of numbers")
    vals = [_finite(g, f"grid[{i}]") for i, g in enumerate(grid)]
    if len(vals) != n_bins + 1:
        raise ValueError(f"grid must have {n_bins + 1} points, got {len(vals)}")
    for i in range(1, len(vals)):
        if not (vals[i] > vals[i - 1]):
            raise ValueError(
                f"grid must be strictly increasing at index {i} ({vals[i - 1]!r} -> {vals[i]!r})"
            )
    span = max(abs(lower), abs(upper), abs(upper - lower), 1.0)
    tol = 1e-6 * span
    if abs(vals[0] - lower) > tol:
        raise ValueError(f"grid[0]={vals[0]!r} must match lower={lower!r}")
    if abs(vals[-1] - upper) > tol:
        raise ValueError(f"grid[-1]={vals[-1]!r} must match upper={upper!r}")
    return vals


def _grid_position(value: float, grid: Sequence[float]) -> float:
    """Map a nominal value to its fractional index position on a monotone grid."""
    n = len(grid) - 1
    if value <= grid[0]:
        return 0.0
    if value >= grid[-1]:
        return float(n)
    j = bisect.bisect_right(grid, value) - 1
    if j < 0:
        return 0.0
    if j >= n:
        return float(n)
    x0, x1 = grid[j], grid[j + 1]
    if x1 <= x0:
        return float(j)
    return j + (value - x0) / (x1 - x0)


def _grid_value_at(position: float, grid: Sequence[float]) -> float:
    """Invert a fractional index position on a monotone grid to a nominal value."""
    n = len(grid) - 1
    if position <= 0.0:
        return grid[0]
    if position >= n:
        return grid[-1]
    j = int(math.floor(position))
    if j >= n:
        return grid[-1]
    return grid[j] + (position - j) * (grid[j + 1] - grid[j])


def cdf_from_percentiles(
    pairs: Sequence[tuple[float, float]],
    lower: float,
    upper: float,
    n_bins: int = NUMERIC_BINS,
    tail_mass: float = NUMERIC_TAIL_MASS,
    grid: Sequence[float] | None = None,
) -> list[float]:
    """Sample a monotone CDF on an ``(n_bins + 1)``-point grid over [lower, upper].

    Anchors: ``(lower, tail_mass)``, each ``(value, percentile / 100)`` and
    ``(upper, 1 - tail_mass)``; the curve is linear between anchors. Values
    outside the bounds are clipped to the bound (their mass piles up at the bound,
    so the bound mass can only grow). ``tail_mass`` guarantees probability mass
    below the lower bound and above the upper bound (``tail_mass = 0.01`` puts
    1% on each side).

    ``grid`` (optional) is an explicit list of ``n_bins + 1`` strictly
    increasing CDF evaluation locations (a log-scaled question's
    ``continuous_range``). Anchors are then placed at their fractional position
    on that grid and the CDF is sampled at the grid points instead of on a
    uniform grid over [lower, upper].
    """
    lo = _finite(lower, "lower")
    hi = _finite(upper, "upper")
    if not (lo < hi):
        raise ValueError(f"lower ({lo!r}) must be < upper ({hi!r})")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    tail_f = _finite(tail_mass, "tail_mass")
    if not (0.0 <= tail_f < 0.5):
        raise ValueError(f"tail_mass must be in [0, 0.5), got {tail_mass!r}")
    norm = _percentile_pairs(pairs)
    if grid is not None:
        eval_grid = _cdf_grid(grid, lo, hi, n_bins)
        x_lo, x_hi = 0.0, float(n_bins)
        norm = [(pct, _grid_position(v, eval_grid)) for pct, v in norm]
    else:
        x_lo, x_hi = lo, hi

    c_lo = tail_f
    c_hi = 1.0 - tail_f
    anchors: list[tuple[float, float]] = [(x_lo, c_lo)]
    prev_x = x_lo
    prev_c = c_lo

    for pct, v in norm:
        x = min(max(v, x_lo), x_hi)
        c = min(max(pct / 100.0, c_lo), c_hi)
        if x < prev_x:  # defensive monotone repair on x
            x = prev_x
        if c < prev_c:
            c = prev_c
        last_x, last_c = anchors[-1]
        if x == last_x:
            if c > last_c:
                anchors[-1] = (x, c)
        else:
            anchors.append((x, c))
        prev_x, prev_c = anchors[-1]

    last_x, last_c = anchors[-1]
    if x_hi == last_x:
        anchors[-1] = (x_hi, max(last_c, c_hi))
    else:
        anchors.append((x_hi, max(last_c, c_hi)))

    step = (x_hi - x_lo) / n_bins
    out: list[float] = []
    ai = 0
    for j in range(n_bins + 1):
        if j == 0:
            g = x_lo
        elif j == n_bins:
            g = x_hi
        else:
            g = x_lo + j * step
        while ai + 1 < len(anchors) and anchors[ai + 1][0] <= g:
            ai += 1
        x0, c0 = anchors[ai]
        if ai + 1 >= len(anchors):
            c = c0
        else:
            x1, c1 = anchors[ai + 1]
            frac = 0.0 if x1 <= x0 else (g - x0) / (x1 - x0)
            c = c0 + (c1 - c0) * frac
        out.append(min(max(c, 0.0), 1.0))

    # ensure exact endpoints and monotonicity despite float dust
    out[0] = max(out[0], c_lo)
    out[-1] = max(min(out[-1], c_hi), out[0])
    for j in range(1, len(out)):
        if out[j] < out[j - 1]:
            out[j] = out[j - 1]
    return out


def standardize_cdf(
    cdf: Sequence[float],
    max_step: float = NUMERIC_MAX_STEP,
    tol: float = 1e-9,
) -> list[float]:
    """Enforce a maximum single-bin probability mass (``max_step``) on a CDF grid.

    Any bin whose step exceeds ``max_step`` is capped and the excess is spread to
    the nearest neighbouring bins that still have room. Endpoints, monotonicity
    and the total mass are preserved. Raises :class:`GuardrailError` if the input
    is non-monotone or the constraint cannot be satisfied (``max_step * bins``
    below the total mass).
    """
    ms = _finite(max_step, "max_step")
    if ms <= 0.0:
        raise ValueError(f"max_step must be > 0, got {max_step!r}")
    if isinstance(cdf, (str, bytes)) or not isinstance(cdf, Iterable):
        raise ValueError("cdf must be a sequence of numbers")
    vals = [_finite(v, f"cdf[{i}]") for i, v in enumerate(cdf)]
    if len(vals) < 2:
        raise ValueError("cdf must have at least 2 points")
    for i, v in enumerate(vals):
        if v < -tol or v > 1.0 + tol:
            raise GuardrailError(f"cdf[{i}]={v!r} is outside [0, 1]")
    for i in range(len(vals) - 1):
        if vals[i + 1] < vals[i] - tol:
            raise GuardrailError(f"cdf is not monotone non-decreasing at index {i}")
    n = len(vals) - 1
    total = vals[-1] - vals[0]
    if ms * n < total - tol:
        raise GuardrailError(
            f"max_step={ms} is infeasible: {n} bins can hold at most {ms * n} < {total}"
        )

    steps = [max(0.0, vals[i + 1] - vals[i]) for i in range(n)]
    # absorb tiny rounding drift into the largest step so the sum is exact
    drift = total - sum(steps)
    if abs(drift) > 1e-9:
        raise GuardrailError("cdf steps do not sum to the endpoint difference")
    if drift != 0.0:
        j = max(range(n), key=lambda idx: steps[idx])
        steps[j] += drift

    for _ in range(n * 4 + 16):
        idx = -1
        worst = ms + tol
        for i, s in enumerate(steps):
            if s > worst:
                worst = s
                idx = i
        if idx < 0:
            break
        excess = steps[idx] - ms
        steps[idx] = ms
        d = 1
        while excess > tol and d <= n:
            for j in (idx - d, idx + d):
                if excess <= tol:
                    break
                if 0 <= j < n:
                    room = ms - steps[j]
                    if room > 0.0:
                        add = min(room, excess)
                        steps[j] += add
                        excess -= add
            d += 1
        if excess > tol:
            raise GuardrailError("standardize_cdf: no room left to redistribute excess mass")
    else:
        raise GuardrailError("standardize_cdf: did not converge")

    out = [vals[0]]
    for s in steps:
        out.append(out[-1] + s)
    out[-1] = vals[-1]
    # crisp tiny monotonicity after float additions
    for j in range(1, len(out)):
        if out[j] < out[j - 1]:
            out[j] = out[j - 1]
    return out


def validate_numeric(
    cdf: Sequence[float],
    max_step: float = NUMERIC_MAX_STEP,
    tail_mass: float = NUMERIC_TAIL_MASS,
    tol: float = 1e-9,
) -> tuple[bool, list[str]]:
    """Validate a numeric CDF grid: finite, in [0,1], monotone, step cap, edge mass."""
    reasons: list[str] = []
    if isinstance(cdf, (str, bytes)) or not isinstance(cdf, Iterable):
        return False, ["cdf must be a sequence of numbers"]
    items = list(cdf)
    if len(items) < 2:
        return False, ["cdf must have at least 2 points"]
    vals: list[float] = []
    for i, v in enumerate(items):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            reasons.append(f"cdf[{i}] is not a finite number: {v!r}")
        else:
            fv = float(v)
            if fv < -tol or fv > 1.0 + tol:
                reasons.append(f"cdf[{i}]={fv} is outside [0, 1]")
            vals.append(fv)
    if reasons:
        return False, reasons

    for i in range(len(vals) - 1):
        if vals[i + 1] < vals[i] - tol:
            reasons.append(f"cdf is not monotone non-decreasing at index {i} ({vals[i]} -> {vals[i + 1]})")
    max_seen = max(vals[i + 1] - vals[i] for i in range(len(vals) - 1))
    if max_seen > max_step + tol:
        reasons.append(f"max single-bin probability {max_seen:.6f} exceeds {max_step}")
    min_tail = min(tail_mass, 0.005)
    if vals[0] < min_tail - tol:
        reasons.append(f"lower-bound mass {vals[0]:.6f} below minimum {min_tail}")
    if 1.0 - vals[-1] < min_tail - tol:
        reasons.append(f"upper-bound mass {1.0 - vals[-1]:.6f} below minimum {min_tail}")
    return (len(reasons) == 0), reasons


def cdf_to_percentiles(
    cdf: Sequence[float],
    lower: float,
    upper: float,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    grid: Sequence[float] | None = None,
) -> list[tuple[float, float]]:
    """Invert a CDF grid back to percentile points via linear interpolation."""
    lo = _finite(lower, "lower")
    hi = _finite(upper, "upper")
    if not (lo < hi):
        raise ValueError(f"lower ({lo!r}) must be < upper ({hi!r})")
    vals = [_finite(v, f"cdf[{i}]") for i, v in enumerate(cdf)]
    if len(vals) < 2:
        raise ValueError("cdf must have at least 2 points")
    for i in range(len(vals) - 1):
        if vals[i + 1] < vals[i] - 1e-9:
            raise ValueError(f"cdf is not monotone non-decreasing at index {i}")
        if vals[i + 1] - vals[i] > 1.0 + 1e-9:
            raise ValueError(f"cdf[{i + 1}] - cdf[{i}] is out of range")

    n = len(vals) - 1
    if grid is not None:
        eval_grid: Sequence[float] | None = _cdf_grid(grid, lo, hi, n)
        step = 0.0
    else:
        eval_grid = None
        step = (hi - lo) / n
    out: list[tuple[float, float]] = []
    for pct in percentiles:
        p = _finite(pct, "percentile")
        if not (0.0 < p < 100.0):
            raise ValueError(f"percentile must be in (0, 100), got {pct!r}")
        target = p / 100.0
        if target <= vals[0]:
            pos = 0.0
        elif target >= vals[-1]:
            pos = float(n)
        else:
            j = bisect.bisect_left(vals, target)
            if j <= 0:
                pos = 0.0
            else:
                c0, c1 = vals[j - 1], vals[j]
                if c1 <= c0:
                    pos = float(j - 1)
                else:
                    pos = (j - 1) + (target - c0) / (c1 - c0)
        if eval_grid is not None:
            x = _grid_value_at(pos, eval_grid)
        else:
            x = lo + pos * step
        x = min(max(x, lo), hi)
        out.append((float(pct), x))
    return out


def _outcome_count(count: Any, name: str = "inbound_outcome_count") -> int:
    """Validate an inbound outcome count: a positive integer (bool rejected)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"{name} must be a positive integer, got {count!r}")
    return count


def discrete_min_step(inbound_outcome_count: int) -> float:
    """Minimum CDF step for a discrete question: 0.01 / inbound_outcome_count."""
    count = _outcome_count(inbound_outcome_count)
    return DISCRETE_MIN_MASS_RATIO / count


def discrete_api_max_step(inbound_outcome_count: int) -> float:
    """API step ceiling for a discrete question: min(0.59, 0.2 * 200 / count)."""
    count = _outcome_count(inbound_outcome_count)
    if count == 1:
        return 1.0
    scaled = DISCRETE_MAX_PMF * (DISCRETE_DEFAULT_OUTCOME_COUNT / count)
    return min(API_MAX_CDF_STEP, scaled)


def discrete_max_step(
    inbound_outcome_count: int,
    preferred: float = NUMERIC_MAX_STEP,
) -> float:
    """Bot step cap for a discrete question, never above the API ceiling.

    Uses ``min(preferred, api_ceiling)`` when that cap can still hold the full
    unit of probability mass across the ``count`` bins; otherwise relaxes to the
    API ceiling (small counts such as 2-4 outcomes cannot fit under 0.20).
    """
    count = _outcome_count(inbound_outcome_count)
    api_cap = discrete_api_max_step(count)
    if count == 1:
        return 1.0
    pref = _finite(preferred, "preferred")
    if pref <= 0.0:
        raise ValueError(f"preferred must be > 0, got {preferred!r}")
    cap = min(pref, api_cap)
    if cap * count < 1.0 - 1e-12:
        cap = api_cap
    return cap


def validate_discrete_cdf(
    cdf: Sequence[float],
    inbound_outcome_count: int,
    open_lower_bound: bool = False,
    open_upper_bound: bool = False,
    max_step: float | None = None,
    tol: float = 1e-9,
) -> tuple[bool, list[str]]:
    """Validate a scaled-discrete CDF (length inbound_outcome_count + 1)."""
    reasons: list[str] = []
    try:
        count = _outcome_count(inbound_outcome_count)
    except ValueError as exc:
        return False, [str(exc)]
    if isinstance(cdf, (str, bytes)) or not isinstance(cdf, Iterable):
        return False, ["cdf must be a sequence of numbers"]
    items = list(cdf)
    if len(items) != count + 1:
        return False, [f"continuous_cdf must have {count + 1} points, got {len(items)}"]
    vals: list[float] = []
    for i, v in enumerate(items):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            reasons.append(f"cdf[{i}] is not a finite number: {v!r}")
        else:
            fv = float(v)
            if fv < -tol or fv > 1.0 + tol:
                reasons.append(f"cdf[{i}]={fv} is outside [0, 1]")
            vals.append(fv)
    if reasons:
        return False, reasons

    for i in range(len(vals) - 1):
        if vals[i + 1] < vals[i] - tol:
            reasons.append(f"cdf is not monotone non-decreasing at index {i} ({vals[i]} -> {vals[i + 1]})")
    steps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    min_seen = min(steps)
    max_seen = max(steps)
    min_req = discrete_min_step(count)
    if min_seen < min_req - tol:
        reasons.append(
            f"smallest CDF step {min_seen:.8f} is below the minimum {min_req:.8f} "
            f"(0.01 / {count} outcomes)"
        )
    cap = discrete_max_step(count) if max_step is None else _finite(max_step, "max_step")
    if max_seen > cap + tol:
        reasons.append(f"largest CDF step {max_seen:.6f} exceeds max_step {cap:.6f}")
    if open_lower_bound is False:
        if abs(vals[0] - 0.0) > tol:
            reasons.append(f"closed lower bound requires continuous_cdf[0] == 0.0, got {vals[0]!r}")
    elif vals[0] < 0.001 - tol:
        reasons.append(f"open lower bound requires continuous_cdf[0] >= 0.001, got {vals[0]!r}")
    if open_upper_bound is False:
        if abs(vals[-1] - 1.0) > tol:
            reasons.append(f"closed upper bound requires continuous_cdf[-1] == 1.0, got {vals[-1]!r}")
    elif vals[-1] > 0.999 + tol:
        reasons.append(f"open upper bound requires continuous_cdf[-1] <= 0.999, got {vals[-1]!r}")
    return (len(reasons) == 0), reasons


def guard_discrete_cdf(
    pairs: Sequence[tuple[float, float]],
    *,
    lower: float,
    upper: float,
    inbound_outcome_count: int,
    nominal_min: float | None = None,
    nominal_max: float | None = None,
    open_lower_bound: bool = False,
    open_upper_bound: bool = False,
    w: float = NUMERIC_W,
    max_step: float | None = None,
    tail_mass: float = NUMERIC_TAIL_MASS,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Guardrail pipeline for a scaled discrete question (finite numeric scale).

    Same percentile widening as numeric, but the CDF grid has
    ``inbound_outcome_count + 1`` points over the continuous range
    ``[lower, upper]`` (each point sits on an outcome bucket edge) and the step
    limits scale with the outcome count. When ``grid`` is given (the question's
    ``continuous_range`` for a log-scaled question with a non-null
    ``zero_point``), the CDF is sampled at those locations instead of on a
    uniform grid. Endpoints follow the open/closed bound rules; the CDF is
    standardized to the discrete max-step cap and validated.
    """
    count = _outcome_count(inbound_outcome_count)
    lo = _finite(lower, "lower")
    hi = _finite(upper, "upper")
    if not (lo < hi):
        raise ValueError(f"lower ({lo!r}) must be < upper ({hi!r})")
    clip_lo = lo if nominal_min is None else _finite(nominal_min, "nominal_min")
    clip_hi = hi if nominal_max is None else _finite(nominal_max, "nominal_max")
    if clip_lo > clip_hi:
        raise ValueError(f"nominal_min ({clip_lo!r}) must be <= nominal_max ({clip_hi!r})")
    cap = discrete_max_step(count) if max_step is None else _finite(max_step, "max_step")
    min_req = discrete_min_step(count)
    tail_f = _finite(tail_mass, "tail_mass")
    if not (0.0 <= tail_f < 0.5):
        raise ValueError(f"tail_mass must be in [0, 0.5), got {tail_mass!r}")

    widened = widen_percentiles(pairs, w=w, lower=clip_lo, upper=clip_hi)
    raw_cdf = cdf_from_percentiles(
        widened, lo, hi, n_bins=count, tail_mass=tail_f, grid=grid
    )
    cdf = list(raw_cdf)
    if not open_lower_bound:
        cdf[0] = 0.0
    if not open_upper_bound:
        cdf[-1] = 1.0
    for i in range(1, len(cdf)):
        if cdf[i] < cdf[i - 1]:
            cdf[i] = cdf[i - 1]
    if cdf[-1] < cdf[0]:
        cdf[-1] = cdf[0]
    raw_max_step = max(cdf[i + 1] - cdf[i] for i in range(len(cdf) - 1))
    cdf = standardize_cdf(cdf, max_step=cap)
    ok, reasons = validate_discrete_cdf(
        cdf, count, open_lower_bound, open_upper_bound, max_step=cap
    )
    if not ok:
        raise GuardrailError("discrete CDF guardrail validation failed: " + "; ".join(reasons))
    final_pct = cdf_to_percentiles(cdf, lo, hi, percentiles=percentiles, grid=grid)
    after_max_step = max(cdf[i + 1] - cdf[i] for i in range(len(cdf) - 1))
    audit = {
        "raw": [[p, v] for p, v in _percentile_pairs(pairs)],
        "w": _finite(w, "w"),
        "widened_percentiles": [[p, v] for p, v in widened],
        "lower": lo,
        "upper": hi,
        "nominal_min": clip_lo,
        "nominal_max": clip_hi,
        "n_bins": count,
        "inbound_outcome_count": count,
        "tail_mass": tail_f,
        "min_step_limit": min_req,
        "max_step_limit": cap,
        "max_step_before_standardize": raw_max_step,
        "max_step_after": after_max_step,
        "standardized": raw_max_step > cap + 1e-12,
        **({"log_scale": True} if grid is not None else {}),
        "cdf_first": cdf[0],
        "cdf_last": cdf[-1],
        "final": [[p, v] for p, v in final_pct],
    }
    return {
        "percentiles": widened,
        "final_percentiles": final_pct,
        "cdf": cdf,
        "audit": audit,
    }


def guard_numeric(
    pairs: Sequence[tuple[float, float]],
    lower: float,
    upper: float,
    w: float = NUMERIC_W,
    n_bins: int = NUMERIC_BINS,
    max_step: float = NUMERIC_MAX_STEP,
    tail_mass: float = NUMERIC_TAIL_MASS,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Full numeric guardrail pipeline.

    1. widen percentiles about the median (tail widening, w = 1.25) and clip to bounds
    2. sample the CDF on a 201-point grid with ``tail_mass`` outside each bound
    3. standardize the CDF so no single bin carries more than ``max_step`` mass
    4. validate (finite, monotone, step cap, edge mass) - raise on failure
    5. invert the standardized CDF back to percentiles for reporting

    When ``grid`` is given (the question's ``continuous_range`` for a
    log-scaled question with a non-null ``zero_point``), step 2 samples the CDF
    at those locations instead of on a uniform grid over [lower, upper].

    Returns a dict: ``percentiles`` (widened input), ``final_percentiles``
    (from the standardized CDF), ``cdf`` (201 floats) and ``audit``.
    """
    widened = widen_percentiles(pairs, w=w, lower=lower, upper=upper)
    raw_cdf = cdf_from_percentiles(
        widened, lower, upper, n_bins=n_bins, tail_mass=tail_mass, grid=grid
    )
    raw_max_step = max(raw_cdf[i + 1] - raw_cdf[i] for i in range(len(raw_cdf) - 1))
    cdf = standardize_cdf(raw_cdf, max_step=max_step)
    ok, reasons = validate_numeric(cdf, max_step=max_step, tail_mass=tail_mass)
    if not ok:
        raise GuardrailError("numeric guardrail validation failed: " + "; ".join(reasons))
    final_pct = cdf_to_percentiles(cdf, lower, upper, percentiles=percentiles, grid=grid)
    after_max_step = max(cdf[i + 1] - cdf[i] for i in range(len(cdf) - 1))
    audit = {
        "raw": [[p, v] for p, v in _percentile_pairs(pairs)],
        "w": _finite(w, "w"),
        "widened_percentiles": [[p, v] for p, v in widened],
        "lower": _finite(lower, "lower"),
        "upper": _finite(upper, "upper"),
        "n_bins": n_bins,
        "tail_mass": _finite(tail_mass, "tail_mass"),
        "max_step_limit": _finite(max_step, "max_step"),
        "max_step_before_standardize": raw_max_step,
        "max_step_after": after_max_step,
        "standardized": raw_max_step > max_step + 1e-12,
        **({"log_scale": True} if grid is not None else {}),
        "cdf_first": cdf[0],
        "cdf_last": cdf[-1],
        "final": [[p, v] for p, v in final_pct],
    }
    return {
        "percentiles": widened,
        "final_percentiles": final_pct,
        "cdf": cdf,
        "audit": audit,
    }
