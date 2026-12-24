"""Equal-weight forecast aggregation (pure Python 3 stdlib, offline).

Supported aggregation methods
-----------------------------
binary                ``linear_pool``   arithmetic mean
                      ``log_pool``      equal-weight log-opinion pool: sigmoid(mean(logit(p)))
                      ``median_pool``   median
multiple choice       ``aggregate_mc``  linear (mean of normalized vectors), log (normalized
                                        geometric mean) or median, renormalized to sum to 1
numeric (CDF)         ``aggregate_numeric`` pointwise mean or median of CDF grids sampled on
                                        the same uniform grid, then inverse-CDF to percentiles
scaled discrete       same CDF-grid pool as numeric with ``n_bins = inbound_outcome_count``
                      (the discrete question is a finite numeric scale)

Robust v2 candidates (opt-in through main.py --binary-aggregate / --numeric-aggregate)
---------------------------------------------------------------------------------------
binary                ``trimmed_log_pool``    equal-weight log-odds pool that drops a model
                                              whose logit is far from the median logit (n >= 3)
                      ``adaptive_binary_pool`` trimmed log-odds pool + disagreement-calibrated
                                              logit shrink (single model, 2-model conflict, sd)
                      ``binary_candidates``   shadow record with every candidate aggregate
numeric (CDF)         ``robust_numeric_pool`` drops a far-median model (n >= 3), pools the kept
                                              CDF grids, then applies guard_numeric(w=1.25)
                      ``trim_numeric_outliers`` shared far-median model trimmer used by the
                                              numeric and scaled-discrete robust pools

The architecture keeps aggregation deliberately simple (equal weights, no
stacker, no judge, no extremizer). Guardrails are applied to the aggregated
result afterwards, in a separate step (see ``guardrails.py``).
"""

from __future__ import annotations

import math
import os
import statistics
import sys
from typing import Any, Iterable, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:  # allow importing the sibling module from any cwd
    sys.path.insert(0, _HERE)

from guardrails import (  # noqa: E402
    DEFAULT_PERCENTILES,
    NUMERIC_BINS,
    NUMERIC_TAIL_MASS,
    NUMERIC_W,
    cdf_from_percentiles,
    cdf_to_percentiles,
    guard_numeric,
    logit,
    sigmoid,
)

__all__ = [
    "linear_pool",
    "log_pool",
    "median_pool",
    "aggregate_binary",
    "aggregate_mc",
    "aggregate_cdf",
    "aggregate_numeric",
    "TRIM_MAX_DEV",
    "TRIM_MAD_MULT",
    "SINGLE_MODEL_SHRINK",
    "CONFLICT_MAX_DEV",
    "CONFLICT_SHRINK",
    "DISAGREE_SD_START",
    "DISAGREE_SLOPE",
    "NUMERIC_TRIM_MULT",
    "trimmed_log_pool",
    "adaptive_binary_pool",
    "binary_candidates",
    "robust_numeric_pool",
    "trim_numeric_outliers",
]

# Robust v2 candidate defaults
TRIM_MAX_DEV = 2.0
TRIM_MAD_MULT = 3.5
SINGLE_MODEL_SHRINK = 0.80
CONFLICT_MAX_DEV = 2.0
CONFLICT_SHRINK = 0.75
DISAGREE_SD_START = 1.0
DISAGREE_SLOPE = 0.15
NUMERIC_TRIM_MULT = 1.0

PROB_EPS = 1e-12
BINARY_METHODS = ("linear", "log", "median")
VECTOR_METHODS = ("linear", "log", "median")
CDF_METHODS = ("mean", "median")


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


def _weight(value: Any, name: str) -> float:
    out = _finite(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return out


def _binary_predictions(predictions: Any) -> list[float]:
    if isinstance(predictions, (str, bytes)) or not isinstance(predictions, Iterable):
        raise ValueError("predictions must be a sequence of probabilities")
    out = [_prob(p, f"predictions[{i}]") for i, p in enumerate(predictions)]
    if not out:
        raise ValueError("predictions must not be empty")
    return out


def _distribution_list(distributions: Any, name: str = "distributions") -> list[list[float]]:
    if isinstance(distributions, (str, bytes)) or not isinstance(distributions, Iterable):
        raise ValueError(f"{name} must be a sequence of distributions")
    out: list[list[float]] = []
    for j, dist in enumerate(distributions):
        if isinstance(dist, (str, bytes)) or not isinstance(dist, Iterable):
            raise ValueError(f"{name}[{j}] must be a sequence of probabilities")
        vec = [_weight(x, f"{name}[{j}][{i}]") for i, x in enumerate(dist)]
        if not vec:
            raise ValueError(f"{name}[{j}] must not be empty")
        out.append(vec)
    if not out:
        raise ValueError(f"{name} must not be empty")
    k = len(out[0])
    for j, vec in enumerate(out):
        if len(vec) != k:
            raise ValueError(f"{name}[{j}] has {len(vec)} entries, expected {k}")
    return out


def _normalize(vec: Sequence[float]) -> list[float]:
    total = sum(vec)
    if total <= 0.0:
        return [1.0 / len(vec)] * len(vec)
    return [x / total for x in vec]


# ---------------------------------------------------------------------------
# Binary aggregation
# ---------------------------------------------------------------------------


def linear_pool(predictions: Sequence[float]) -> float:
    """Equal-weight linear pool: arithmetic mean of probabilities."""
    preds = _binary_predictions(predictions)
    return sum(preds) / len(preds)


def _symmetric_logit(p: float, eps: float) -> float:
    """Logit with exact symmetric clipping: ``0 -> -L`` and ``1 -> +L``."""
    edge = math.log(eps / (1.0 - eps))  # negative
    if p <= eps:
        return edge
    if p >= 1.0 - eps:
        return -edge
    return math.log(p / (1.0 - p))


def log_pool(predictions: Sequence[float], eps: float = PROB_EPS) -> float:
    """Equal-weight log-opinion pool: ``sigmoid(mean(logit(p_i)))``.

    Zero and one are clipped symmetrically to ``[eps, 1 - eps]`` so the pool
    stays finite and ``log_pool([0.0, 1.0])`` is exactly 0.5.
    """
    preds = _binary_predictions(predictions)
    eps_f = _finite(eps, "eps")
    if not (0.0 < eps_f < 0.5):
        raise ValueError(f"eps must be in (0, 0.5), got {eps!r}")
    total = sum(_symmetric_logit(p, eps_f) for p in preds)
    return sigmoid(total / len(preds))


def median_pool(predictions: Sequence[float]) -> float:
    """Median of probabilities (plain median; even count -> mean of middle two)."""
    preds = _binary_predictions(predictions)
    return float(statistics.median(preds))


def aggregate_binary(predictions: Sequence[float], method: str = "linear") -> float:
    """Aggregate binary forecasts with ``method`` in ``{"linear", "log", "median"}``."""
    if method == "linear":
        return linear_pool(predictions)
    if method == "log":
        return log_pool(predictions)
    if method == "median":
        return median_pool(predictions)
    raise ValueError(f"unknown binary aggregation method: {method!r}")


# ---------------------------------------------------------------------------
# Multiple-choice aggregation (probability vectors; discrete questions use the
# CDF grid pool below with n_bins = inbound_outcome_count)
# ---------------------------------------------------------------------------


def aggregate_mc(distributions: Sequence[Sequence[float]], method: str = "linear") -> list[float]:
    """Aggregate equal-length probability vectors and renormalize to sum to 1.

    ``linear``: mean of the normalized input vectors.
    ``log``:    normalized geometric mean, ``q_i proportional to exp(mean_j log(max(p_ji, eps)))``.
    ``median``: element-wise median of the normalized input vectors.
    """
    dists = _distribution_list(distributions)
    if method not in VECTOR_METHODS:
        raise ValueError(f"unknown distribution aggregation method: {method!r}")
    m = len(dists)
    k = len(dists[0])
    norm = [_normalize(d) for d in dists]

    if method == "linear":
        q = [sum(d[i] for d in norm) / m for i in range(k)]
    elif method == "log":
        logs = []
        for i in range(k):
            logs.append(sum(math.log(max(d[i], PROB_EPS)) for d in norm) / m)
        top = max(logs)
        q = [math.exp(x - top) for x in logs]
    else:  # median
        q = [float(statistics.median(d[i] for d in norm)) for i in range(k)]
    return _normalize(q)


# ---------------------------------------------------------------------------
# Numeric CDF aggregation
# ---------------------------------------------------------------------------


def _cdf_grids(grids: Any) -> list[list[float]]:
    if isinstance(grids, (str, bytes)) or not isinstance(grids, Iterable):
        raise ValueError("grids must be a sequence of CDF grids")
    out: list[list[float]] = []
    for j, grid in enumerate(grids):
        if isinstance(grid, (str, bytes)) or not isinstance(grid, Iterable):
            raise ValueError(f"grids[{j}] must be a sequence of CDF values")
        vals = [_finite(v, f"grids[{j}][{i}]") for i, v in enumerate(grid)]
        if len(vals) < 2:
            raise ValueError(f"grids[{j}] must have at least 2 points")
        for i, v in enumerate(vals):
            if v < 0.0 or v > 1.0 + 1e-12:
                raise ValueError(f"grids[{j}][{i}]={v} is outside [0, 1]")
        for i in range(len(vals) - 1):
            if vals[i + 1] < vals[i] - 1e-9:
                raise ValueError(f"grids[{j}] is not monotone non-decreasing at index {i}")
        out.append(vals)
    if not out:
        raise ValueError("grids must not be empty")
    n = len(out[0])
    for j, g in enumerate(out):
        if len(g) != n:
            raise ValueError(f"grids[{j}] has {len(g)} points, expected {n}")
    return out


def aggregate_cdf(grids: Sequence[Sequence[float]], method: str = "mean") -> list[float]:
    """Pointwise mean (or median) of equal-length CDF grids.

    A mean/median of monotone CDFs on the same grid is monotone and keeps the
    same endpoints; a tiny monotone repair guards against float dust.
    """
    gs = _cdf_grids(grids)
    if method not in CDF_METHODS:
        raise ValueError(f"unknown CDF aggregation method: {method!r}")
    m = len(gs)
    n = len(gs[0])
    if method == "mean":
        cdf = [sum(g[i] for g in gs) / m for i in range(n)]
    else:
        cdf = [float(statistics.median(g[i] for g in gs)) for i in range(n)]
    for i in range(1, n):
        if cdf[i] < cdf[i - 1]:
            cdf[i] = cdf[i - 1]
    return cdf


def aggregate_numeric(
    distributions: Sequence[Sequence[tuple[float, float]]],
    lower: float,
    upper: float,
    n_bins: int = NUMERIC_BINS,
    tail_mass: float = NUMERIC_TAIL_MASS,
    method: str = "mean",
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Aggregate numeric percentile distributions by averaging their CDF grids.

    Each input is ``[(percentile, value), ...]`` (e.g. P10, P20, P40, P60, P80,
    P90). Every distribution is converted to a CDF grid on the same uniform grid
    over ``[lower, upper]``, the grids are averaged (or median-combined), and the
    combined CDF is inverted back to percentiles. ``grid`` passes an explicit
    CDF evaluation grid (a log-scaled question's ``continuous_range``) to the
    CDF builders instead of the uniform grid.

    Returns ``{"percentiles": [(pct, value), ...], "cdf": [...],
    "distributions": n, "method": method}``.
    """
    if isinstance(distributions, (str, bytes)) or not isinstance(distributions, Iterable):
        raise ValueError("distributions must be a sequence of percentile sets")
    dist_list = list(distributions)
    if not dist_list:
        raise ValueError("distributions must not be empty")
    grids = [
        cdf_from_percentiles(d, lower, upper, n_bins=n_bins, tail_mass=tail_mass, grid=grid)
        for d in dist_list
    ]
    avg = aggregate_cdf(grids, method=method)
    pct = cdf_to_percentiles(avg, lower, upper, percentiles=percentiles, grid=grid)
    return {
        "percentiles": pct,
        "cdf": avg,
        "distributions": len(dist_list),
        "method": method,
    }


# ---------------------------------------------------------------------------
# Robust v2 candidates: outlier-trimmed log-odds pool + adaptive binary pool
# ---------------------------------------------------------------------------


def _logit_list(predictions: Sequence[float]) -> list[float]:
    return [logit(_prob(p, f"predictions[{i}]")) for i, p in enumerate(predictions)]


def _median_abs_dev(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    med = statistics.median(values)
    return statistics.median([abs(v - med) for v in values])


def trimmed_log_pool(
    predictions: Sequence[float],
    *,
    max_dev: float = TRIM_MAX_DEV,
    mad_mult: float = TRIM_MAD_MULT,
) -> tuple[float, dict[str, Any]]:
    """Outlier-trimmed equal-weight log-odds pool.

    For n <= 2 no trimming is possible: the plain log-odds pool is returned.
    For n >= 3 a model is dropped when its logit lies further than
    ``max(max_dev, mad_mult * 1.4826 * MAD)`` from the median logit. At least
    one model always survives. Returns ``(pooled_probability, audit)``.

    Note: hard trimming is discontinuous at the threshold, so the pool is not
    monotone in a single prediction around that boundary (documented in the
    audit; the plain median pool is the monotone alternative).
    """
    ls = _logit_list(predictions)
    n = len(ls)
    if n == 0:
        raise ValueError("predictions must not be empty")
    if n <= 2:
        med = statistics.median(ls)
        pooled_logit = sum(ls) / n
        kept_idx = list(range(n))
        dropped_idx: list[int] = []
        threshold = None
        mad = _median_abs_dev(ls)
    else:
        med = statistics.median(ls)
        mad = _median_abs_dev(ls)
        threshold = max(float(max_dev), float(mad_mult) * 1.4826 * mad)
        kept_idx = [i for i, l in enumerate(ls) if abs(l - med) <= threshold]
        dropped_idx = [i for i, l in enumerate(ls) if abs(l - med) > threshold]
        if not kept_idx:
            kept_idx = [min(range(n), key=lambda i: abs(ls[i] - med))]
        pooled_logit = sum(ls[i] for i in kept_idx) / len(kept_idx)
    out = sigmoid(pooled_logit)
    audit = {
        "method": "trimmed_log",
        "n": n,
        "logits": ls,
        "median_logit": med,
        "mad_logit": mad,
        "threshold": threshold,
        "kept": kept_idx,
        "dropped": dropped_idx,
        "pooled_logit": pooled_logit,
        "value": out,
    }
    return out, audit


def adaptive_binary_pool(predictions: Sequence[float]) -> tuple[float, dict[str, Any]]:
    """Calibrated log-odds pool (candidate v2 binary aggregator).

    * n == 1: logit shrink by ``SINGLE_MODEL_SHRINK`` (no redundancy).
    * n == 2: log-odds pool; a gap above ``CONFLICT_MAX_DEV`` shrinks by
      ``CONFLICT_SHRINK``.
    * n >= 3: trimmed log-odds pool; kept-logit sd beyond ``DISAGREE_SD_START``
      adds the shrink ``1 / (1 + DISAGREE_SLOPE * (sd - start))``.

    The result is the ``evidence`` value; ``guard_binary`` (lambda 0.90,
    base-rate anchor 2.5, clamp [0.03, 0.97]) still runs after it.
    """
    ls = _logit_list(predictions)
    n = len(ls)
    if n == 0:
        raise ValueError("predictions must not be empty")
    audit: dict[str, Any] = {"method": "adaptive", "n": n, "logits": ls}
    if n == 1:
        shrink = SINGLE_MODEL_SHRINK
        out = sigmoid(shrink * ls[0])
        audit.update({"path": "single", "shrink": shrink, "value": out})
        return out, audit

    _, trim_audit = trimmed_log_pool(predictions)
    pooled_logit = float(trim_audit["pooled_logit"])
    kept_logits = [ls[i] for i in trim_audit["kept"]]
    sd = statistics.stdev(kept_logits) if len(kept_logits) >= 2 else 0.0
    shrink = 1.0
    if n == 2:
        gap = abs(ls[0] - ls[1])
        if gap > CONFLICT_MAX_DEV:
            shrink = CONFLICT_SHRINK
        audit.update({"path": "two", "gap": gap, "shrink": shrink})
    else:
        if sd > DISAGREE_SD_START:
            shrink = 1.0 / (1.0 + DISAGREE_SLOPE * (sd - DISAGREE_SD_START))
        audit.update(
            {
                "path": "three_plus",
                "sd": sd,
                "shrink": shrink,
                "kept": trim_audit["kept"],
                "dropped": trim_audit["dropped"],
            }
        )
    out = sigmoid(shrink * pooled_logit)
    audit["value"] = out
    return out, audit


def binary_candidates(predictions: Sequence[float]) -> dict[str, float]:
    """Shadow record: every candidate binary aggregate for the same forecasts."""
    preds = [_prob(p, f"predictions[{i}]") for i, p in enumerate(predictions)]
    if not preds:
        return {}
    out: dict[str, float] = {
        "linear": linear_pool(preds),
        "median": median_pool(preds),
        "log": log_pool(preds),
    }
    trimmed, _ = trimmed_log_pool(preds)
    adaptive, _ = adaptive_binary_pool(preds)
    out["trimmed_log"] = trimmed
    out["adaptive"] = adaptive
    out["logit_sd"] = statistics.stdev(_logit_list(preds)) if len(preds) >= 2 else 0.0
    out["n"] = len(preds)
    return out


# ---------------------------------------------------------------------------
# Robust v2 numeric candidate: drop a far-median model, then mean-CDF pool
# ---------------------------------------------------------------------------


def robust_numeric_pool(
    distributions: Sequence[Sequence[tuple[float, float]]],
    lower: float,
    upper: float,
    *,
    trim_mult: float = NUMERIC_TRIM_MULT,
    w: float = NUMERIC_W,
    method: str = "mean",
    n_bins: int = NUMERIC_BINS,
    tail_mass: float = NUMERIC_TAIL_MASS,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Outlier-trimmed numeric CDF pool followed by the standard guardrail.

    When n >= 3, a model is dropped if its median (midpoint of P40/P60) lies
    further than ``trim_mult x median(P90-P10)`` from the median of the model
    medians. The kept models are pooled by ``method`` (``mean`` or ``median``),
    inverted to percentiles and passed through ``guardrails.guard_numeric``
    with ``w`` (default 1.25). ``grid`` is an optional explicit CDF evaluation
    grid (a log-scaled question's ``continuous_range``).

    Returns the ``guard_numeric`` result keys plus ``kept``, ``dropped``,
    ``method`` and ``audit["trim"]``.
    """
    dist_list = list(distributions)
    if not dist_list:
        raise ValueError("distributions must not be empty")
    kept, dropped, trim_audit = trim_numeric_outliers(dist_list, trim_mult=trim_mult)
    kept_rows = [dist_list[i] for i in kept]
    pooled = aggregate_numeric(
        kept_rows, lower, upper, n_bins=n_bins, tail_mass=tail_mass,
        method=method, percentiles=percentiles, grid=grid,
    )
    guarded = guard_numeric(
        pooled["percentiles"], lower, upper, w=w, n_bins=n_bins,
        tail_mass=tail_mass, percentiles=percentiles, grid=grid,
    )
    out = dict(guarded)
    out["audit"] = dict(guarded["audit"])
    out["audit"]["trim"] = trim_audit
    out["kept"] = kept
    out["dropped"] = dropped
    out["method"] = method
    return out


def trim_numeric_outliers(
    distributions: Sequence[Sequence[tuple[float, float]]],
    *,
    trim_mult: float = NUMERIC_TRIM_MULT,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Pick far-median numeric distributions to drop (n >= 3 only).

    A model is dropped if its median (midpoint of P40/P60) lies further than
    ``trim_mult x median(P90-P10)`` from the median of the model medians.
    Returns ``(kept_indices, dropped_indices, audit)``.
    """
    dist_list = list(distributions)
    if not dist_list:
        raise ValueError("distributions must not be empty")
    meds: list[float] = []
    widths: list[float] = []
    for pairs in dist_list:
        items = list(pairs)
        vals = {float(p): float(v) for p, v in items}
        if 40.0 in vals and 60.0 in vals:
            meds.append(0.5 * (vals[40.0] + vals[60.0]))
        else:
            ordered = sorted(vals.values())
            meds.append(ordered[len(ordered) // 2])
        if 10.0 in vals and 90.0 in vals:
            widths.append(max(abs(vals[90.0] - vals[10.0]), 1e-12))
        else:
            widths.append(1.0)
    n = len(meds)
    med_of_med = statistics.median(meds)
    width_med = statistics.median(widths)
    if n >= 3 and trim_mult is not None and trim_mult > 0:
        threshold: float | None = float(trim_mult) * width_med
        kept = [i for i in range(n) if abs(meds[i] - med_of_med) <= threshold]
        if not kept:
            kept = [min(range(n), key=lambda i: abs(meds[i] - med_of_med))]
    else:
        threshold = None
        kept = list(range(n))
    dropped = [i for i in range(n) if i not in kept]
    audit = {
        "medians": meds,
        "widths": widths,
        "median_of_medians": med_of_med,
        "median_width": width_med,
        "threshold": threshold,
        "kept": kept,
        "dropped": dropped,
    }
    return kept, dropped, audit
