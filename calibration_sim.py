"""Offline synthetic calibration benchmark for the FutureEval 2027 bot scaffold.

Pure Python 3 standard library only. Deterministic given ``seed``; no network,
no files written, no tokens.

The benchmark draws a fixed-size synthetic question set (50 by default) with
three question types and compares two forecasters on exactly the same
questions and outcomes:

  raw       the uncalibrated forecasts produced by the generator
  guarded   the same forecasts passed through ``guardrails.py`` default settings
            (binary: lambda=0.90, clamp [0.03, 0.97], 2.5-logit base-rate
            anchor; multiple choice: eps=0.05 smoothing, 0.01 floor, 0.97 cap;
            numeric: tail widening w=1.25, 201-point CDF with 1% tail mass,
            max bin 0.20, standardized)

Scoring rules (means over the synthetic questions):
  binary           Brier score (lower is better) and log score ln p (higher)
  multiple choice  log score ln q[outcome] (higher) and multiclass Brier (lower)
  numeric          CRPS on the 201-point CDF grid (lower) and log bin
                   probability ln(CDF[j+1] - CDF[j]) for the outcome bin (higher)

Every metric is reported twice:
  realized   scored against the single sampled outcome of each question
  expected   scored against the generator's true resolution distribution
             (exact for binary / multiple choice; 25-point quantile
             quadrature of the truncated normal for numeric). With only 50
             questions the realized outcome noise is large, so the expected
             score is the stable comparison of the two forecasters.

Synthetic generator (overconfident by construction, mirroring the observed
failure mode of unguarded LLM forecasters):
  binary           p_true ~ U(0.04, 0.96); outcome ~ Bernoulli(p_true);
                   logit(p_raw) = 1.9 * logit(p_true) + N(0, 0.30);
                   anchor base rate p0 = sigmoid(N(0, 0.5))
  multiple choice  K ~ U{3..6}; p_true ~ Dirichlet(1.2);
                   raw probs proportional to p_true^1.9 * LogNormal(0, 0.25)
  numeric          range [0, U] with U in {10, 100, 1000};
                   truth ~ Normal(mu, sigma) truncated to the range with
                   mu ~ U(0.15, 0.85) * U and sigma ~ U(0.06, 0.18) * U;
                   forecaster median = mu + N(0, 0.5 sigma) and too-narrow
                   spread 0.5 sigma; percentiles P10..P90 fed to the guardrail.

Run:
    python3 calibration_sim.py            # human-readable report
    python3 calibration_sim.py --json     # JSON result
    python3 calibration_sim.py --seed 7 --n 200
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from statistics import NormalDist
from typing import Any, Mapping, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:  # allow importing the sibling module from any cwd
    sys.path.insert(0, _HERE)

from guardrails import (  # noqa: E402
    BASE_RATE_MAX_DEV,
    BINARY_HI,
    BINARY_LO,
    DEFAULT_PERCENTILES,
    LAMBDA_BINARY,
    MC_EPS,
    MC_FLOOR,
    MC_HI,
    NUMERIC_BINS,
    NUMERIC_MAX_STEP,
    NUMERIC_TAIL_MASS,
    NUMERIC_W,
    cdf_from_percentiles,
    guard_binary,
    guard_mc,
    guard_numeric,
    logit,
    sigmoid,
)

__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_COUNTS",
    "TOTAL_QUESTIONS",
    "GENERATOR_VERSION",
    "LOG_FLOOR",
    "binary_brier",
    "binary_log_score",
    "expected_binary_brier",
    "expected_binary_log_score",
    "multi_choice_log_score",
    "multi_choice_brier",
    "expected_multi_choice_log_score",
    "expected_multi_choice_brier",
    "numeric_crps",
    "numeric_log_score",
    "expected_numeric_crps",
    "expected_numeric_log_score",
    "generate_binary_questions",
    "generate_mc_questions",
    "generate_numeric_questions",
    "run_benchmark",
    "format_report",
    "main",
]

DEFAULT_SEED = 20261228
DEFAULT_COUNTS: dict[str, int] = {"binary": 20, "multiple_choice": 15, "numeric": 15}
TOTAL_QUESTIONS = 50
GENERATOR_VERSION = "cal-sim-v2"

LOG_FLOOR = 1e-12

# Generator knobs (module constants so the benchmark is reproducible)
BINARY_OVERCONFIDENCE = 1.9
BINARY_NOISE_SD = 0.30
BINARY_P_TRUE_MIN = 0.04
BINARY_P_TRUE_MAX = 0.96
BINARY_BASE_RATE_LOGIT_SD = 0.5

MC_DIRICHLET_ALPHA = 1.2
MC_OVERCONFIDENCE = 1.9
MC_NOISE_SD = 0.25

NUMERIC_RANGES = (10.0, 100.0, 1000.0)
NUMERIC_MEDIAN_ERROR_SD = 0.5   # in units of the true sigma
NUMERIC_RAW_SPREAD = 0.5        # raw forecast sigma as a fraction of true sigma
NUMERIC_EXPECTATION_POINTS = 25  # quantile quadrature points for expected score

GUARDRAIL_DEFAULTS = {
    "binary_lambda": LAMBDA_BINARY,
    "binary_clamp": [BINARY_LO, BINARY_HI],
    "binary_anchor_logit": BASE_RATE_MAX_DEV,
    "mc_eps": MC_EPS,
    "mc_floor": MC_FLOOR,
    "mc_hi": MC_HI,
    "numeric_w": NUMERIC_W,
    "numeric_bins": NUMERIC_BINS,
    "numeric_max_step": NUMERIC_MAX_STEP,
    "numeric_tail_mass": NUMERIC_TAIL_MASS,
}

_NORMAL = NormalDist()


# ---------------------------------------------------------------------------
# Scoring rules: realized (against one sampled outcome)
# ---------------------------------------------------------------------------


def _clip_prob(p: float) -> float:
    return min(max(float(p), LOG_FLOOR), 1.0 - LOG_FLOOR)


def binary_brier(p: float, outcome: int | float) -> float:
    """Brier score ``(p - outcome)^2`` for a binary forecast (lower is better)."""
    return (float(p) - float(outcome)) ** 2


def binary_log_score(p: float, outcome: int | float) -> float:
    """Log score ``ln p`` if the outcome is 1 else ``ln(1 - p)`` (higher is better)."""
    q = _clip_prob(p)
    if outcome:
        return math.log(q)
    return math.log(1.0 - q)


def multi_choice_log_score(probs: Sequence[float], outcome_index: int) -> float:
    """Log score ``ln q[outcome]`` for a multiple-choice vector (higher is better)."""
    return math.log(_clip_prob(probs[int(outcome_index)]))


def multi_choice_brier(probs: Sequence[float], outcome_index: int) -> float:
    """Multiclass Brier score ``sum_i (q_i - 1{i == outcome})^2`` (lower is better)."""
    idx = int(outcome_index)
    return sum((float(p) - (1.0 if i == idx else 0.0)) ** 2 for i, p in enumerate(probs))


def _bin_index(value: float, lower: float, upper: float, n_bins: int) -> int:
    width = (upper - lower) / n_bins
    if value <= lower:
        return 0
    if value >= upper:
        return n_bins - 1
    j = int((value - lower) / width)
    return min(max(j, 0), n_bins - 1)


def numeric_crps(cdf: Sequence[float], value: float, lower: float, upper: float) -> float:
    """CRPS from a 201-point CDF grid, approximated on the same grid.

    ``CRPS = integral (F(x) - 1{x >= value})^2 dx`` evaluated with the midpoint
    rule over the ``n = len(cdf) - 1`` uniform bins of width ``(upper - lower) / n``.
    Lower is better; a point mass at the outcome scores 0.
    """
    n = len(cdf) - 1
    if n < 1:
        raise ValueError("cdf must have at least 2 points")
    width = (float(upper) - float(lower)) / n
    y = min(max(float(value), float(lower)), float(upper))
    total = 0.0
    for j in range(n):
        mid = float(lower) + (j + 0.5) * width
        f_mid = 0.5 * (float(cdf[j]) + float(cdf[j + 1]))
        h = 1.0 if y <= mid else 0.0
        total += (f_mid - h) ** 2
    return width * total


def numeric_log_score(cdf: Sequence[float], value: float, lower: float, upper: float) -> float:
    """Log probability of the CDF bin containing ``value`` (higher is better)."""
    n = len(cdf) - 1
    if n < 1:
        raise ValueError("cdf must have at least 2 points")
    j = _bin_index(float(value), float(lower), float(upper), n)
    mass = float(cdf[j + 1]) - float(cdf[j])
    return math.log(max(mass, LOG_FLOOR))


# ---------------------------------------------------------------------------
# Scoring rules: expected (against the generator's true distribution)
# ---------------------------------------------------------------------------


def expected_binary_log_score(p: float, p_true: float) -> float:
    """``p_true ln p + (1 - p_true) ln(1 - p)``: expected log score (higher better)."""
    q = _clip_prob(p)
    t = min(max(float(p_true), 0.0), 1.0)
    return t * math.log(q) + (1.0 - t) * math.log(1.0 - q)


def expected_binary_brier(p: float, p_true: float) -> float:
    """``p_true (1-p)^2 + (1-p_true) p^2``: expected Brier score (lower better)."""
    f = float(p)
    t = min(max(float(p_true), 0.0), 1.0)
    return t * (1.0 - f) ** 2 + (1.0 - t) * f ** 2


def expected_multi_choice_log_score(probs: Sequence[float], p_true: Sequence[float]) -> float:
    """``sum_i p_true_i ln q_i``: expected log score (higher better)."""
    if len(probs) != len(p_true):
        raise ValueError("probs and p_true must have the same length")
    return sum(float(t) * math.log(_clip_prob(p)) for p, t in zip(probs, p_true))


def expected_multi_choice_brier(probs: Sequence[float], p_true: Sequence[float]) -> float:
    """Expected multiclass Brier: ``sum_i [p_true_i (1-q_i)^2 + (1-p_true_i) q_i^2]``."""
    if len(probs) != len(p_true):
        raise ValueError("probs and p_true must have the same length")
    total = 0.0
    for p, t in zip(probs, p_true):
        q = float(p)
        tt = min(max(float(t), 0.0), 1.0)
        total += tt * (1.0 - q) ** 2 + (1.0 - tt) * q ** 2
    return total


def _truncated_normal_quantiles(
    mu: float, sigma: float, lower: float, upper: float, points: int
) -> list[float]:
    """Midpoint quantiles of N(mu, sigma) clipped to (lower, upper)."""
    span = float(upper) - float(lower)
    eps = max(1e-9 * span, 1e-12)
    out: list[float] = []
    for i in range(points):
        q = (i + 0.5) / points
        y = mu + sigma * _NORMAL.inv_cdf(q)
        out.append(min(max(y, lower + eps), upper - eps))
    return out


def expected_numeric_crps(
    cdf: Sequence[float],
    mu: float,
    sigma: float,
    lower: float,
    upper: float,
    *,
    points: int = NUMERIC_EXPECTATION_POINTS,
) -> float:
    """Expected CRPS over the truncated normal truth distribution (lower better)."""
    ys = _truncated_normal_quantiles(mu, sigma, lower, upper, points)
    return sum(numeric_crps(cdf, y, lower, upper) for y in ys) / len(ys)


def expected_numeric_log_score(
    cdf: Sequence[float],
    mu: float,
    sigma: float,
    lower: float,
    upper: float,
    *,
    points: int = NUMERIC_EXPECTATION_POINTS,
) -> float:
    """Expected bin log score over the truncated normal truth (higher better)."""
    ys = _truncated_normal_quantiles(mu, sigma, lower, upper, points)
    return sum(numeric_log_score(cdf, y, lower, upper) for y in ys) / len(ys)


# ---------------------------------------------------------------------------
# Synthetic question generators
# ---------------------------------------------------------------------------


def generate_binary_questions(rng: random.Random, n: int) -> list[dict[str, Any]]:
    """Generate ``n`` binary questions with overconfident raw forecasts."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    out: list[dict[str, Any]] = []
    for i in range(n):
        p_true = rng.uniform(BINARY_P_TRUE_MIN, BINARY_P_TRUE_MAX)
        outcome = 1 if rng.random() < p_true else 0
        raw_logit = BINARY_OVERCONFIDENCE * logit(p_true) + rng.gauss(0.0, BINARY_NOISE_SD)
        p_raw = sigmoid(raw_logit)
        p0 = sigmoid(rng.gauss(0.0, BINARY_BASE_RATE_LOGIT_SD))
        out.append(
            {
                "kind": "binary",
                "index": i,
                "p_true": p_true,
                "outcome": outcome,
                "p_raw": p_raw,
                "p0": p0,
            }
        )
    return out


def generate_mc_questions(rng: random.Random, n: int) -> list[dict[str, Any]]:
    """Generate ``n`` multiple-choice questions with overconfident raw forecasts."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    out: list[dict[str, Any]] = []
    for i in range(n):
        k = rng.randint(3, 6)
        weights = [rng.gammavariate(MC_DIRICHLET_ALPHA, 1.0) for _ in range(k)]
        total = sum(weights)
        if total <= 0.0:  # pragma: no cover - astronomically unlikely
            weights = [1.0] * k
            total = float(k)
        p_true = [w / total for w in weights]

        pick = rng.random()
        cumulative = 0.0
        outcome_index = k - 1
        for idx, prob in enumerate(p_true):
            cumulative += prob
            if pick <= cumulative:
                outcome_index = idx
                break

        raw = [max(p, 1e-9) ** MC_OVERCONFIDENCE * math.exp(rng.gauss(0.0, MC_NOISE_SD)) for p in p_true]
        raw_total = sum(raw)
        raw = [r / raw_total for r in raw]
        out.append(
            {
                "kind": "multiple_choice",
                "index": i,
                "k": k,
                "p_true": p_true,
                "outcome_index": outcome_index,
                "raw": raw,
            }
        )
    return out


def generate_numeric_questions(rng: random.Random, n: int) -> list[dict[str, Any]]:
    """Generate ``n`` numeric questions with too-narrow raw percentile forecasts."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    out: list[dict[str, Any]] = []
    for i in range(n):
        lower = 0.0
        upper = float(rng.choice(NUMERIC_RANGES))
        mu_true = rng.uniform(0.15, 0.85) * upper
        sigma_true = rng.uniform(0.06, 0.18) * upper

        value = mu_true + rng.gauss(0.0, sigma_true)
        for _ in range(20):
            if lower < value < upper:
                break
            value = mu_true + rng.gauss(0.0, sigma_true)
        value = min(max(value, lower + 1e-9), upper - 1e-9)

        error = rng.gauss(0.0, NUMERIC_MEDIAN_ERROR_SD * sigma_true)
        median_est = min(max(mu_true + error, lower + 0.01 * upper), upper - 0.01 * upper)
        raw_sigma = NUMERIC_RAW_SPREAD * sigma_true
        raw_pairs: list[tuple[float, float]] = []
        for pct in DEFAULT_PERCENTILES:
            z = _NORMAL.inv_cdf(pct / 100.0)
            v = median_est + z * raw_sigma
            v = min(max(v, lower), upper)
            raw_pairs.append((float(pct), float(v)))
        out.append(
            {
                "kind": "numeric",
                "index": i,
                "lower": lower,
                "upper": upper,
                "mu_true": mu_true,
                "sigma_true": sigma_true,
                "value": value,
                "raw_pairs": raw_pairs,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def _score_summary(
    raw_scores: Sequence[float],
    guarded_scores: Sequence[float],
    *,
    higher_is_better: bool,
) -> dict[str, Any]:
    n = len(raw_scores)
    if n == 0:
        return {
            "n": 0,
            "raw": None,
            "guarded": None,
            "delta": None,
            "improvement": None,
            "higher_is_better": higher_is_better,
            "guarded_better": 0,
            "ties": 0,
        }
    mean_raw = sum(raw_scores) / n
    mean_guarded = sum(guarded_scores) / n
    delta = mean_guarded - mean_raw
    better = 0
    ties = 0
    for r, g in zip(raw_scores, guarded_scores):
        if abs(g - r) <= 1e-12:
            ties += 1
        elif (g > r) == higher_is_better:
            better += 1
    return {
        "n": n,
        "raw": mean_raw,
        "guarded": mean_guarded,
        "delta": delta,
        "improvement": delta if higher_is_better else -delta,
        "higher_is_better": higher_is_better,
        "guarded_better": better,
        "ties": ties,
    }


def _metric_block(
    realized_raw: Sequence[float],
    realized_guarded: Sequence[float],
    expected_raw: Sequence[float],
    expected_guarded: Sequence[float],
    *,
    higher_is_better: bool,
) -> dict[str, Any]:
    return {
        "higher_is_better": higher_is_better,
        "realized": _score_summary(realized_raw, realized_guarded, higher_is_better=higher_is_better),
        "expected": _score_summary(expected_raw, expected_guarded, higher_is_better=higher_is_better),
    }


def _counts_for_total(total: int) -> dict[str, int]:
    """Split ``total`` into a 40/30/30 binary / MC / numeric mix."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError(f"total must be a non-negative integer, got {total!r}")
    n_binary = int(round(total * 0.4))
    n_mc = int(round(total * 0.3))
    n_numeric = total - n_binary - n_mc
    if n_numeric < 0:
        n_mc += n_numeric
        n_numeric = 0
    return {"binary": n_binary, "multiple_choice": n_mc, "numeric": n_numeric}


def run_benchmark(
    seed: int = DEFAULT_SEED,
    counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Run the deterministic synthetic calibration benchmark.

    ``counts`` defaults to ``{"binary": 20, "multiple_choice": 15, "numeric": 15}``
    (50 questions). Both forecasters see the same generated questions and
    outcomes; ``raw`` is scored directly and ``guarded`` after the default
    guardrails. Each metric carries ``realized`` (sampled outcome) and
    ``expected`` (true generator distribution) summaries. Returns a
    JSON-serializable result dict.
    """
    if counts is None:
        count_map = dict(DEFAULT_COUNTS)
    else:
        count_map = {
            "binary": int(counts.get("binary", 0)),
            "multiple_choice": int(counts.get("multiple_choice", 0)),
            "numeric": int(counts.get("numeric", 0)),
        }
        if any(v < 0 for v in count_map.values()):
            raise ValueError(f"counts must be non-negative, got {count_map!r}")
    total = sum(count_map.values())
    if total == 0:
        raise ValueError("counts must sum to at least 1")

    rng = random.Random(seed)
    binary_qs = generate_binary_questions(rng, count_map["binary"])
    mc_qs = generate_mc_questions(rng, count_map["multiple_choice"])
    numeric_qs = generate_numeric_questions(rng, count_map["numeric"])

    details: list[dict[str, Any]] = []

    all_realized_raw: list[float] = []
    all_realized_guarded: list[float] = []
    all_expected_raw: list[float] = []
    all_expected_guarded: list[float] = []

    # -- binary -------------------------------------------------------------
    b_brier_r: list[float] = []
    b_brier_g: list[float] = []
    b_log_r: list[float] = []
    b_log_g: list[float] = []
    b_ebrier_r: list[float] = []
    b_ebrier_g: list[float] = []
    b_elog_r: list[float] = []
    b_elog_g: list[float] = []
    base_rate_caps = 0
    clamped = 0
    for q in binary_qs:
        p_guarded, audit = guard_binary(q["p_raw"], p0=q["p0"])
        brier_r = binary_brier(q["p_raw"], q["outcome"])
        brier_g = binary_brier(p_guarded, q["outcome"])
        log_r = binary_log_score(q["p_raw"], q["outcome"])
        log_g = binary_log_score(p_guarded, q["outcome"])
        ebrier_r = expected_binary_brier(q["p_raw"], q["p_true"])
        ebrier_g = expected_binary_brier(p_guarded, q["p_true"])
        elog_r = expected_binary_log_score(q["p_raw"], q["p_true"])
        elog_g = expected_binary_log_score(p_guarded, q["p_true"])
        b_brier_r.append(brier_r)
        b_brier_g.append(brier_g)
        b_log_r.append(log_r)
        b_log_g.append(log_g)
        b_ebrier_r.append(ebrier_r)
        b_ebrier_g.append(ebrier_g)
        b_elog_r.append(elog_r)
        b_elog_g.append(elog_g)
        all_realized_raw.append(log_r)
        all_realized_guarded.append(log_g)
        all_expected_raw.append(elog_r)
        all_expected_guarded.append(elog_g)
        if audit.get("base_rate_cap"):
            base_rate_caps += 1
        if abs(p_guarded - audit.get("after_shrink", p_guarded)) > 1e-15:
            clamped += 1
        details.append(
            {
                "kind": "binary",
                "index": q["index"],
                "p_true": q["p_true"],
                "outcome": q["outcome"],
                "p_raw": q["p_raw"],
                "p0": q["p0"],
                "guarded": p_guarded,
                "base_rate_cap": bool(audit.get("base_rate_cap")),
                "brier_raw": brier_r,
                "brier_guarded": brier_g,
                "log_raw": log_r,
                "log_guarded": log_g,
                "expected_log_raw": elog_r,
                "expected_log_guarded": elog_g,
            }
        )

    # -- multiple choice ----------------------------------------------------
    m_log_r: list[float] = []
    m_log_g: list[float] = []
    m_brier_r: list[float] = []
    m_brier_g: list[float] = []
    m_elog_r: list[float] = []
    m_elog_g: list[float] = []
    m_ebrier_r: list[float] = []
    m_ebrier_g: list[float] = []
    for q in mc_qs:
        q_guarded, _audit = guard_mc(q["raw"])
        log_r = multi_choice_log_score(q["raw"], q["outcome_index"])
        log_g = multi_choice_log_score(q_guarded, q["outcome_index"])
        brier_r = multi_choice_brier(q["raw"], q["outcome_index"])
        brier_g = multi_choice_brier(q_guarded, q["outcome_index"])
        elog_r = expected_multi_choice_log_score(q["raw"], q["p_true"])
        elog_g = expected_multi_choice_log_score(q_guarded, q["p_true"])
        ebrier_r = expected_multi_choice_brier(q["raw"], q["p_true"])
        ebrier_g = expected_multi_choice_brier(q_guarded, q["p_true"])
        m_log_r.append(log_r)
        m_log_g.append(log_g)
        m_brier_r.append(brier_r)
        m_brier_g.append(brier_g)
        m_elog_r.append(elog_r)
        m_elog_g.append(elog_g)
        m_ebrier_r.append(ebrier_r)
        m_ebrier_g.append(ebrier_g)
        all_realized_raw.append(log_r)
        all_realized_guarded.append(log_g)
        all_expected_raw.append(elog_r)
        all_expected_guarded.append(elog_g)
        details.append(
            {
                "kind": "multiple_choice",
                "index": q["index"],
                "k": q["k"],
                "p_true": list(q["p_true"]),
                "outcome_index": q["outcome_index"],
                "raw": list(q["raw"]),
                "guarded": list(q_guarded),
                "log_raw": log_r,
                "log_guarded": log_g,
                "brier_raw": brier_r,
                "brier_guarded": brier_g,
                "expected_log_raw": elog_r,
                "expected_log_guarded": elog_g,
            }
        )

    # -- numeric ------------------------------------------------------------
    n_crps_r: list[float] = []
    n_crps_g: list[float] = []
    n_log_r: list[float] = []
    n_log_g: list[float] = []
    n_ecrps_r: list[float] = []
    n_ecrps_g: list[float] = []
    n_elog_r: list[float] = []
    n_elog_g: list[float] = []
    standardized = 0
    for q in numeric_qs:
        raw_cdf = cdf_from_percentiles(
            q["raw_pairs"],
            q["lower"],
            q["upper"],
            n_bins=NUMERIC_BINS,
            tail_mass=NUMERIC_TAIL_MASS,
        )
        guarded = guard_numeric(q["raw_pairs"], q["lower"], q["upper"])
        guarded_cdf = guarded["cdf"]
        crps_r = numeric_crps(raw_cdf, q["value"], q["lower"], q["upper"])
        crps_g = numeric_crps(guarded_cdf, q["value"], q["lower"], q["upper"])
        log_r = numeric_log_score(raw_cdf, q["value"], q["lower"], q["upper"])
        log_g = numeric_log_score(guarded_cdf, q["value"], q["lower"], q["upper"])
        ecrps_r = expected_numeric_crps(
            raw_cdf, q["mu_true"], q["sigma_true"], q["lower"], q["upper"]
        )
        ecrps_g = expected_numeric_crps(
            guarded_cdf, q["mu_true"], q["sigma_true"], q["lower"], q["upper"]
        )
        elog_r = expected_numeric_log_score(
            raw_cdf, q["mu_true"], q["sigma_true"], q["lower"], q["upper"]
        )
        elog_g = expected_numeric_log_score(
            guarded_cdf, q["mu_true"], q["sigma_true"], q["lower"], q["upper"]
        )
        n_crps_r.append(crps_r)
        n_crps_g.append(crps_g)
        n_log_r.append(log_r)
        n_log_g.append(log_g)
        n_ecrps_r.append(ecrps_r)
        n_ecrps_g.append(ecrps_g)
        n_elog_r.append(elog_r)
        n_elog_g.append(elog_g)
        all_realized_raw.append(log_r)
        all_realized_guarded.append(log_g)
        all_expected_raw.append(elog_r)
        all_expected_guarded.append(elog_g)
        if guarded["audit"].get("standardized"):
            standardized += 1
        details.append(
            {
                "kind": "numeric",
                "index": q["index"],
                "lower": q["lower"],
                "upper": q["upper"],
                "value": q["value"],
                "mu_true": q["mu_true"],
                "sigma_true": q["sigma_true"],
                "raw_percentiles": [[p, v] for p, v in q["raw_pairs"]],
                "guarded_percentiles": [[p, v] for p, v in guarded["final_percentiles"]],
                "crps_raw": crps_r,
                "crps_guarded": crps_g,
                "log_raw": log_r,
                "log_guarded": log_g,
                "expected_log_raw": elog_r,
                "expected_log_guarded": elog_g,
            }
        )

    # -- summaries ----------------------------------------------------------
    overall_log = _metric_block(
        all_realized_raw,
        all_realized_guarded,
        all_expected_raw,
        all_expected_guarded,
        higher_is_better=True,
    )
    realized_better_or_equal = sum(
        1 for r, g in zip(all_realized_raw, all_realized_guarded) if g >= r - 1e-12
    )
    expected_better_or_equal = sum(
        1 for r, g in zip(all_expected_raw, all_expected_guarded) if g >= r - 1e-12
    )

    result: dict[str, Any] = {
        "generator": GENERATOR_VERSION,
        "seed": int(seed),
        "total_questions": total,
        "counts": count_map,
        "guardrail_defaults": dict(GUARDRAIL_DEFAULTS),
        "binary": {
            "n": len(binary_qs),
            "metrics": {
                "brier": _metric_block(
                    b_brier_r, b_brier_g, b_ebrier_r, b_ebrier_g, higher_is_better=False
                ),
                "log_score": _metric_block(
                    b_log_r, b_log_g, b_elog_r, b_elog_g, higher_is_better=True
                ),
            },
            "base_rate_cap_count": base_rate_caps,
            "clamped_count": clamped,
        },
        "multiple_choice": {
            "n": len(mc_qs),
            "metrics": {
                "log_score": _metric_block(
                    m_log_r, m_log_g, m_elog_r, m_elog_g, higher_is_better=True
                ),
                "brier": _metric_block(
                    m_brier_r, m_brier_g, m_ebrier_r, m_ebrier_g, higher_is_better=False
                ),
            },
        },
        "numeric": {
            "n": len(numeric_qs),
            "metrics": {
                "crps": _metric_block(
                    n_crps_r, n_crps_g, n_ecrps_r, n_ecrps_g, higher_is_better=False
                ),
                "log_score": _metric_block(
                    n_log_r, n_log_g, n_elog_r, n_elog_g, higher_is_better=True
                ),
            },
            "standardized_count": standardized,
        },
        "overall": {
            "mean_log_score": overall_log,
            "realized_guarded_better_or_equal": realized_better_or_equal,
            "expected_guarded_better_or_equal": expected_better_or_equal,
            "total": total,
            "realized_fraction": realized_better_or_equal / total if total else 0.0,
            "expected_fraction": expected_better_or_equal / total if total else 0.0,
        },
        "details": details,
    }
    return result


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _summary_line(label: str, block: Mapping[str, Any], n: int) -> str:
    return (
        f"    {label:<9} raw {_fmt(block.get('raw')):>10} | guarded {_fmt(block.get('guarded')):>10} | "
        f"delta {_fmt(block.get('delta')):>10} | guarded better {block.get('guarded_better', 0)}/{n}"
    )


def _metric_lines(title: str, metric: Mapping[str, Any], n: int) -> list[str]:
    arrow = "higher is better" if metric.get("higher_is_better") else "lower is better"
    lines = [f"  {title} ({arrow})"]
    lines.append(_summary_line("realized", metric.get("realized", {}), n))
    lines.append(_summary_line("expected", metric.get("expected", {}), n))
    return lines


def format_report(result: Mapping[str, Any]) -> str:
    """Render a human-readable text report for a ``run_benchmark`` result."""
    counts = result.get("counts", {})
    gd = result.get("guardrail_defaults", {})
    clamp = gd.get("binary_clamp") or [BINARY_LO, BINARY_HI]
    lines: list[str] = []
    lines.append("FutureEval 2027 synthetic calibration simulation")
    lines.append(
        f"generator={result.get('generator')} seed={result.get('seed')} "
        f"questions={result.get('total_questions')} "
        f"(binary={counts.get('binary')}, mc={counts.get('multiple_choice')}, numeric={counts.get('numeric')})"
    )
    lines.append(
        f"guardrail defaults: lambda={gd.get('binary_lambda')} clamp={clamp} "
        f"anchor={gd.get('binary_anchor_logit')} logit | mc eps={gd.get('mc_eps')} "
        f"floor={gd.get('mc_floor')} cap={gd.get('mc_hi')} | numeric w={gd.get('numeric_w')} "
        f"max_step={gd.get('numeric_max_step')} tail={gd.get('numeric_tail_mass')}"
    )
    lines.append("")

    binary = result.get("binary", {})
    nb = binary.get("n", 0)
    lines.append(f"BINARY (n={nb})")
    for name, title in (("brier", "Brier"), ("log_score", "Log score")):
        lines.extend(_metric_lines(title, binary.get("metrics", {}).get(name, {}), nb))
    lines.append(
        f"  base-rate anchor fired {binary.get('base_rate_cap_count', 0)}/{nb}; "
        f"final value changed after shrinkage {binary.get('clamped_count', 0)}/{nb}"
    )
    lines.append("")

    mc = result.get("multiple_choice", {})
    nm = mc.get("n", 0)
    lines.append(f"MULTIPLE CHOICE (n={nm})")
    for name, title in (("log_score", "Log score"), ("brier", "Brier (multiclass)")):
        lines.extend(_metric_lines(title, mc.get("metrics", {}).get(name, {}), nm))
    lines.append("")

    numeric = result.get("numeric", {})
    nn = numeric.get("n", 0)
    lines.append(f"NUMERIC (n={nn})")
    for name, title in (("crps", "CRPS"), ("log_score", "Log score (bin)")):
        lines.extend(_metric_lines(title, numeric.get("metrics", {}).get(name, {}), nn))
    lines.append(
        f"  CDF standardized (max bin capped) {numeric.get('standardized_count', 0)}/{nn}"
    )
    lines.append("")

    overall = result.get("overall", {})
    ols = overall.get("mean_log_score", {})
    lines.append(f"OVERALL (n={result.get('total_questions')})")
    lines.append("  Mean log score (higher is better)")
    lines.append(_summary_line("realized", ols.get("realized", {}), ols.get("realized", {}).get("n", 0)))
    lines.append(_summary_line("expected", ols.get("expected", {}), ols.get("expected", {}).get("n", 0)))
    lines.append(
        "  guarded better or equal: realized {}/{} ({:.1f}%), expected {}/{} ({:.1f}%)".format(
            overall.get("realized_guarded_better_or_equal", 0),
            overall.get("total", 0),
            100.0 * overall.get("realized_fraction", 0.0),
            overall.get("expected_guarded_better_or_equal", 0),
            overall.get("total", 0),
            100.0 * overall.get("expected_fraction", 0.0),
        )
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline synthetic calibration benchmark (raw vs guardrails defaults)."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: %(default)s)")
    parser.add_argument(
        "--n",
        type=int,
        default=TOTAL_QUESTIONS,
        help="total synthetic questions, split 40/30/30 across binary/mc/numeric (default: %(default)s)",
    )
    parser.add_argument("--json", action="store_true", help="print the raw JSON result instead of a report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    counts = DEFAULT_COUNTS if args.n == TOTAL_QUESTIONS else _counts_for_total(args.n)
    result = run_benchmark(seed=args.seed, counts=counts)
    if args.json:
        print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
