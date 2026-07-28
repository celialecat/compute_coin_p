"""Evaluation metrics comparing emergent prices to the hidden benchmark.

All benchmark use is confined to *evaluation* here (never fed to agents). The
core question is whether the emergent price ranking recovers the hidden
benchmark ranking, quantified by Spearman/Kendall/Pearson correlations, plus
helpers for recovery time (Sim 2) and distortion (Sim 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class CorrelationResult:
    """Correlations between two vectors (benchmark vs price).

    Attributes:
        spearman / kendall / pearson: Coefficients in ``[-1, 1]``.
        spearman_p / kendall_p / pearson_p: Two-sided p-values.
    """

    spearman: float
    kendall: float
    pearson: float
    spearman_p: float
    kendall_p: float
    pearson_p: float

    def as_dict(self) -> dict[str, float]:
        """Flat dict for CSV/JSON export."""
        return {
            "spearman": self.spearman,
            "spearman_p": self.spearman_p,
            "kendall": self.kendall,
            "kendall_p": self.kendall_p,
            "pearson": self.pearson,
            "pearson_p": self.pearson_p,
        }


def rank_correlations(benchmark: np.ndarray, prices: np.ndarray) -> CorrelationResult:
    """Compute the three correlations between benchmark and price vectors.

    With very few models the p-values are weak; they are reported for
    completeness. Degenerate inputs (constant vectors) yield 0 correlation.
    """
    benchmark = np.asarray(benchmark, dtype=float)
    prices = np.asarray(prices, dtype=float)

    def _safe(fn):
        if np.ptp(benchmark) == 0 or np.ptp(prices) == 0:
            return 0.0, 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            r, p = fn(benchmark, prices)
        if np.isnan(r):
            return 0.0, 1.0
        return float(r), float(p)

    s, sp = _safe(stats.spearmanr)
    k, kp = _safe(stats.kendalltau)
    pe, pep = _safe(lambda a, b: stats.pearsonr(a, b))
    return CorrelationResult(
        spearman=s, kendall=k, pearson=pe,
        spearman_p=sp, kendall_p=kp, pearson_p=pep,
    )


def ranking(names: list[str], values: np.ndarray) -> list[str]:
    """Names sorted from highest to lowest value (descending)."""
    order = np.argsort(-np.asarray(values, dtype=float))
    return [names[i] for i in order]


def market_shares(demand: np.ndarray) -> np.ndarray:
    """Normalise a demand vector into shares summing to 1 (0 if no demand)."""
    demand = np.asarray(demand, dtype=float)
    total = demand.sum()
    if total <= 0:
        return np.zeros_like(demand)
    return demand / total


def price_distortion(baseline: np.ndarray, treatment: np.ndarray) -> np.ndarray:
    """Relative price change ``(treatment - baseline) / baseline`` per model."""
    baseline = np.asarray(baseline, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (treatment - baseline) / baseline
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def ranking_distortion(ranking_a: list[str], ranking_b: list[str]) -> int:
    """Number of adjacent transpositions between two rankings (bubble distance).

    A cheap Kendall-style count of how many neighbour swaps turn one ranking
    into the other; ``0`` means identical order.
    """
    index = {name: i for i, name in enumerate(ranking_a)}
    seq = [index[name] for name in ranking_b]
    swaps = 0
    arr = list(seq)
    for i in range(len(arr)):
        for j in range(len(arr) - 1 - i):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swaps += 1
    return swaps


def recovery_time(
    price_history: np.ndarray,
    model_index: int,
    injection_round: int,
    recovery_fraction: float,
) -> int | None:
    """Rounds after injection until ``model_index`` reaches near the top price.

    A model is "recovered" once its price is at least ``recovery_fraction`` of
    the round's maximum price.

    Args:
        price_history: Array shape ``(rounds, n_models)``.
        model_index: Column of the target model.
        injection_round: Round at which the positive signal was injected.
        recovery_fraction: Threshold fraction of the round leader's price.

    Returns:
        Rounds elapsed after injection to first recovery, or ``None`` if never.
    """
    price_history = np.asarray(price_history, dtype=float)
    n_rounds = price_history.shape[0]
    for t in range(injection_round, n_rounds):
        leader = price_history[t].max()
        if leader <= 0:
            continue
        if price_history[t, model_index] >= recovery_fraction * leader:
            return t - injection_round
    return None
