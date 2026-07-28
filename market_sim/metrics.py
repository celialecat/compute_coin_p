"""Evaluation metrics comparing market outcomes to benchmark ground truth.

Two families:

* **Agreement** between the benchmark ranking and the price ranking
  (:func:`rank_correlations`) -- the core question of the paper: does a market
  recover the "true" ordering of model quality?
* **Distortion** metrics (:func:`market_shares`, :func:`price_distortion`,
  :func:`ranking_distortion`, :func:`recovery_time`) quantifying how shocks and
  biases pull the market away from the benchmark ordering.

All functions are pure (no side effects) and operate on plain numpy arrays /
``MarketHistory`` objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

from market import MarketHistory


@dataclass
class CorrelationResult:
    """Container for the three correlation coefficients (+ p-values).

    Higher (closer to 1) means the price ranking agrees more with the benchmark
    ranking.
    """

    spearman: float
    spearman_p: float
    kendall: float
    kendall_p: float
    pearson: float
    pearson_p: float

    def as_dict(self) -> dict[str, float]:
        """Flat dict view, handy for building pandas tables."""
        return {
            "spearman": self.spearman,
            "spearman_p": self.spearman_p,
            "kendall": self.kendall,
            "kendall_p": self.kendall_p,
            "pearson": self.pearson,
            "pearson_p": self.pearson_p,
        }


def rank_correlations(
    benchmark: np.ndarray, prices: np.ndarray
) -> CorrelationResult:
    """Compute Spearman, Kendall-tau and Pearson between benchmark and price.

    A high-quality model should command a higher price, so a well-functioning
    market yields strongly positive coefficients.

    Args:
        benchmark: Benchmark scores, shape ``(n_models,)``.
        prices: Final prices, shape ``(n_models,)``.

    Returns:
        :class:`CorrelationResult`. With fewer than 2 models (or constant
        input) coefficients default to ``0.0`` and p-values to ``1.0``.
    """
    benchmark = np.asarray(benchmark, dtype=float)
    prices = np.asarray(prices, dtype=float)
    if benchmark.size < 2 or np.ptp(prices) == 0 or np.ptp(benchmark) == 0:
        return CorrelationResult(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)

    s, sp = spearmanr(benchmark, prices)
    k, kp = kendalltau(benchmark, prices)
    p, pp = pearsonr(benchmark, prices)
    return CorrelationResult(
        spearman=float(s),
        spearman_p=float(sp),
        kendall=float(k),
        kendall_p=float(kp),
        pearson=float(p),
        pearson_p=float(pp),
    )


def ranking(values: np.ndarray, labels: list[str]) -> list[str]:
    """Return ``labels`` sorted by ``values`` in descending order (rank 1 first)."""
    order = np.argsort(-np.asarray(values, dtype=float))
    return [labels[i] for i in order]


def market_shares(history: MarketHistory, window: int | None = None) -> np.ndarray:
    """Fraction of total purchases captured by each model.

    Args:
        history: A completed run.
        window: If given, only the last ``window`` rounds are counted (useful
            for measuring the *equilibrium* share after transients decay).

    Returns:
        Share vector summing to 1 (or all-zeros if there were no purchases),
        ordered by model index.
    """
    purchases = history.purchases
    if window is not None:
        purchases = purchases[-window:]
    totals = purchases.sum(axis=0)
    grand = totals.sum()
    if grand == 0:
        return np.zeros_like(totals)
    return totals / grand


def average_prices(history: MarketHistory, window: int | None = None) -> np.ndarray:
    """Mean price per model over the last ``window`` rounds (all rounds if ``None``).

    Averaging over an equilibrium window is far less noisy than a single
    final-round snapshot, which matters when comparing two runs (Simulation 3).
    """
    prices = history.prices
    if window is not None:
        prices = prices[-window:]
    return prices.mean(axis=0)


def price_distortion(
    baseline_prices: np.ndarray, scenario_prices: np.ndarray
) -> np.ndarray:
    """Relative price change per model between two runs.

    ``(scenario - baseline) / baseline``. Positive means the scenario inflated
    the price relative to the undistorted baseline.
    """
    baseline = np.asarray(baseline_prices, dtype=float)
    scenario = np.asarray(scenario_prices, dtype=float)
    safe = np.where(baseline == 0, np.nan, baseline)
    return (scenario - baseline) / safe


def ranking_distortion(
    benchmark: np.ndarray,
    baseline_prices: np.ndarray,
    scenario_prices: np.ndarray,
) -> dict[str, float]:
    """How much a scenario degrades benchmark/price agreement.

    Returns a dict with the Spearman correlation of the baseline and of the
    scenario against the benchmark, and the drop ``baseline - scenario``
    (positive = the scenario worsened agreement).
    """
    base = rank_correlations(benchmark, baseline_prices).spearman
    scen = rank_correlations(benchmark, scenario_prices).spearman
    return {
        "baseline_spearman": base,
        "scenario_spearman": scen,
        "spearman_drop": base - scen,
    }


def recovery_time(
    series: np.ndarray,
    reference_series: np.ndarray,
    injection_round: int,
    fraction: float = 0.9,
) -> int | None:
    """Rounds after injection until ``series`` recovers to ``fraction`` of reference.

    Used in Simulation 2: ``series`` is the suppressed model's price (or demand)
    trajectory and ``reference_series`` is the round-wise maximum across all
    models. Recovery = first post-injection round where
    ``series[t] >= fraction * reference_series[t]``.

    Args:
        series: Metric trajectory for the model of interest, shape ``(T,)``.
        reference_series: Comparator trajectory (e.g. max over models), ``(T,)``.
        injection_round: Round at which the positive signal was injected.
        fraction: Recovery threshold in ``(0, 1]``.

    Returns:
        Number of rounds after ``injection_round`` to recover, or ``None`` if it
        never recovers within the horizon.
    """
    series = np.asarray(series, dtype=float)
    reference_series = np.asarray(reference_series, dtype=float)
    for t in range(injection_round, len(series)):
        ref = reference_series[t]
        if ref > 0 and series[t] >= fraction * ref:
            return t - injection_round
    return None
