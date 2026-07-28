"""The market engine: normalisation, round loop and history recording.

:class:`Market` wires together models, agents and a :class:`~pricing.PriceUpdater`
and runs ``T`` rounds. Each round it:

1. builds a :class:`MarketContext` of normalised signals,
2. asks every agent to :meth:`~agent.Agent.choose_model`,
3. tallies intended demand (and fulfils purchases against supply),
4. updates prices from excess demand,
5. records prices, demand, purchases and mean utilities.

All randomness flows from a single seeded :class:`numpy.random.Generator`, so a
given :class:`~config.SimulationConfig` is fully reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agent import Agent
from config import SimulationConfig
from model import Model
from pricing import ExcessDemandPricing, PriceUpdater


# ---------------------------------------------------------------------------
# Per-round normalised context passed to utility functions
# ---------------------------------------------------------------------------
@dataclass
class MarketContext:
    """Normalised per-round signals, keyed by model name.

    Centralising normalisation here means every utility function and bias sees
    consistent inputs and the normalisation policy can be changed in one place.

    Attributes:
        norm_benchmark: Normalised benchmark score per model.
        norm_price: Normalised current price per model.
        norm_reputation: Normalised reputation per model.
        round_index: Zero-based index of the current round.
    """

    norm_benchmark: dict[str, float]
    norm_price: dict[str, float]
    norm_reputation: dict[str, float]
    round_index: int


def _normalize(values: np.ndarray, method: str) -> np.ndarray:
    """Normalise a 1-D array with the given ``method``.

    ``"minmax"`` maps to ``[0, 1]``; ``"zscore"`` centres/scales to unit std.
    Constant inputs map to all-zeros (no information to distinguish models).
    """
    values = np.asarray(values, dtype=float)
    if method == "zscore":
        std = values.std()
        if std == 0:
            return np.zeros_like(values)
        return (values - values.mean()) / std
    # default: min-max
    lo, hi = values.min(), values.max()
    if hi - lo == 0:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# Round + full-run records
# ---------------------------------------------------------------------------
@dataclass
class RoundRecord:
    """Snapshot of one completed round (all arrays ordered by model index)."""

    round_index: int
    prices: np.ndarray
    demand: np.ndarray  # intended demand (drives pricing)
    purchases: np.ndarray  # fulfilled purchases (<= demand under finite supply)
    mean_utility: np.ndarray  # mean base+bias utility across agents, per model
    reputation: np.ndarray


class MarketHistory:
    """Accumulates :class:`RoundRecord`s and exposes tidy array views.

    Attributes:
        model_names: Column ordering for every ``(T, n_models)`` matrix.
        records: List of per-round snapshots.
    """

    def __init__(self, model_names: list[str]) -> None:
        self.model_names = model_names
        self.records: list[RoundRecord] = []

    def add(self, record: RoundRecord) -> None:
        self.records.append(record)

    # -- matrix accessors (rows = rounds, cols = models) ---------------------
    def _stack(self, attr: str) -> np.ndarray:
        return np.vstack([getattr(r, attr) for r in self.records])

    @property
    def prices(self) -> np.ndarray:
        """``(T, n_models)`` matrix of prices."""
        return self._stack("prices")

    @property
    def demand(self) -> np.ndarray:
        """``(T, n_models)`` matrix of intended demand."""
        return self._stack("demand")

    @property
    def purchases(self) -> np.ndarray:
        """``(T, n_models)`` matrix of fulfilled purchases."""
        return self._stack("purchases")

    @property
    def mean_utility(self) -> np.ndarray:
        """``(T, n_models)`` matrix of mean utilities."""
        return self._stack("mean_utility")

    @property
    def reputation(self) -> np.ndarray:
        """``(T, n_models)`` matrix of reputations."""
        return self._stack("reputation")

    def final_prices(self) -> np.ndarray:
        """Prices in the last recorded round."""
        return self.records[-1].prices


# ---------------------------------------------------------------------------
# Market engine
# ---------------------------------------------------------------------------
class Market:
    """Runs the round-based credit market for a given configuration.

    Args:
        config: The :class:`~config.SimulationConfig`.
        agents: Pre-built agent population (constructed by :mod:`simulation` so
            scenarios can inject biases/gamma before the run).
        models: Optional pre-built models; if omitted they are created from
            ``config.models``.
        price_updater: Optional pricing strategy; defaults to
            :class:`~pricing.ExcessDemandPricing`.

    Attributes:
        history: :class:`MarketHistory` populated by :meth:`run`.
        rng: The single seeded generator driving all stochasticity.
    """

    def __init__(
        self,
        config: SimulationConfig,
        agents: list[Agent],
        models: list[Model] | None = None,
        price_updater: PriceUpdater | None = None,
    ) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.models: list[Model] = models or [Model(s) for s in config.models]
        self.agents = agents
        self.price_updater: PriceUpdater = price_updater or ExcessDemandPricing(
            config.pricing
        )
        self.history = MarketHistory([m.name for m in self.models])
        # Optional per-round callback (used by scenarios to inject shocks).
        self._round_hook = None

    def set_round_hook(self, hook) -> None:
        """Register ``hook(market, round_index)`` called at the start of each round.

        Scenarios use this to mutate reputation mid-run (e.g. inject a positive
        signal at a given round) without subclassing the market.
        """
        self._round_hook = hook

    # -- one round -----------------------------------------------------------
    def _build_context(self, round_index: int) -> MarketContext:
        names = [m.name for m in self.models]
        benchmarks = np.array([m.benchmark_score for m in self.models])
        prices = np.array([m.price for m in self.models])
        reputations = np.array([m.reputation for m in self.models])
        method = self.config.normalization
        return MarketContext(
            norm_benchmark=dict(zip(names, _normalize(benchmarks, method))),
            norm_price=dict(zip(names, _normalize(prices, method))),
            norm_reputation=dict(zip(names, _normalize(reputations, method))),
            round_index=round_index,
        )

    def _run_round(self, round_index: int) -> RoundRecord:
        if self._round_hook is not None:
            self._round_hook(self, round_index)

        for m in self.models:
            m.reset_round_supply()

        context = self._build_context(round_index)
        index_of = {m.name: i for i, m in enumerate(self.models)}
        n = len(self.models)

        demand = np.zeros(n, dtype=float)
        purchases = np.zeros(n, dtype=float)
        utility_sum = np.zeros(n, dtype=float)

        # Accumulate mean utility for every (agent, model) for diagnostics.
        for agent in self.agents:
            for m in self.models:
                utility_sum[index_of[m.name]] += agent.utility(m, context)

        # Purchase decisions (order shuffled so supply rationing is unbiased).
        order = self.rng.permutation(len(self.agents))
        for a_idx in order:
            agent = self.agents[a_idx]
            chosen = agent.choose_model(self.models, context, self.rng)
            if chosen is None:
                continue
            i = index_of[chosen.name]
            demand[i] += 1
            if chosen.fulfill_one():
                purchases[i] += 1

        mean_utility = utility_sum / max(len(self.agents), 1)

        prices_before = np.array([m.price for m in self.models])
        new_prices = self.price_updater.update(prices_before, demand)
        for m, p in zip(self.models, new_prices):
            m.price = float(p)

        return RoundRecord(
            round_index=round_index,
            prices=prices_before,  # price that was in force during the round
            demand=demand,
            purchases=purchases,
            mean_utility=mean_utility,
            reputation=np.array([m.reputation for m in self.models]),
        )

    # -- full run ------------------------------------------------------------
    def run(self, show_progress: bool = False) -> MarketHistory:
        """Run all ``config.rounds`` rounds and return the populated history.

        Args:
            show_progress: If ``True``, display a ``tqdm`` progress bar.
        """
        iterator = range(self.config.rounds)
        if show_progress:
            from tqdm import tqdm  # local import keeps tqdm optional at import time

            iterator = tqdm(iterator, desc="rounds", leave=False)
        for t in iterator:
            self.history.add(self._run_round(t))
        return self.history

    # -- convenience ---------------------------------------------------------
    def benchmark_vector(self) -> np.ndarray:
        """Benchmark scores ordered like the history matrices' columns."""
        return np.array([m.benchmark_score for m in self.models])
