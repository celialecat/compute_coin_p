"""The task-outcome process: the one legitimate channel from quality to market.

Hidden benchmark quality is mapped to a task-success probability through a
logistic function. Each round, every model attempts a batch of tasks and
succeeds stochastically; the realised successes are the *only* quality-derived
information that ever reaches agents (as accumulated counts). The benchmark and
the underlying probability are never exposed.

Keeping this mapping here (and nowhere near the agent code) makes the scientific
separation auditable: search the agent/prompt modules and you will find no
reference to ``hidden_benchmark`` or ``success_probability``.
"""

from __future__ import annotations

import numpy as np

from assets import MarketAsset
from config import TaskConfig


class TaskEnvironment:
    """Generates noisy task outcomes for each model from its hidden benchmark.

    Args:
        config: :class:`~config.TaskConfig`.
        rng: Seeded generator so outcomes are reproducible.
    """

    def __init__(self, config: TaskConfig, rng: np.random.Generator) -> None:
        self.config = config
        self.rng = rng

    def success_probability(self, hidden_benchmark: float) -> float:
        """Logistic map benchmark -> success probability in ``(0, 1)``.

        ``p = 1 / (1 + exp(-slope * (benchmark - midpoint)))``. This is computed
        by the driver only; agents never see ``p`` or ``benchmark``.
        """
        z = self.config.success_slope * (hidden_benchmark - self.config.success_midpoint)
        return float(1.0 / (1.0 + np.exp(-z)))

    def sample_outcomes(self, asset: MarketAsset, n_tasks: int) -> tuple[int, int]:
        """Sample ``n_tasks`` Bernoulli outcomes for a model.

        Returns:
            ``(successes, attempts)`` where ``attempts == n_tasks``.
        """
        p = self.success_probability(asset.hidden_benchmark)
        successes = int(self.rng.binomial(n_tasks, p))
        return successes, int(n_tasks)

    def warmup(self, assets: list[MarketAsset]) -> None:
        """Seed each model with an initial batch of observed outcomes.

        Gives agents a noisy prior at round 0 instead of empty history.
        """
        if self.config.warmup_tasks <= 0:
            return
        for asset in assets:
            s, a = self.sample_outcomes(asset, self.config.warmup_tasks)
            asset.record_outcomes(s, a)

    def run_round(self, assets: list[MarketAsset]) -> dict[str, tuple[int, int]]:
        """Generate this round's task outcomes for every model.

        Returns:
            Mapping ``name -> (successes, attempts)`` for logging.
        """
        out: dict[str, tuple[int, int]] = {}
        for asset in assets:
            s, a = self.sample_outcomes(asset, self.config.tasks_per_round)
            asset.record_outcomes(s, a)
            out[asset.name] = (s, a)
        return out
