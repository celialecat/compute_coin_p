"""Market price update: excess demand only, no quality term.

The rule is multiplicative and depends solely on realised demand relative to a
reference (nominal supply, or mean demand if supply is unspecified):

    price_new = clip(price_old * exp(alpha * excess), min_price, max_price)

where ``excess`` is the demand for a model minus the reference, normalised by the
agent population size. No benchmark, reputation or success term enters here.
"""

from __future__ import annotations

import numpy as np

from config import PricingConfig


class ExcessDemandPricing:
    """Excess-demand exponential price updater.

    Args:
        config: :class:`~config.PricingConfig`.
    """

    def __init__(self, config: PricingConfig) -> None:
        self.alpha = float(config.alpha)
        self.supply = config.supply_per_model
        self.min_price = float(config.min_price)
        self.max_price = float(config.max_price)

    def update(
        self, prices: np.ndarray, demand: np.ndarray, n_agents: int
    ) -> np.ndarray:
        """Return next-round prices from current prices and realised demand.

        Args:
            prices: Current prices, shape ``(n_models,)``.
            demand: Number of agents that chose each model, shape ``(n_models,)``.
            n_agents: Population size, used to normalise the excess.

        Returns:
            Clamped next-round prices, same shape.
        """
        prices = np.asarray(prices, dtype=float)
        demand = np.asarray(demand, dtype=float)

        reference = self.supply if self.supply is not None else float(demand.mean())
        norm = max(float(n_agents), 1.0)
        excess = (demand - reference) / norm
        exponent = np.clip(self.alpha * excess, -50.0, 50.0)
        return np.clip(prices * np.exp(exponent), self.min_price, self.max_price)
