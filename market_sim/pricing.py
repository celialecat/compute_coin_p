"""Price-update rules driven by excess demand.

The market delegates price adjustment to a :class:`PriceUpdater` strategy so the
rule can be swapped (e.g. for a linear tatonnement) without editing the market
loop. The default :class:`ExcessDemandPricing` implements the multiplicative
exponential rule from the specification.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from config import PricingConfig


class PriceUpdater(Protocol):
    """Strategy mapping current prices + demand to next-round prices."""

    def update(
        self, prices: np.ndarray, demand: np.ndarray
    ) -> np.ndarray:  # pragma: no cover - protocol definition
        ...


class ExcessDemandPricing:
    """Multiplicative excess-demand price update.

    For each model::

        price_new = price_old * exp(alpha * (demand - mean_demand) / mean_demand)

    Models with above-average demand appreciate; below-average depreciate;
    average demand leaves the price unchanged. ``alpha`` controls responsiveness.
    Prices are clamped to ``[min_price, max_price]`` for numerical safety.

    Edge cases:
        * ``mean_demand == 0`` (no purchases at all): prices are left unchanged.
        * The exponent is clipped to avoid ``exp`` overflow before clamping.

    Args:
        config: :class:`~config.PricingConfig` with ``alpha`` and clamps.
    """

    def __init__(self, config: PricingConfig) -> None:
        self.alpha = float(config.alpha)
        self.min_price = float(config.min_price)
        self.max_price = float(config.max_price)

    def update(self, prices: np.ndarray, demand: np.ndarray) -> np.ndarray:
        """Return the next-round price vector.

        Args:
            prices: Current prices, shape ``(n_models,)``.
            demand: Intended demand counts this round, shape ``(n_models,)``.

        Returns:
            New prices, same shape, clamped to the configured bounds.
        """
        prices = np.asarray(prices, dtype=float)
        demand = np.asarray(demand, dtype=float)

        mean_demand = float(demand.mean())
        if mean_demand <= 0.0:
            # No demand signal this round -> no information to move prices.
            return np.clip(prices, self.min_price, self.max_price)

        excess = (demand - mean_demand) / mean_demand
        exponent = np.clip(self.alpha * excess, -50.0, 50.0)
        new_prices = prices * np.exp(exponent)
        return np.clip(new_prices, self.min_price, self.max_price)
