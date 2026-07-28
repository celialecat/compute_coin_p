"""The :class:`Model` class -- a tradable AI model on the ComputeCoin market.

A model bundles a fixed exogenous ``benchmark_score`` (its hidden "true"
quality) with mutable market state: current ``price``, ``reputation`` and
per-round ``credits_available``. The market mutates this state as rounds
proceed; nothing outside :class:`~market.Market` should mutate it directly.
"""

from __future__ import annotations

from config import ModelSpec


class Model:
    """A single AI model whose compute credits are bought and sold.

    Args:
        spec: Immutable description (name, benchmark, initial price, supply,
            initial reputation) from which the mutable state is initialised.

    Attributes:
        name: Identifier.
        benchmark_score: Exogenous ground-truth quality (never changes).
        price: Current price of one credit (mutated by the pricing rule).
        reputation: Current reputation in ``[0, 1]`` (mutated by scenarios).
        supply: Per-round credit supply (``None`` = unlimited).
        credits_available: Remaining credits in the current round.
        total_credits_sold: Cumulative fulfilled purchases over the whole run.
    """

    def __init__(self, spec: ModelSpec) -> None:
        self.name: str = spec.name
        self.benchmark_score: float = float(spec.benchmark_score)
        self.price: float = float(spec.initial_price)
        self.reputation: float = float(spec.reputation)
        self.supply: float | None = spec.supply
        self.credits_available: float = (
            float("inf") if spec.supply is None else float(spec.supply)
        )
        self.total_credits_sold: int = 0

    # -- per-round lifecycle -------------------------------------------------
    def reset_round_supply(self) -> None:
        """Refill available credits at the start of a round."""
        self.credits_available = (
            float("inf") if self.supply is None else float(self.supply)
        )

    def can_fulfill(self) -> bool:
        """Whether at least one credit is still available this round."""
        return self.credits_available > 0

    def fulfill_one(self) -> bool:
        """Attempt to sell one credit. Returns ``True`` if a credit was sold.

        Demand may exceed supply; the caller records intended demand separately,
        so a ``False`` here means the purchase intent was unmet (still priced in).
        """
        if self.credits_available <= 0:
            return False
        self.credits_available -= 1
        self.total_credits_sold += 1
        return True

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Model(name={self.name!r}, benchmark={self.benchmark_score:.1f}, "
            f"price={self.price:.3f}, reputation={self.reputation:.3f})"
        )
