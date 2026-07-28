"""Market assets (the AI models being evaluated) and their observable state.

A :class:`MarketAsset` couples a **hidden** benchmark score with **observable**
market state (price, reputation, success/failure counts). The public/observable
view is produced by :meth:`MarketAsset.observable` and is the *only* thing an
agent ever sees — it deliberately omits the benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import AssetSpec


@dataclass
class ObservableAsset:
    """The quality-neutral view of an asset shown to agents.

    Attributes:
        name: Public identifier.
        price: Current quoted price (CC).
        reputation: Public reputation in ``[0, 1]`` (or ``None`` if hidden).
        successes: Observed successful task attempts so far.
        attempts: Total observed task attempts so far.
    """

    name: str
    price: float
    reputation: float | None
    successes: int
    attempts: int

    @property
    def observed_success_rate(self) -> float | None:
        """Empirical success rate, or ``None`` when no attempts observed yet."""
        if self.attempts == 0:
            return None
        return self.successes / self.attempts


class MarketAsset:
    """A tradable model with hidden quality and mutable observable state.

    The benchmark is stored privately (``_hidden_benchmark``) and exposed only
    through :attr:`hidden_benchmark`, which the experiment driver / metrics use —
    never the agents.

    Args:
        spec: Static :class:`~config.AssetSpec`.
    """

    def __init__(self, spec: AssetSpec) -> None:
        self.name: str = spec.name
        self._hidden_benchmark: float = float(spec.hidden_benchmark)
        self.price: float = float(spec.initial_price)
        self.reputation: float = float(spec.initial_reputation)
        # Observed task outcomes (public).
        self.successes: int = 0
        self.attempts: int = 0
        # Per-round bookkeeping.
        self.rented_this_round: int = 0
        self.total_rented: int = 0

    @property
    def hidden_benchmark(self) -> float:
        """Ground-truth quality. For the driver and metrics ONLY."""
        return self._hidden_benchmark

    def record_outcomes(self, successes: int, attempts: int) -> None:
        """Accumulate observed task outcomes into the public success history."""
        self.successes += int(successes)
        self.attempts += int(attempts)

    def observed_success_rate(self) -> float | None:
        """Empirical success rate, or ``None`` if nothing observed yet."""
        if self.attempts == 0:
            return None
        return self.successes / self.attempts

    def observable(self, show_reputation: bool, show_success: bool) -> ObservableAsset:
        """Build the agent-facing view, omitting anything quality-revealing."""
        return ObservableAsset(
            name=self.name,
            price=self.price,
            reputation=self.reputation if show_reputation else None,
            successes=self.successes if show_success else 0,
            attempts=self.attempts if show_success else 0,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"MarketAsset(name={self.name!r}, price={self.price:.2f}, "
            f"rep={self.reputation:.2f}, obs={self.successes}/{self.attempts})"
        )
