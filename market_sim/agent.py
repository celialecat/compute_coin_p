"""Autonomous buying agents, pluggable utility functions and behavioural biases.

The design separates three concerns so each can be swapped independently:

1. :class:`UtilityFunction` -- a strategy object mapping ``(agent, model,
   context) -> float``. The default is :class:`LinearUtility`; replace it by
   passing any object implementing ``__call__`` (or a plain function) to the
   agents. This is the primary extension point requested for the paper.
2. :class:`BehavioralBias` -- an additive perturbation applied *after* the base
   utility. Biases are stackable: an agent holds a list of them. New biases
   (herding, loss aversion, brand loyalty, ...) subclass this without touching
   the market loop. :class:`ReciprocityBias` implements the Simulation-3 gift
   effect.
3. :class:`Agent` -- holds preferences (``beta``, ``lambda_``, ``gamma``),
   per-round budget and the chosen utility function + biases, and exposes
   :meth:`choose_model`.

``MarketContext`` (see :mod:`market`) supplies the normalised benchmark, price
and reputation of every model for the current round; utility functions read
from it so normalisation policy lives in one place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Protocol

import numpy as np

if TYPE_CHECKING:  # avoid import cycles at runtime
    from market import MarketContext
    from model import Model


# ---------------------------------------------------------------------------
# Utility function strategy
# ---------------------------------------------------------------------------
class UtilityFunction(Protocol):
    """Callable computing an agent's utility for one model.

    Any object (class instance or plain function) with this signature can be
    used, making the utility function trivially replaceable::

        def my_utility(agent, model, context):
            return agent.beta * context.norm_benchmark[model.name]
        agent.utility_fn = my_utility
    """

    def __call__(
        self, agent: "Agent", model: "Model", context: "MarketContext"
    ) -> float:  # pragma: no cover - protocol definition
        ...


class LinearUtility:
    """Default linear utility.

    ``u = beta * norm_benchmark - lambda_ * norm_price + gamma * norm_reputation``

    All three inputs are normalised across models by the market (min-max or
    z-score), so the weights ``beta``, ``lambda_`` and ``gamma`` are directly
    comparable. Reputation is included with weight ``gamma``; leaving
    ``gamma = 0`` recovers the pure benchmark-vs-price trade-off of
    Simulation 1.
    """

    def __call__(
        self, agent: "Agent", model: "Model", context: "MarketContext"
    ) -> float:
        return (
            agent.beta * context.norm_benchmark[model.name]
            - agent.lambda_ * context.norm_price[model.name]
            + agent.gamma * context.norm_reputation[model.name]
        )


# ---------------------------------------------------------------------------
# Behavioural biases
# ---------------------------------------------------------------------------
class BehavioralBias:
    """Base class for additive utility perturbations.

    Subclasses override :meth:`adjust`. The returned value is *added* to the
    base utility. The default is a no-op so the base class is safe to include.
    """

    def adjust(
        self, agent: "Agent", model: "Model", context: "MarketContext"
    ) -> float:
        """Return the additive utility adjustment for ``model`` (default 0)."""
        return 0.0


class ReciprocityBias(BehavioralBias):
    """Reciprocity: having received free credits from a model raises its utility.

    Models the well-documented reciprocity heuristic ("they gave me something,
    I feel inclined to prefer them"). The bonus applies only to the specific
    ``target_model`` the agent received a gift from.

    Args:
        target_model: Name of the model that gifted the agent.
        strength: Additive bonus in normalised-utility units.
    """

    def __init__(self, target_model: str, strength: float) -> None:
        self.target_model = target_model
        self.strength = float(strength)

    def adjust(
        self, agent: "Agent", model: "Model", context: "MarketContext"
    ) -> float:
        return self.strength if model.name == self.target_model else 0.0


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class Agent:
    """An autonomous buyer choosing one credit per round to maximise utility.

    Args:
        agent_id: Unique integer index.
        budget: Per-round spending power (refreshed each round). Caps which
            models are affordable; does not accumulate.
        beta: Benchmark sensitivity.
        lambda_: Price sensitivity (note trailing underscore -- ``lambda`` is a
            Python keyword).
        gamma: Reputation sensitivity.
        noise_std: Std of per-decision utility noise (bounded rationality).
        utility_fn: Strategy object/function; defaults to :class:`LinearUtility`.
        biases: Optional list of :class:`BehavioralBias` applied additively.
    """

    def __init__(
        self,
        agent_id: int,
        budget: float,
        beta: float,
        lambda_: float,
        gamma: float = 0.0,
        noise_std: float = 0.0,
        utility_fn: UtilityFunction | Callable | None = None,
        biases: list[BehavioralBias] | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.budget = float(budget)
        self.beta = float(beta)
        self.lambda_ = float(lambda_)
        self.gamma = float(gamma)
        self.noise_std = float(noise_std)
        self.utility_fn: UtilityFunction | Callable = utility_fn or LinearUtility()
        self.biases: list[BehavioralBias] = list(biases) if biases else []

    def add_bias(self, bias: BehavioralBias) -> None:
        """Attach an additional behavioural bias to this agent."""
        self.biases.append(bias)

    def utility(self, model: "Model", context: "MarketContext") -> float:
        """Total utility = base utility + all bias adjustments (no noise)."""
        u = self.utility_fn(self, model, context)
        for bias in self.biases:
            u += bias.adjust(self, model, context)
        return u

    def choose_model(
        self,
        models: list["Model"],
        context: "MarketContext",
        rng: np.random.Generator,
    ) -> "Model | None":
        """Pick the affordable model with the highest noisy utility.

        Args:
            models: Candidate models.
            context: Normalised per-round signals.
            rng: RNG used for the utility noise (passed in for reproducibility).

        Returns:
            The chosen :class:`~model.Model`, or ``None`` if no model is
            affordable given the agent's per-round budget.
        """
        affordable = [m for m in models if m.price <= self.budget]
        if not affordable:
            return None

        best_model: "Model | None" = None
        best_u = -np.inf
        for m in affordable:
            u = self.utility(m, context)
            if self.noise_std > 0.0:
                u += rng.normal(0.0, self.noise_std)
            if u > best_u:
                best_u = u
                best_model = m
        return best_model

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Agent(id={self.agent_id}, beta={self.beta:.2f}, "
            f"lambda={self.lambda_:.2f}, gamma={self.gamma:.2f}, "
            f"biases={[type(b).__name__ for b in self.biases]})"
        )
