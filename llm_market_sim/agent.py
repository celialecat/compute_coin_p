"""LLM-based buying agents and the structured objects around a decision.

An :class:`LLMAgent` wraps a backend (see :mod:`backends`) and, each round,
turns a :class:`DecisionContext` (observable market state only) into an
:class:`Action` (which model to rent). Generative backends go through
:func:`prompts.build_messages` + :func:`prompts.parse_response`; the
deterministic backend is queried directly.

Behavioural biases (e.g. reciprocity from a gift) are attached to agents and are
expressed as **state** on the decision context (a gift note in the prompt and a
score bonus for the deterministic backend). They are deliberately kept separate
from quality: a gift changes *who* the agent favours, never the observed success
signal.
"""

from __future__ import annotations

from dataclasses import dataclass

from assets import ObservableAsset
from backends import LLMBackend
from prompts import build_messages, parse_response


# ---------------------------------------------------------------------------
# Decision I/O
# ---------------------------------------------------------------------------
@dataclass
class DecisionContext:
    """Everything an agent may legitimately see when deciding (no quality).

    Attributes:
        task_description: Natural-language task for this round.
        task_reward: CC paid on success (shapes the expected-profit objective).
        budget: The agent's spending limit this round.
        options: Observable views of the candidate models.
        persona: The agent's risk-attitude label.
        show_reputation: Whether reputation is shown in the prompt.
        show_success: Whether observed success counts are shown.
        show_expected_reward: Whether the observed-based expected-earnings aid
            is shown (arithmetic on observed success; no benchmark info).
        gift_from: Name of a model this agent received a gift from (or ``None``).
        gift_bonus: Score bonus used by the deterministic backend for the gift.
    """

    task_description: str
    task_reward: float
    budget: float
    options: list[ObservableAsset]
    persona: str
    show_reputation: bool
    show_success: bool
    show_expected_reward: bool = True
    gift_from: str | None = None
    gift_bonus: float = 15.0


@dataclass
class Action:
    """A parsed agent decision.

    Attributes:
        choice: Chosen model name, or ``None`` to abstain.
        confidence: Self-reported confidence in ``[0, 1]``.
        reason: Short free-text rationale (logged, never fed back into quality).
        parsed_ok: ``True`` if the response parsed as valid JSON with a valid
            choice; ``False`` if a fallback path was used.
    """

    choice: str | None
    confidence: float = 0.0
    reason: str = ""
    parsed_ok: bool = True


# ---------------------------------------------------------------------------
# Behavioural bias
# ---------------------------------------------------------------------------
@dataclass
class ReciprocityGift:
    """A reciprocity bias: the agent received free credits from ``model_name``.

    Applied to the decision context as (a) a goodwill note in the prompt and
    (b) a score bonus for the deterministic backend. Independent of quality.
    """

    model_name: str
    bonus: float = 15.0


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class LLMAgent:
    """An autonomous buyer backed by a (local) LLM or the deterministic rule.

    Args:
        agent_id: Unique index.
        backend: Shared :class:`~backends.LLMBackend` instance.
        persona: Risk-attitude label (see :data:`prompts.PERSONA_INSTRUCTIONS`).
        budget: Per-round spending limit.
        base_seed: Master seed; combined with ``agent_id`` and the round to give
            each call a unique but reproducible seed.
        gift: Optional :class:`ReciprocityGift` for behavioural-bias experiments.
    """

    def __init__(
        self,
        agent_id: int,
        backend: LLMBackend,
        persona: str,
        budget: float,
        base_seed: int = 0,
        gift: ReciprocityGift | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.backend = backend
        self.persona = persona
        self.budget = float(budget)
        self.base_seed = int(base_seed)
        self.gift = gift
        # Populated after each decision for logging.
        self.last_action: Action | None = None
        self.last_prompt: tuple[str, str] | None = None
        self.last_raw: str | None = None

    def _seed_for(self, round_index: int) -> int:
        """Deterministic per-(agent, round) seed."""
        return self.base_seed + self.agent_id * 1000 + round_index

    def build_context(
        self,
        task_description: str,
        task_reward: float,
        options: list[ObservableAsset],
        show_reputation: bool,
        show_success: bool,
        show_expected_reward: bool = True,
    ) -> DecisionContext:
        """Assemble the observable-only decision context for this round."""
        return DecisionContext(
            task_description=task_description,
            task_reward=task_reward,
            budget=self.budget,
            options=options,
            persona=self.persona,
            show_reputation=show_reputation,
            show_success=show_success,
            show_expected_reward=show_expected_reward,
            gift_from=self.gift.model_name if self.gift else None,
            gift_bonus=self.gift.bonus if self.gift else 0.0,
        )

    def decide(self, context: DecisionContext, round_index: int) -> Action:
        """Produce an :class:`Action` for the given context.

        Generative backends are prompted and parsed; the deterministic backend
        is queried directly. The prompt, raw response and parsed action are
        stored on the agent for logging.
        """
        valid_names = [o.name for o in context.options]

        if not self.backend.is_generative:
            action = self.backend.decide(context)  # type: ignore[attr-defined]
            self.last_action = action
            self.last_prompt = None
            self.last_raw = None
            return action

        system, user = build_messages(context)
        raw = self.backend.generate(system, user, seed=self._seed_for(round_index))
        action = parse_response(raw, valid_names)
        # Respect budget: if the chosen model is unaffordable, abstain.
        if action.choice is not None:
            price = next(o.price for o in context.options if o.name == action.choice)
            if price > context.budget:
                action = Action(
                    choice=None, confidence=0.0, reason="over budget",
                    parsed_ok=action.parsed_ok,
                )
        self.last_action = action
        self.last_prompt = (system, user)
        self.last_raw = raw
        return action

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"LLMAgent(id={self.agent_id}, persona={self.persona!r}, "
            f"budget={self.budget:.0f}, gift={self.gift.model_name if self.gift else None})"
        )
