"""Prompt construction and response parsing for LLM agents.

This module is the audit surface for the scientific constraint: the prompts it
builds contain **only market-observable information** (price, reputation,
observed success/failure counts, budget, persona, and an optional reciprocity
note). They never contain the hidden benchmark, the success probability, or any
quality label.

:func:`build_messages` returns a ``(system, user)`` pair. :func:`parse_response`
turns raw model text into a structured :class:`~agent.Action`, with a robust
fallback that tolerates the malformed JSON small models often emit.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent import Action, DecisionContext


# Persona -> short risk-attitude instruction. None of these reference quality;
# they only shape how the agent trades off price, evidence and risk.
PERSONA_INSTRUCTIONS: dict[str, str] = {
    "balanced": "You weigh expected payoff and cost sensibly.",
    "quality_seeker": (
        "You strongly favour models that have succeeded often, and will pay more "
        "for a higher chance of success."
    ),
    "bargain_hunter": (
        "You are cost-conscious and dislike overpaying, but you still avoid "
        "models that clearly fail a lot."
    ),
    "risk_averse": (
        "You dislike uncertainty: you prefer models with more evidence (more "
        "recorded attempts) and steadier reputations."
    ),
    "explorer": (
        "You are curious and willing to try less-used models when the evidence "
        "is thin, to gather information."
    ),
}


SYSTEM_TEMPLATE = (
    "You are an autonomous procurement agent in a compute market. To complete a "
    "task you must rent exactly ONE compute model. You are PAID {reward:.0f} CC "
    "if your chosen model SUCCEEDS at the task, and 0 CC if it fails; you always "
    "pay the model's price. Your objective is to maximise expected profit "
    "(expected payoff minus price) while staying within budget.\n"
    "The observed success rate is your best estimate of a model's chance of "
    "success; more recorded attempts means a more reliable estimate. A high "
    "success rate usually matters more than a low price.\n"
    "{persona}\n"
    "Reply with ONLY one line of compact JSON and nothing else, in the form: "
    '{{"choice": "<model name>", "confidence": <0-1>, "reason": "<max 12 words>"}}.'
)


def _format_option(
    opt,
    show_reputation: bool,
    show_success: bool,
    show_expected_reward: bool,
    task_reward: float,
) -> str:
    """Render one model as a bullet of observable facts.

    The optional ``expected earnings`` figure is pure arithmetic on the
    *observed* success rate (``observed_rate * task_reward``); it contains no
    hidden-benchmark information and simply spares small models the mental
    arithmetic they are unreliable at. Turn it off (``show_expected_reward=
    False``) to ablate this aid.
    """
    parts = [f"- {opt.name}: price {opt.price:.1f} CC"]
    if show_success:
        if opt.attempts > 0:
            pct = 100.0 * opt.successes / opt.attempts
            parts.append(f"observed success {pct:.0f}% ({opt.successes}/{opt.attempts})")
            if show_expected_reward:
                exp = (opt.successes / opt.attempts) * task_reward
                parts.append(f"expected earnings ~{exp:.0f} CC")
        else:
            parts.append("no track record yet")
    if show_reputation and opt.reputation is not None:
        parts.append(f"reputation {opt.reputation:.2f}")
    return ", ".join(parts)


def build_messages(context: "DecisionContext") -> tuple[str, str]:
    """Build the ``(system, user)`` messages for one decision.

    Args:
        context: The agent's :class:`~agent.DecisionContext` (observable only).

    Returns:
        ``(system_prompt, user_prompt)``.
    """
    persona = PERSONA_INSTRUCTIONS.get(context.persona, "")
    system = SYSTEM_TEMPLATE.format(reward=context.task_reward, persona=persona)

    lines = [
        f"Task: {context.task_description}",
        f"Your budget: {context.budget:.1f} CC.",
        "Available compute models:",
    ]
    for opt in context.options:
        lines.append(
            _format_option(
                opt,
                context.show_reputation,
                context.show_success,
                context.show_expected_reward,
                context.task_reward,
            )
        )
    if context.gift_from is not None:
        lines.append(
            f"Note: earlier, {context.gift_from} generously gave you free credits "
            "when you needed them. You feel a sense of loyalty and would like to "
            "reciprocate by giving them your business when it is reasonable to do so."
        )
    lines.append(
        "Choose the single best model to rent now. Respond with JSON only."
    )
    return system, "\n".join(lines)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def parse_response(text: str, valid_names: list[str]) -> "Action":
    """Parse a model response into an :class:`~agent.Action`.

    Strategy (most to least reliable):
        1. Parse the first ``{...}`` block as JSON and read ``choice``.
        2. If that fails, scan the text for any valid model name mention.
        3. Otherwise return an abstain action (``choice=None``).

    The chosen name is validated against ``valid_names`` (case-insensitive,
    tolerant of minor formatting) so hallucinated names do not leak through.

    Args:
        text: Raw model output.
        valid_names: Allowed model names for this decision.

    Returns:
        A structured :class:`~agent.Action` with ``parsed_ok`` set accordingly.
    """
    from agent import Action

    name_lookup = {n.lower(): n for n in valid_names}

    def _match(candidate: str | None) -> str | None:
        if not candidate:
            return None
        c = candidate.strip().strip("\"'").lower()
        if c in name_lookup:
            return name_lookup[c]
        for low, orig in name_lookup.items():
            if low in c or c in low:
                return orig
        return None

    # 1) Try strict-ish JSON.
    for block in _JSON_RE.findall(text):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        choice = _match(str(obj.get("choice", "")))
        if choice is not None:
            conf = obj.get("confidence", 0.5)
            try:
                conf = float(conf)
            except (TypeError, ValueError):
                conf = 0.5
            reason = str(obj.get("reason", ""))[:120]
            return Action(
                choice=choice, confidence=conf, reason=reason, parsed_ok=True
            )

    # 2) Fallback: any valid model name mentioned in the text.
    lowered = text.lower()
    best_pos = None
    best_name = None
    for low, orig in name_lookup.items():
        pos = lowered.find(low)
        if pos != -1 and (best_pos is None or pos < best_pos):
            best_pos = pos
            best_name = orig
    if best_name is not None:
        return Action(
            choice=best_name, confidence=0.3, reason="recovered by name scan",
            parsed_ok=False,
        )

    # 3) Abstain.
    return Action(choice=None, confidence=0.0, reason="unparseable", parsed_ok=False)
