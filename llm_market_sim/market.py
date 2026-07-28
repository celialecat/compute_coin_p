"""The market engine: rounds, demand tallying, reputation and price dynamics.

Per round (causal ordering so agents only ever see the past):

1. Optional round hook fires (used by Sim 2 to inject a reputation signal).
2. Build the observable state from accumulated task history.
3. Each agent decides which model to rent; tally demand.
4. Generate this round's task outcomes (visible from next round on).
5. Update reputation (EMA of realised success, optionally usage-weighted).
6. Update prices via excess demand.
7. Record everything (prices, demand, reputation, per-agent decisions).

No benchmark term appears anywhere in this loop.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from agent import LLMAgent
from assets import MarketAsset
from config import ReputationConfig, SimulationConfig
from pricing import ExcessDemandPricing
from tasks import TaskEnvironment


@dataclass
class MarketHistory:
    """Time series recorded across the run.

    All arrays are indexed ``[round, model]`` in the fixed asset order given by
    :attr:`names`.
    """

    names: list[str]
    prices: list[np.ndarray] = field(default_factory=list)
    demand: list[np.ndarray] = field(default_factory=list)
    reputation: list[np.ndarray] = field(default_factory=list)
    cumulative_rate: list[np.ndarray] = field(default_factory=list)
    round_successes: list[np.ndarray] = field(default_factory=list)
    round_attempts: list[np.ndarray] = field(default_factory=list)
    decisions: list[list[dict]] = field(default_factory=list)

    def price_array(self) -> np.ndarray:
        """Prices as ``(rounds, n_models)``."""
        return np.array(self.prices, dtype=float)

    def demand_array(self) -> np.ndarray:
        """Demand as ``(rounds, n_models)``."""
        return np.array(self.demand, dtype=float)

    def reputation_array(self) -> np.ndarray:
        """Reputation as ``(rounds, n_models)``."""
        return np.array(self.reputation, dtype=float)

    def final_prices(self) -> np.ndarray:
        """Prices at the last recorded round."""
        return self.prices[-1]

    def final_demand(self) -> np.ndarray:
        """Demand at the last recorded round."""
        return self.demand[-1]


class Market:
    """Coordinates assets, agents, tasks, reputation and pricing over rounds.

    Args:
        assets: The tradable models (hidden benchmarks live inside them).
        agents: The LLM (or deterministic) buyers.
        task_env: The task-outcome generator.
        pricing: The price updater.
        config: The top-level :class:`~config.SimulationConfig`.
        task_descriptions: Optional per-round task strings (cycled if shorter).
    """

    def __init__(
        self,
        assets: list[MarketAsset],
        agents: list[LLMAgent],
        task_env: TaskEnvironment,
        pricing: ExcessDemandPricing,
        config: SimulationConfig,
        task_descriptions: list[str] | None = None,
    ) -> None:
        self.assets = assets
        self.agents = agents
        self.task_env = task_env
        self.pricing = pricing
        self.config = config
        self.names = [a.name for a in assets]
        self.history = MarketHistory(names=list(self.names))
        self._round_hook: Callable[[int, list[MarketAsset]], None] | None = None
        self.task_descriptions = task_descriptions or [
            "summarise a technical document",
            "extract structured data from a report",
            "answer a domain question accurately",
            "write a short correct code snippet",
        ]

    def set_round_hook(
        self, hook: Callable[[int, list[MarketAsset]], None]
    ) -> None:
        """Register a callback ``hook(round_index, assets)`` run at round start."""
        self._round_hook = hook

    def _update_reputation(
        self,
        rep_cfg: ReputationConfig,
        round_successes: np.ndarray,
        round_attempts: np.ndarray,
        demand: np.ndarray,
    ) -> None:
        """Update each model's observable reputation from this round's outcomes."""
        if not rep_cfg.enabled:
            return
        a = rep_cfg.ema_alpha
        for i, asset in enumerate(self.assets):
            if round_attempts[i] <= 0:
                continue
            if rep_cfg.update_from_usage and demand[i] <= 0:
                continue
            realised = round_successes[i] / round_attempts[i]
            asset.reputation = float((1 - a) * asset.reputation + a * realised)

    def run(self, show_progress: bool = False) -> MarketHistory:
        """Execute all rounds and return the recorded :class:`MarketHistory`."""
        iterator = range(self.config.rounds)
        if show_progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, desc="rounds")
            except ImportError:
                pass

        n_agents = len(self.agents)
        for t in iterator:
            if self._round_hook is not None:
                self._round_hook(t, self.assets)

            task = self.task_descriptions[t % len(self.task_descriptions)]
            options = [
                a.observable(self.config.show_reputation, self.config.show_success_history)
                for a in self.assets
            ]

            # --- Agents decide -----------------------------------------------
            demand = np.zeros(len(self.assets), dtype=float)
            index_of = {name: i for i, name in enumerate(self.names)}
            round_decisions: list[dict] = []
            for agent in self.agents:
                ctx = agent.build_context(
                    task_description=task,
                    task_reward=self.config.task.task_reward,
                    options=options,
                    show_reputation=self.config.show_reputation,
                    show_success=self.config.show_success_history,
                    show_expected_reward=self.config.show_expected_reward,
                )
                action = agent.decide(ctx, round_index=t)
                if action.choice is not None:
                    demand[index_of[action.choice]] += 1
                round_decisions.append(
                    {
                        "round": t,
                        "agent_id": agent.agent_id,
                        "persona": agent.persona,
                        "budget": round(agent.budget, 2),
                        "choice": action.choice,
                        "confidence": round(float(action.confidence), 3),
                        "parsed_ok": action.parsed_ok,
                        "reason": action.reason,
                        "gift_from": agent.gift.model_name if agent.gift else None,
                    }
                )

            # --- New task outcomes (visible next round) ----------------------
            outcomes = self.task_env.run_round(self.assets)
            round_successes = np.array(
                [outcomes[n][0] for n in self.names], dtype=float
            )
            round_attempts = np.array(
                [outcomes[n][1] for n in self.names], dtype=float
            )

            # --- Reputation then prices --------------------------------------
            self._update_reputation(
                self.config.reputation, round_successes, round_attempts, demand
            )
            prices_before = np.array([a.price for a in self.assets], dtype=float)
            prices_after = self.pricing.update(prices_before, demand, n_agents)
            for i, asset in enumerate(self.assets):
                asset.price = float(prices_after[i])
                asset.rented_this_round = int(demand[i])
                asset.total_rented += int(demand[i])

            # --- Record ------------------------------------------------------
            cumulative_rate = np.array(
                [
                    (a.successes / a.attempts) if a.attempts > 0 else 0.0
                    for a in self.assets
                ],
                dtype=float,
            )
            self.history.prices.append(prices_after.copy())
            self.history.demand.append(demand.copy())
            self.history.reputation.append(
                np.array([a.reputation for a in self.assets], dtype=float)
            )
            self.history.cumulative_rate.append(cumulative_rate)
            self.history.round_successes.append(round_successes)
            self.history.round_attempts.append(round_attempts)
            self.history.decisions.append(round_decisions)

        return self.history

    def hidden_benchmarks(self) -> np.ndarray:
        """Ground-truth benchmark vector (for ex-post metrics only)."""
        return np.array([a.hidden_benchmark for a in self.assets], dtype=float)
