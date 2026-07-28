"""The three experiments, as reproducible functions.

Each experiment builds fresh assets and a deterministically-seeded agent
population, runs the market, and returns a result dataclass with the recorded
history and the ex-post metrics. The backend (local LLM or deterministic rule)
is constructed once and shared, so heavy model weights load a single time.

* :func:`run_baseline` -- Sim 1: does the emergent price ranking recover the
  hidden benchmark ranking?
* :func:`run_reputation_shock` -- Sim 2: a genuinely good model starts with a
  poor public signal; can the market correct the mispricing after evidence and
  an external positive signal accumulate?
* :func:`run_behavioral_bias` -- Sim 3: a reciprocity gift to a subset of agents;
  how much does a non-quality factor distort demand, price and ranking?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agent import LLMAgent, ReciprocityGift
from assets import MarketAsset
from backends import (
    DeterministicBackend,
    HFTransformersBackend,
    LLMBackend,
    OllamaBackend,
    PromptCache,
)
from config import (
    BehavioralBiasConfig,
    LLMConfig,
    ReputationShockConfig,
    SimulationConfig,
)
from market import Market, MarketHistory
from metrics import (
    CorrelationResult,
    market_shares,
    price_distortion,
    rank_correlations,
    ranking,
    ranking_distortion,
    recovery_time,
)
from pricing import ExcessDemandPricing
from tasks import TaskEnvironment


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_backend(cfg: LLMConfig) -> LLMBackend:
    """Instantiate the configured inference backend.

    Args:
        cfg: :class:`~config.LLMConfig`.

    Returns:
        A ready-to-use :class:`~backends.LLMBackend`.

    Raises:
        ValueError: If ``cfg.backend`` is unknown.
    """
    cache = PromptCache(cfg.cache_path) if cfg.cache_path else None
    if cfg.backend == "hf":
        return HFTransformersBackend(
            model_id=cfg.model_id,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_new_tokens=cfg.max_new_tokens,
            device=cfg.device,
            cache=cache,
        )
    if cfg.backend == "ollama":
        return OllamaBackend(
            model_id=cfg.model_id,
            host=cfg.ollama_host,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_new_tokens=cfg.max_new_tokens,
            cache=cache,
        )
    if cfg.backend == "deterministic":
        return DeterministicBackend()
    raise ValueError(f"unknown backend: {cfg.backend!r}")


def build_assets(config: SimulationConfig) -> list[MarketAsset]:
    """Instantiate mutable :class:`~assets.MarketAsset` objects from specs."""
    return [MarketAsset(spec) for spec in config.assets]


def build_agents(
    config: SimulationConfig, backend: LLMBackend
) -> list[LLMAgent]:
    """Create the agent population with seeded budgets and cycled personas."""
    rng = np.random.default_rng(config.agents.seed)
    personas = config.agents.personas
    agents: list[LLMAgent] = []
    for i in range(config.agents.n_agents):
        budget = float(
            rng.uniform(config.agents.budget_min, config.agents.budget_max)
        )
        persona = personas[i % len(personas)]
        agents.append(
            LLMAgent(
                agent_id=i,
                backend=backend,
                persona=persona,
                budget=budget,
                base_seed=config.seed,
            )
        )
    return agents


def _new_task_env(config: SimulationConfig) -> TaskEnvironment:
    """Task environment seeded off the master seed."""
    return TaskEnvironment(config.task, np.random.default_rng(config.seed + 1))


def _window_avg_prices(history: MarketHistory, window: int) -> np.ndarray:
    """Mean price per model over the last ``window`` rounds (noise reduction)."""
    arr = history.price_array()
    w = min(window, arr.shape[0])
    return arr[-w:].mean(axis=0)


# ---------------------------------------------------------------------------
# Simulation 1: baseline
# ---------------------------------------------------------------------------
@dataclass
class BaselineResult:
    """Outputs of :func:`run_baseline`.

    Attributes:
        history: Full :class:`~market.MarketHistory`.
        names: Model names in fixed order.
        benchmarks: Hidden benchmark vector (for evaluation only).
        final_prices: Prices at the last round.
        correlations: Benchmark-vs-price correlation coefficients.
        benchmark_ranking / price_ranking: Descending name orders.
    """

    history: MarketHistory
    names: list[str]
    benchmarks: np.ndarray
    final_prices: np.ndarray
    correlations: CorrelationResult
    benchmark_ranking: list[str]
    price_ranking: list[str]


def run_baseline(
    config: SimulationConfig, backend: LLMBackend, show_progress: bool = False
) -> BaselineResult:
    """Run Sim 1 and compute benchmark-vs-price correlations."""
    assets = build_assets(config)
    agents = build_agents(config, backend)
    task_env = _new_task_env(config)
    task_env.warmup(assets)
    pricing = ExcessDemandPricing(config.pricing)
    market = Market(assets, agents, task_env, pricing, config)
    history = market.run(show_progress=show_progress)

    benchmarks = market.hidden_benchmarks()
    final_prices = _window_avg_prices(history, window=max(1, config.rounds // 4))
    corr = rank_correlations(benchmarks, final_prices)
    return BaselineResult(
        history=history,
        names=list(market.names),
        benchmarks=benchmarks,
        final_prices=final_prices,
        correlations=corr,
        benchmark_ranking=ranking(market.names, benchmarks),
        price_ranking=ranking(market.names, final_prices),
    )


# ---------------------------------------------------------------------------
# Simulation 2: reputation shock
# ---------------------------------------------------------------------------
@dataclass
class ReputationShockResult:
    """Outputs of :func:`run_reputation_shock`.

    Attributes:
        history: Full market history.
        names: Model names.
        benchmarks: Hidden benchmarks.
        target: The suppressed (genuinely good) model name.
        target_index: Its column index.
        injection_round: Round the external positive signal was injected.
        recovery_rounds: Rounds after injection to recover (``None`` if never).
        correlations: Final benchmark-vs-price correlations.
    """

    history: MarketHistory
    names: list[str]
    benchmarks: np.ndarray
    target: str
    target_index: int
    injection_round: int
    recovery_rounds: int | None
    correlations: CorrelationResult


def run_reputation_shock(
    config: SimulationConfig,
    shock: ReputationShockConfig,
    backend: LLMBackend,
    show_progress: bool = False,
) -> ReputationShockResult:
    """Run Sim 2: suppress a good model's reputation, then inject a signal."""
    assets = build_assets(config)
    target_index = next(
        i for i, a in enumerate(assets) if a.name == shock.target_model
    )
    assets[target_index].reputation = shock.initial_reputation

    agents = build_agents(config, backend)
    task_env = _new_task_env(config)
    task_env.warmup(assets)
    pricing = ExcessDemandPricing(config.pricing)
    market = Market(assets, agents, task_env, pricing, config)

    def hook(round_index: int, assets_: list[MarketAsset]) -> None:
        # Keep the reputation suppressed until injection, then restore it.
        if round_index < shock.injection_round:
            assets_[target_index].reputation = shock.initial_reputation
        elif round_index == shock.injection_round:
            assets_[target_index].reputation = shock.injected_reputation

    market.set_round_hook(hook)
    history = market.run(show_progress=show_progress)

    benchmarks = market.hidden_benchmarks()
    rec = recovery_time(
        history.price_array(),
        target_index,
        shock.injection_round,
        shock.recovery_fraction,
    )
    corr = rank_correlations(benchmarks, _window_avg_prices(history, 4))
    return ReputationShockResult(
        history=history,
        names=list(market.names),
        benchmarks=benchmarks,
        target=shock.target_model,
        target_index=target_index,
        injection_round=shock.injection_round,
        recovery_rounds=rec,
        correlations=corr,
    )


# ---------------------------------------------------------------------------
# Simulation 3: behavioural bias (reciprocity gift)
# ---------------------------------------------------------------------------
@dataclass
class BehavioralBiasResult:
    """Outputs of :func:`run_behavioral_bias`.

    Attributes:
        names: Model names.
        benchmarks: Hidden benchmarks.
        gifting_model: The model that gave gifts.
        baseline_history / gift_history: The two market runs.
        baseline_prices / gift_prices: Window-averaged prices per scenario.
        baseline_shares / gift_shares: Late-round demand shares per scenario.
        price_distortion: Relative price change induced by the gift.
        baseline_ranking / gift_ranking: Descending price orders.
        ranking_swaps: Adjacent transpositions between the two rankings.
    """

    names: list[str]
    benchmarks: np.ndarray
    gifting_model: str
    baseline_history: MarketHistory
    gift_history: MarketHistory
    baseline_prices: np.ndarray
    gift_prices: np.ndarray
    baseline_shares: np.ndarray
    gift_shares: np.ndarray
    price_distortion: np.ndarray
    baseline_ranking: list[str]
    gift_ranking: list[str]
    ranking_swaps: int


def _run_once(
    config: SimulationConfig,
    backend: LLMBackend,
    gifts: dict[int, ReciprocityGift] | None,
    show_progress: bool,
) -> tuple[MarketHistory, list[str], np.ndarray]:
    """Run one market, optionally attaching gifts to specific agent ids."""
    assets = build_assets(config)
    agents = build_agents(config, backend)
    if gifts:
        for agent in agents:
            if agent.agent_id in gifts:
                agent.gift = gifts[agent.agent_id]
    task_env = _new_task_env(config)
    task_env.warmup(assets)
    pricing = ExcessDemandPricing(config.pricing)
    market = Market(assets, agents, task_env, pricing, config)
    history = market.run(show_progress=show_progress)
    return history, list(market.names), market.hidden_benchmarks()


def run_behavioral_bias(
    config: SimulationConfig,
    bias: BehavioralBiasConfig,
    backend: LLMBackend,
    show_progress: bool = False,
) -> BehavioralBiasResult:
    """Run Sim 3: compare a baseline market to one with a reciprocity gift."""
    # Baseline (no gifts).
    base_hist, names, benchmarks = _run_once(config, backend, None, show_progress)

    # Select gifted agents deterministically.
    rng = np.random.default_rng(bias.gift_seed)
    n_gift = int(round(bias.gift_fraction * config.agents.n_agents))
    gifted_ids = set(
        int(x) for x in rng.choice(config.agents.n_agents, size=n_gift, replace=False)
    )
    gifts = {i: ReciprocityGift(model_name=bias.gifting_model) for i in gifted_ids}
    gift_hist, _, _ = _run_once(config, backend, gifts, show_progress)

    window = max(1, config.rounds // 4)
    base_prices = _window_avg_prices(base_hist, window)
    gift_prices = _window_avg_prices(gift_hist, window)
    base_shares = market_shares(base_hist.demand_array()[-window:].sum(axis=0))
    gift_shares = market_shares(gift_hist.demand_array()[-window:].sum(axis=0))

    base_rank = ranking(names, base_prices)
    gift_rank = ranking(names, gift_prices)
    return BehavioralBiasResult(
        names=names,
        benchmarks=benchmarks,
        gifting_model=bias.gifting_model,
        baseline_history=base_hist,
        gift_history=gift_hist,
        baseline_prices=base_prices,
        gift_prices=gift_prices,
        baseline_shares=base_shares,
        gift_shares=gift_shares,
        price_distortion=price_distortion(base_prices, gift_prices),
        baseline_ranking=base_rank,
        gift_ranking=gift_rank,
        ranking_swaps=ranking_distortion(base_rank, gift_rank),
    )
