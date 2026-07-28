"""The three experiments of the paper, as reproducible functions.

Each experiment builds an agent population, runs one or more :class:`~market.Market`
instances and returns a typed *result* object bundling the histories and the
derived metrics. ``main.py`` consumes these results to render figures/tables.

Experiments:
    * :func:`run_baseline` (Simulation 1) -- benchmark vs price ranking.
    * :func:`run_reputation_shock` (Simulation 2) -- suppress then restore a
      high-benchmark model's reputation; measure recovery.
    * :func:`run_reciprocity_bias` (Simulation 3) -- give free credits to 20% of
      agents; measure market-share, price and ranking distortion vs baseline.

Agent construction is factored into :func:`build_agents` so every experiment
draws its population identically (same seed -> same base agents) before scenario
specific modifications (gamma, biases) are layered on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agent import Agent, LinearUtility, ReciprocityBias, UtilityFunction
from config import (
    ReciprocityBiasConfig,
    ReputationShockConfig,
    SimulationConfig,
)
from market import Market, MarketHistory
from metrics import (
    CorrelationResult,
    average_prices,
    market_shares,
    price_distortion,
    rank_correlations,
    ranking,
    ranking_distortion,
    recovery_time,
)
from model import Model


# ---------------------------------------------------------------------------
# Agent population builder
# ---------------------------------------------------------------------------
def build_agents(
    config: SimulationConfig,
    gamma_mean: float | None = None,
    utility_fn: UtilityFunction | None = None,
) -> list[Agent]:
    """Construct the heterogeneous agent population from ``config``.

    Sensitivities are drawn from normal distributions (truncated at 0) using a
    dedicated generator seeded from ``config.seed`` so that populations are
    reproducible and *independent* of the market's own RNG stream.

    Args:
        config: Simulation configuration (uses ``config.agents``).
        gamma_mean: Override for reputation-sensitivity mean (scenarios that
            want agents to care about reputation pass a positive value). If
            ``None``, the population default is used.
        utility_fn: Shared utility strategy for all agents. A fresh
            :class:`~agent.LinearUtility` is used if ``None``. Pass any callable
            to swap the utility model globally.

    Returns:
        List of :class:`~agent.Agent`.
    """
    ap = config.agents
    rng = np.random.default_rng(config.seed + 10_000)
    gmean = ap.gamma_mean if gamma_mean is None else gamma_mean
    fn = utility_fn or LinearUtility()

    agents: list[Agent] = []
    for i in range(ap.n_agents):
        budget = max(0.0, rng.normal(ap.budget_mean, ap.budget_std))
        beta = max(0.0, rng.normal(ap.beta_mean, ap.beta_std))
        lam = max(0.0, rng.normal(ap.lambda_mean, ap.lambda_std))
        gamma = max(0.0, rng.normal(gmean, ap.gamma_std))
        agents.append(
            Agent(
                agent_id=i,
                budget=budget,
                beta=beta,
                lambda_=lam,
                gamma=gamma,
                noise_std=ap.noise_std,
                utility_fn=fn,
            )
        )
    return agents


# ---------------------------------------------------------------------------
# Simulation 1 -- baseline
# ---------------------------------------------------------------------------
@dataclass
class BaselineResult:
    """Outputs of Simulation 1."""

    config: SimulationConfig
    history: MarketHistory
    model_names: list[str]
    benchmark: np.ndarray
    final_prices: np.ndarray
    correlations: CorrelationResult
    benchmark_ranking: list[str]
    price_ranking: list[str]


def run_baseline(
    config: SimulationConfig | None = None, show_progress: bool = False
) -> BaselineResult:
    """Run the baseline market and compare price vs benchmark rankings."""
    config = config or SimulationConfig()
    agents = build_agents(config)
    market = Market(config, agents)
    history = market.run(show_progress=show_progress)

    names = market.history.model_names
    benchmark = market.benchmark_vector()
    final_prices = history.final_prices()
    corr = rank_correlations(benchmark, final_prices)
    return BaselineResult(
        config=config,
        history=history,
        model_names=names,
        benchmark=benchmark,
        final_prices=final_prices,
        correlations=corr,
        benchmark_ranking=ranking(benchmark, names),
        price_ranking=ranking(final_prices, names),
    )


# ---------------------------------------------------------------------------
# Simulation 2 -- reputation shock and recovery
# ---------------------------------------------------------------------------
@dataclass
class ReputationShockResult:
    """Outputs of Simulation 2."""

    config: SimulationConfig
    scenario: ReputationShockConfig
    history: MarketHistory
    model_names: list[str]
    suppressed_index: int
    injection_round: int
    price_recovery_rounds: int | None
    demand_recovery_rounds: int | None
    correlations_final: CorrelationResult


def run_reputation_shock(
    config: SimulationConfig | None = None,
    scenario: ReputationShockConfig | None = None,
    show_progress: bool = False,
) -> ReputationShockResult:
    """Suppress a high-benchmark model's reputation, then inject a positive signal.

    The agents' utility includes reputation (``gamma > 0``), so the suppressed
    model is under-bought and under-priced until, at ``injection_round``, an
    independent benchmark / proof of performance restores its reputation. We
    then measure how many rounds price and demand take to catch up to the
    round-wise market leader.
    """
    config = config or SimulationConfig()
    scenario = scenario or ReputationShockConfig()

    # Reputation must matter -> use the scenario's gamma for the population.
    agents = build_agents(config, gamma_mean=scenario.gamma_mean)

    # Build models with the suppressed reputation baked in.
    models: list[Model] = []
    for spec in config.models:
        m = Model(spec)
        if m.name == scenario.suppressed_model:
            m.reputation = scenario.suppressed_reputation
        else:
            m.reputation = scenario.baseline_reputation
        models.append(m)

    market = Market(config, agents, models=models)
    sup_idx = [m.name for m in models].index(scenario.suppressed_model)

    def hook(mkt: Market, round_index: int) -> None:
        # Publish the positive signal exactly at the injection round.
        if round_index == scenario.injection_round:
            mkt.models[sup_idx].reputation = scenario.restored_reputation

    market.set_round_hook(hook)
    history = market.run(show_progress=show_progress)

    prices = history.prices
    demand = history.demand
    # Reference = round-wise maximum across the *other* models.
    other = [i for i in range(len(models)) if i != sup_idx]
    price_ref = prices[:, other].max(axis=1)
    demand_ref = demand[:, other].max(axis=1)

    price_rec = recovery_time(
        prices[:, sup_idx], price_ref, scenario.injection_round, scenario.recovery_fraction
    )
    demand_rec = recovery_time(
        demand[:, sup_idx], demand_ref, scenario.injection_round, scenario.recovery_fraction
    )

    return ReputationShockResult(
        config=config,
        scenario=scenario,
        history=history,
        model_names=[m.name for m in models],
        suppressed_index=sup_idx,
        injection_round=scenario.injection_round,
        price_recovery_rounds=price_rec,
        demand_recovery_rounds=demand_rec,
        correlations_final=rank_correlations(
            market.benchmark_vector(), history.final_prices()
        ),
    )


# ---------------------------------------------------------------------------
# Simulation 3 -- reciprocity bias
# ---------------------------------------------------------------------------
@dataclass
class ReciprocityBiasResult:
    """Outputs of Simulation 3 (baseline vs gift scenario)."""

    config: SimulationConfig
    scenario: ReciprocityBiasConfig
    model_names: list[str]
    baseline_history: MarketHistory
    gift_history: MarketHistory
    gifting_index: int
    baseline_shares: np.ndarray
    gift_shares: np.ndarray
    price_distortion: np.ndarray
    ranking_distortion: dict[str, float]
    n_gifted: int


def run_reciprocity_bias(
    config: SimulationConfig | None = None,
    scenario: ReciprocityBiasConfig | None = None,
    share_window: int | None = None,
    show_progress: bool = False,
) -> ReciprocityBiasResult:
    """Compare a clean market to one where a model buys loyalty with free credits.

    20% of agents (by default) receive free credits from ``gifting_model`` and,
    via :class:`~agent.ReciprocityBias`, assign it extra utility. We compare
    market shares, prices and benchmark-agreement against a bias-free baseline
    run on the *same* population and seed.
    """
    config = config or SimulationConfig()
    scenario = scenario or ReciprocityBiasConfig()
    window = share_window if share_window is not None else config.rounds // 3

    names = [s.name for s in config.models]
    gift_idx = names.index(scenario.gifting_model)

    # --- baseline (no bias) ---
    baseline_agents = build_agents(config)
    baseline_market = Market(config, baseline_agents)
    baseline_history = baseline_market.run(show_progress=show_progress)

    # --- gift scenario: same population, add reciprocity bias to a subset ---
    gift_agents = build_agents(config)
    gift_rng = np.random.default_rng(scenario.gift_seed)
    n_gifted = int(round(scenario.gift_fraction * len(gift_agents)))
    gifted_ids = gift_rng.choice(len(gift_agents), size=n_gifted, replace=False)
    for aid in gifted_ids:
        gift_agents[aid].add_bias(
            ReciprocityBias(scenario.gifting_model, scenario.reciprocity_strength)
        )
    gift_market = Market(config, gift_agents)
    gift_history = gift_market.run(show_progress=show_progress)

    baseline_shares = market_shares(baseline_history, window=window)
    gift_shares = market_shares(gift_history, window=window)
    # Equilibrium-window-averaged prices are far less noisy than a single
    # final-round snapshot when comparing the two runs.
    baseline_avg = average_prices(baseline_history, window=window)
    gift_avg = average_prices(gift_history, window=window)
    pdist = price_distortion(baseline_avg, gift_avg)
    rdist = ranking_distortion(
        baseline_market.benchmark_vector(),
        baseline_avg,
        gift_avg,
    )

    return ReciprocityBiasResult(
        config=config,
        scenario=scenario,
        model_names=names,
        baseline_history=baseline_history,
        gift_history=gift_history,
        gifting_index=gift_idx,
        baseline_shares=baseline_shares,
        gift_shares=gift_shares,
        price_distortion=pdist,
        ranking_distortion=rdist,
        n_gifted=n_gifted,
    )
