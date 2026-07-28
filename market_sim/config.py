"""Configuration objects for the ComputeCoin market-evaluation simulator.

This module centralises every tunable parameter of the framework in small,
immutable-by-convention dataclasses. Nothing here performs any computation; the
objects are plain containers passed to the market, agents and pricing rule.

The design goals are:

* **Reproducibility** -- every stochastic scenario carries an explicit integer
  ``seed``. Given the same config, ``main.py`` produces byte-identical numeric
  results.
* **Modularity** -- model specs, agent population parameters, the pricing rule
  and per-scenario options are separate objects so they can be recombined.
* **Extensibility** -- utility weights and behavioural-bias parameters live in
  dedicated fields, so new mechanisms can be added without touching the market
  loop.

All monetary/score quantities are dimensionless "toy" units: the point of the
simulator is *relative* comparison (does the price ranking match the benchmark
ranking?), not realistic finance.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    """Static description of a single AI model sold on the market.

    Attributes:
        name: Human-readable identifier (e.g. ``"Model A"``).
        benchmark_score: Exogenous "ground-truth" quality of the model on a
            benchmark, on an arbitrary scale (higher is better). This is the
            hidden variable whose ranking we try to recover from market prices.
        initial_price: Price (in ComputeCoin) of one credit at round 0.
        supply: Number of credits available per round. ``None`` means unlimited
            supply (the baseline assumption); a finite value caps *fulfilled*
            purchases while intended demand is still recorded for pricing.
        reputation: Initial soft signal of trustworthiness, on ``[0, 1]``. In
            Simulation 1 all reputations are equal; Simulations 2 and 3 perturb
            it.
    """

    name: str
    benchmark_score: float
    initial_price: float = 10.0
    supply: float | None = None
    reputation: float = 1.0


def default_model_specs() -> list[ModelSpec]:
    """Return the canonical four-model roster used throughout the paper.

    Benchmarks are deliberately well separated (95 / 90 / 80 / 70) so that a
    faithful market should reproduce the ordering A > B > C > D.
    """

    return [
        ModelSpec(name="Model A", benchmark_score=95.0, initial_price=10.0),
        ModelSpec(name="Model B", benchmark_score=90.0, initial_price=10.0),
        ModelSpec(name="Model C", benchmark_score=80.0, initial_price=10.0),
        ModelSpec(name="Model D", benchmark_score=70.0, initial_price=10.0),
    ]


# ---------------------------------------------------------------------------
# Agent population
# ---------------------------------------------------------------------------
@dataclass
class AgentPopulationConfig:
    """Parameters governing the heterogeneous population of buying agents.

    Each agent draws its individual sensitivities from distributions centred on
    the ``*_mean`` values with spread ``*_std`` (truncated at 0). Setting a std
    to 0 yields a homogeneous population, which is convenient for debugging.

    Attributes:
        n_agents: Number of autonomous agents ``M``.
        budget_mean / budget_std: Per-round spending power. Budget is refreshed
            every round (agents buy at most one credit per round), so this only
            constrains *which* models are affordable, never exhausts over time.
        beta_mean / beta_std: Sensitivity to (normalised) benchmark score.
        lambda_mean / lambda_std: Sensitivity to (normalised) price.
        gamma_mean / gamma_std: Sensitivity to (normalised) reputation. Left at
            0 in Simulation 1 (agents ignore reputation) and raised in
            Simulations 2 and 3.
        noise_std: Standard deviation of i.i.d. Gumbel-like utility noise added
            per (agent, model, round). Small noise avoids degenerate ties and
            models bounded rationality.
    """

    n_agents: int = 200
    budget_mean: float = 100.0
    budget_std: float = 0.0
    beta_mean: float = 1.0
    beta_std: float = 0.2
    lambda_mean: float = 1.0
    lambda_std: float = 0.2
    gamma_mean: float = 0.0
    gamma_std: float = 0.0
    noise_std: float = 0.05


# ---------------------------------------------------------------------------
# Pricing rule
# ---------------------------------------------------------------------------
@dataclass
class PricingConfig:
    """Parameters of the excess-demand price-update rule.

    The rule is ``p_new = p_old * exp(alpha * (demand - mean_demand) / mean_demand)``
    with guards for the degenerate ``mean_demand == 0`` case.

    Attributes:
        alpha: Price responsiveness to excess demand. Larger ``alpha`` -> faster,
            more volatile adjustment.
        min_price: Lower clamp to keep prices strictly positive.
        max_price: Upper clamp to avoid numerical overflow in ``exp``.
    """

    alpha: float = 0.15
    min_price: float = 0.01
    max_price: float = 1.0e6


# ---------------------------------------------------------------------------
# Top-level simulation config
# ---------------------------------------------------------------------------
@dataclass
class SimulationConfig:
    """Everything needed to run one experiment end-to-end.

    Attributes:
        models: Roster of :class:`ModelSpec`.
        agents: Population parameters.
        pricing: Pricing-rule parameters.
        rounds: Number of market rounds ``T``.
        seed: Master RNG seed (reproducibility).
        normalization: ``"minmax"`` or ``"zscore"`` -- how benchmark/price/
            reputation are normalised before entering the utility function.
    """

    models: list[ModelSpec] = field(default_factory=default_model_specs)
    agents: AgentPopulationConfig = field(default_factory=AgentPopulationConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    rounds: int = 60
    seed: int = 42
    normalization: str = "minmax"


# ---------------------------------------------------------------------------
# Scenario-specific configs
# ---------------------------------------------------------------------------
@dataclass
class ReputationShockConfig:
    """Options for Simulation 2 (reputation shock and recovery).

    Attributes:
        suppressed_model: Name of the high-benchmark model whose reputation is
            artificially low at the start.
        suppressed_reputation: Initial (low) reputation of that model.
        baseline_reputation: Reputation of every other model.
        injection_round: Round at which a positive signal (independent
            benchmark, proof of performance, ...) is published.
        restored_reputation: Reputation assigned to the suppressed model at the
            injection round.
        gamma_mean: Reputation sensitivity of the population for this scenario
            (must be > 0 for reputation to matter).
        recovery_fraction: A model is deemed "recovered" once its metric reaches
            this fraction of the top model's metric.
    """

    suppressed_model: str = "Model A"
    suppressed_reputation: float = 0.1
    baseline_reputation: float = 1.0
    injection_round: int = 30
    restored_reputation: float = 1.0
    gamma_mean: float = 2.0
    recovery_fraction: float = 0.9


@dataclass
class ReciprocityBiasConfig:
    """Options for Simulation 3 (behavioural / reciprocity bias).

    Attributes:
        gifting_model: Model that distributes free credits to a subset of
            agents to buy loyalty. Defaults to the *lowest*-benchmark model
            ("Model D"): the cleanest astroturfing narrative is a weak provider
            buying loyalty, so we can watch how far its price departs from what
            its benchmark justifies.
        gift_fraction: Fraction of the agent population that receives the gift.
            Note the sharp threshold at ``1 / n_models``: below it the excess-
            demand market is robust (ranking preserved, gradient merely
            compressed); above it the biased faction can invert the ranking.
        reciprocity_strength: Additive utility bonus a gifted agent assigns to
            the gifting model (in normalised-utility units).
        gift_seed: Dedicated seed for selecting gifted agents, independent of
            the master seed so the *same* agents can be studied across configs.
    """

    gifting_model: str = "Model D"
    gift_fraction: float = 0.2
    reciprocity_strength: float = 0.8
    gift_seed: int = 7


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
@dataclass
class OutputConfig:
    """Where and how figures/tables are written.

    Attributes:
        output_dir: Directory for figures and CSV summaries.
        dpi: Raster resolution for saved PNGs (300 = publication quality).
        save_pdf: Also emit vector PDF copies of every figure.
        fig_format: Primary raster format.
    """

    output_dir: str = "outputs"
    dpi: int = 300
    save_pdf: bool = True
    fig_format: str = "png"
