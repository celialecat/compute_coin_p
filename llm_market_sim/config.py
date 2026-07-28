"""Configuration objects for the LLM-agent market-evaluation simulator.

This framework redesigns the earlier heuristic simulator (``market_sim/``) to
satisfy a strict scientific constraint: **model quality is never injected into
agent decisions**. The hidden benchmark score is used only to (1) generate the
ground-truth task-success process and (2) evaluate, ex post, the correlation
between the emergent price ranking and the benchmark ranking.

Agents are *real* local LLMs. They observe only market-visible signals (quoted
price, reputation, observed success/failure history, their budget) and choose a
model to rent for a task. Prices then move by excess demand — with no benchmark
term anywhere in the loop.

Everything here is a plain dataclass (no logic), so parameters can be recombined
and logged for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Model (market asset) definitions
# ---------------------------------------------------------------------------
@dataclass
class AssetSpec:
    """Static description of one AI model traded on the market.

    Attributes:
        name: Public, quality-neutral identifier shown to agents (e.g.
            ``"model-orion"``). Deliberately NOT informative about quality.
        hidden_benchmark: Ground-truth quality in ``[0, 100]``. **Never shown to
            agents.** Used only to drive the task-success process and to compute
            ex-post correlations.
        initial_price: Quoted price of one task-rental at round 0 (in CC).
        initial_reputation: Public reputation signal in ``[0, 1]`` (optional,
            observable). Defaults to a neutral 0.5.
    """

    name: str
    hidden_benchmark: float
    initial_price: float = 20.0
    initial_reputation: float = 0.5


def default_assets() -> list[AssetSpec]:
    """Four models with well-separated hidden benchmarks and neutral names.

    Names are intentionally opaque so an LLM cannot guess quality from the label.
    The benchmark order orion > vega > lyra > draco (92/81/68/55) is the hidden
    ground truth the market should try to recover.
    """

    return [
        AssetSpec(name="model-orion", hidden_benchmark=92.0),
        AssetSpec(name="model-vega", hidden_benchmark=81.0),
        AssetSpec(name="model-lyra", hidden_benchmark=68.0),
        AssetSpec(name="model-draco", hidden_benchmark=55.0),
    ]


# ---------------------------------------------------------------------------
# Task-outcome (ground-truth -> observable signal) channel
# ---------------------------------------------------------------------------
@dataclass
class TaskConfig:
    """How hidden benchmark quality becomes a *noisy, observable* success signal.

    This is the ONLY channel from ground truth to the market. Each round a model
    attempts ``tasks_per_round`` tasks and succeeds independently with a
    probability derived from its hidden benchmark via a logistic map. Agents see
    the accumulated success/failure counts — never the benchmark or the
    underlying probability.

    Attributes:
        tasks_per_round: Number of Bernoulli task attempts generated per model
            per round (the observation batch size; larger => less noisy signal).
        success_midpoint: Benchmark value mapped to a 50% success probability.
        success_slope: Logistic slope; larger => sharper separation between good
            and bad models' success probabilities.
        task_reward: CC paid to an agent when its rented model succeeds. Chosen
            well above prices so success dominates price in the decision, which
            is what lets willingness-to-pay track quality.
        warmup_tasks: Optional pre-seeded task attempts before round 0 so agents
            start with a (noisy) prior instead of empty history.
    """

    tasks_per_round: int = 8
    success_midpoint: float = 60.0
    success_slope: float = 0.12
    task_reward: float = 100.0
    warmup_tasks: int = 6


# ---------------------------------------------------------------------------
# LLM backend
# ---------------------------------------------------------------------------
@dataclass
class LLMConfig:
    """Which local model to run and how to decode it.

    Attributes:
        backend: ``"hf"`` (Hugging Face transformers, local), ``"ollama"``
            (local Ollama server) or ``"deterministic"`` (a rule-based, no-LLM
            ablation baseline that uses only observable signals).
        model_id: Model identifier for the chosen backend (e.g.
            ``"Qwen/Qwen2.5-1.5B-Instruct"`` for hf, ``"qwen2.5:1.5b"`` for
            ollama). Ignored by the deterministic backend.
        temperature: Sampling temperature. ``0`` => greedy/deterministic.
        top_p: Nucleus sampling parameter (used when ``temperature > 0``).
        max_new_tokens: Generation budget per decision (kept small for speed).
        ollama_host: Base URL of a running Ollama server.
        cache_path: If set, prompts+responses are cached here (JSON) so repeated
            identical prompts are not re-inferred — speeds up reruns and keeps
            results identical.
        device: ``"cpu"``, ``"cuda"`` or ``"auto"`` for the hf backend.
    """

    backend: str = "hf"
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    temperature: float = 0.7
    top_p: float = 0.9
    max_new_tokens: int = 64
    ollama_host: str = "http://127.0.0.1:11434"
    cache_path: str | None = "outputs/llm_cache.json"
    device: str = "cpu"


# ---------------------------------------------------------------------------
# Agent population
# ---------------------------------------------------------------------------
@dataclass
class AgentPopulationConfig:
    """The population of LLM buyers.

    Heterogeneity comes from *personas* (risk attitudes) and per-agent budgets,
    NOT from any quality information. Personas disperse demand across models so
    prices can differentiate.

    Attributes:
        n_agents: Number of LLM agents ``M`` acting each round.
        budget_min / budget_max: Uniform range for per-round budgets (CC).
        personas: Persona labels cycled across the population; each maps to a
            short risk-attitude instruction in :mod:`prompts` (never quality).
        seed: Seed for drawing budgets and persona assignment.
    """

    n_agents: int = 8
    budget_min: float = 60.0
    budget_max: float = 120.0
    personas: list[str] = field(
        default_factory=lambda: [
            "balanced",
            "quality_seeker",
            "bargain_hunter",
            "risk_averse",
            "explorer",
        ]
    )
    seed: int = 123


# ---------------------------------------------------------------------------
# Pricing rule
# ---------------------------------------------------------------------------
@dataclass
class PricingConfig:
    """Excess-demand price update parameters (no benchmark term).

    ``price_new = clip(price_old * exp(alpha * normalized_excess_demand))``.

    Attributes:
        alpha: Responsiveness to excess demand.
        supply_per_model: Nominal supply used to define excess demand
            (``demand - supply``), normalised by population size.
        min_price / max_price: Clamps for numerical safety.
    """

    alpha: float = 0.35
    supply_per_model: float | None = None  # None => average demand as reference
    min_price: float = 1.0
    max_price: float = 1.0e5


# ---------------------------------------------------------------------------
# Reputation dynamics
# ---------------------------------------------------------------------------
@dataclass
class ReputationConfig:
    """How the observable reputation signal evolves from usage.

    Reputation is a slow, public signal distinct from the raw success counts: it
    is an EMA of realised success among *rented* tasks, so it reflects what the
    crowd has actually experienced. It is observable but never equals the hidden
    benchmark.

    Attributes:
        enabled: If ``False``, reputation stays at its initial value and is
            still shown (static signal).
        ema_alpha: Weight on the newest round's realised success rate.
        update_from_usage: If ``True``, only rounds where the model was rented
            update its reputation (usage-driven); else all task outcomes do.
    """

    enabled: bool = True
    ema_alpha: float = 0.3
    update_from_usage: bool = True


# ---------------------------------------------------------------------------
# Top-level experiment config
# ---------------------------------------------------------------------------
@dataclass
class SimulationConfig:
    """Everything needed to run one experiment end-to-end.

    Attributes:
        assets: Roster of :class:`AssetSpec`.
        task: Task-outcome channel parameters.
        llm: LLM backend + decoding parameters.
        agents: Agent-population parameters.
        pricing: Pricing-rule parameters.
        reputation: Reputation-dynamics parameters.
        rounds: Number of market rounds ``T``.
        seed: Master seed (task outcomes + per-call LLM seeds derive from it).
        show_reputation: Whether reputation is included in agent prompts.
        show_success_history: Whether observed success counts are shown.
        show_expected_reward: Whether the observed-based expected-earnings aid
            (observed_rate * task_reward) is shown; disable to ablate it.
    """

    assets: list[AssetSpec] = field(default_factory=default_assets)
    task: TaskConfig = field(default_factory=TaskConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    agents: AgentPopulationConfig = field(default_factory=AgentPopulationConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    reputation: ReputationConfig = field(default_factory=ReputationConfig)
    rounds: int = 12
    seed: int = 42
    show_reputation: bool = True
    show_success_history: bool = True
    show_expected_reward: bool = True


# ---------------------------------------------------------------------------
# Scenario configs
# ---------------------------------------------------------------------------
@dataclass
class ReputationShockConfig:
    """Simulation 2: a high-quality model with an initially poor public signal.

    Attributes:
        target_model: The genuinely good model given a bad start.
        initial_reputation: Its (low) reputation at round 0.
        injection_round: Round at which an external positive signal appears.
        injected_reputation: Reputation set at the injection round.
        recovery_fraction: A model is "recovered" once its price reaches this
            fraction of the round-wise leader's price.
    """

    target_model: str = "model-orion"
    initial_reputation: float = 0.05
    injection_round: int = 6
    injected_reputation: float = 0.8
    recovery_fraction: float = 0.9


@dataclass
class BehavioralBiasConfig:
    """Simulation 3: reciprocity gift bias, kept separate from quality.

    Attributes:
        gifting_model: Model that gives free credits to a subset of agents.
        gift_fraction: Fraction of agents who receive the gift.
        gift_seed: Seed for selecting gifted agents.
    """

    gifting_model: str = "model-lyra"
    gift_fraction: float = 0.5
    gift_seed: int = 7


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
@dataclass
class OutputConfig:
    """Where and how figures/logs are written.

    Attributes:
        output_dir: Directory for figures, CSV summaries and JSON logs.
        dpi: Raster resolution for PNGs.
        save_pdf: Also emit vector PDFs.
        fig_format: Primary raster format.
    """

    output_dir: str = "outputs"
    dpi: int = 300
    save_pdf: bool = True
    fig_format: str = "png"
