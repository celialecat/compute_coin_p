"""Command-line entry point for the LLM-agent market-evaluation experiments.

Examples:
    # Fast, no-LLM ablation (rule-based agents) -- good for CI / smoke tests:
    python main.py --backend deterministic --sim all

    # Real local LLM agents (downloads the model on first run):
    python main.py --backend hf --model-id Qwen/Qwen2.5-1.5B-Instruct --sim all

    # Local Ollama server:
    python main.py --backend ollama --model-id qwen2.5:1.5b --sim 1

Outputs (under ``--out``): six figures (PNG + PDF), per-round CSV logs
(prices/demand/reputation/decisions), and a ``summary_*.json`` per simulation.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

import pandas as pd

import plots
from backends import LLMBackend
from config import (
    BehavioralBiasConfig,
    OutputConfig,
    ReputationShockConfig,
    SimulationConfig,
)
from simulation import (
    build_backend,
    run_baseline,
    run_behavioral_bias,
    run_reputation_shock,
)


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
def _decisions_frame(history) -> pd.DataFrame:
    """Flatten per-round, per-agent decisions into a tidy DataFrame."""
    rows = [d for round_ in history.decisions for d in round_]
    return pd.DataFrame(rows)


def _series_frame(history, kind: str) -> pd.DataFrame:
    """Build a rounds x models DataFrame for prices/demand/reputation."""
    if kind == "prices":
        arr = history.price_array()
    elif kind == "demand":
        arr = history.demand_array()
    else:
        arr = history.reputation_array()
    df = pd.DataFrame(arr, columns=history.names)
    df.insert(0, "round", range(len(df)))
    return df


def _write_history(history, out: str, tag: str) -> None:
    """Persist all time series and decisions for one market run."""
    _series_frame(history, "prices").to_csv(
        os.path.join(out, f"{tag}_prices.csv"), index=False
    )
    _series_frame(history, "demand").to_csv(
        os.path.join(out, f"{tag}_demand.csv"), index=False
    )
    _series_frame(history, "reputation").to_csv(
        os.path.join(out, f"{tag}_reputation.csv"), index=False
    )
    _decisions_frame(history).to_csv(
        os.path.join(out, f"{tag}_decisions.csv"), index=False
    )


def _dump_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


# ---------------------------------------------------------------------------
# Simulation runners
# ---------------------------------------------------------------------------
def run_sim1(config: SimulationConfig, backend: LLMBackend, out: OutputConfig) -> None:
    """Run and report Simulation 1 (baseline correlation)."""
    print("\n=== Simulation 1: baseline market ===")
    res = run_baseline(config, backend, show_progress=True)
    print("Benchmark ranking:", " > ".join(res.benchmark_ranking))
    print("Price ranking:    ", " > ".join(res.price_ranking))
    c = res.correlations
    print(f"Spearman={c.spearman:.3f}  Kendall={c.kendall:.3f}  Pearson={c.pearson:.3f}")

    d = out.output_dir
    plots.figure_benchmark_vs_price(res, d, out.dpi, out.save_pdf)
    plots.figure_price_evolution(res, d, out.dpi, out.save_pdf)
    plots.figure_demand_evolution(res, d, out.dpi, out.save_pdf)
    plots.figure_correlation_matrix(res.correlations, d, out.dpi, out.save_pdf)
    _write_history(res.history, d, "sim1")
    _dump_json(
        {
            "benchmark_ranking": res.benchmark_ranking,
            "price_ranking": res.price_ranking,
            "final_prices": dict(zip(res.names, res.final_prices.tolist())),
            "benchmarks": dict(zip(res.names, res.benchmarks.tolist())),
            "correlations": res.correlations.as_dict(),
        },
        os.path.join(d, "summary_sim1.json"),
    )


def run_sim2(
    config: SimulationConfig,
    shock: ReputationShockConfig,
    backend: LLMBackend,
    out: OutputConfig,
) -> None:
    """Run and report Simulation 2 (reputation shock and recovery)."""
    print("\n=== Simulation 2: reputation shock ===")
    res = run_reputation_shock(config, shock, backend, show_progress=True)
    print(f"Suppressed model: {res.target} (injection at round {res.injection_round})")
    if res.recovery_rounds is None:
        print("No full price recovery within the horizon.")
    else:
        print(f"Recovered {res.recovery_rounds} rounds after the positive signal.")

    d = out.output_dir
    plots.figure_recovery(res, d, out.dpi, out.save_pdf)
    _write_history(res.history, d, "sim2")
    _dump_json(
        {
            "target": res.target,
            "injection_round": res.injection_round,
            "recovery_rounds": res.recovery_rounds,
            "correlations": res.correlations.as_dict(),
            "benchmarks": dict(zip(res.names, res.benchmarks.tolist())),
        },
        os.path.join(d, "summary_sim2.json"),
    )


def run_sim3(
    config: SimulationConfig,
    bias: BehavioralBiasConfig,
    backend: LLMBackend,
    out: OutputConfig,
) -> None:
    """Run and report Simulation 3 (reciprocity-bias distortion)."""
    print("\n=== Simulation 3: reciprocity bias ===")
    res = run_behavioral_bias(config, bias, backend, show_progress=True)
    gi = res.names.index(res.gifting_model)
    print(f"Gifting model: {res.gifting_model}")
    print("Baseline price ranking:", " > ".join(res.baseline_ranking))
    print("Gift price ranking:    ", " > ".join(res.gift_ranking))
    print(
        f"Gifting-model price distortion: {res.price_distortion[gi] * 100:+.1f}%  "
        f"(ranking transpositions: {res.ranking_swaps})"
    )

    d = out.output_dir
    plots.figure_reciprocity(res, d, out.dpi, out.save_pdf)
    _write_history(res.baseline_history, d, "sim3_baseline")
    _write_history(res.gift_history, d, "sim3_gift")
    _dump_json(
        {
            "gifting_model": res.gifting_model,
            "baseline_ranking": res.baseline_ranking,
            "gift_ranking": res.gift_ranking,
            "ranking_swaps": res.ranking_swaps,
            "price_distortion": dict(zip(res.names, res.price_distortion.tolist())),
            "baseline_shares": dict(zip(res.names, res.baseline_shares.tolist())),
            "gift_shares": dict(zip(res.names, res.gift_shares.tolist())),
        },
        os.path.join(d, "summary_sim3.json"),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim", choices=["1", "2", "3", "all"], default="all")
    p.add_argument("--backend", choices=["hf", "ollama", "deterministic"], default="hf")
    p.add_argument("--model-id", default=None, help="override backend model id")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--agents", type=int, default=None)
    p.add_argument("--alpha", type=float, default=None, help="price responsiveness")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs")
    p.add_argument("--no-pdf", action="store_true")
    p.add_argument("--no-reputation", action="store_true")
    p.add_argument("--no-success-history", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    return p


def config_from_args(args: argparse.Namespace) -> SimulationConfig:
    """Assemble a :class:`~config.SimulationConfig` from CLI arguments."""
    config = SimulationConfig(seed=args.seed)
    config.llm.backend = args.backend
    if args.model_id:
        config.llm.model_id = args.model_id
    if args.temperature is not None:
        config.llm.temperature = args.temperature
    if args.no_cache:
        config.llm.cache_path = None
    elif config.llm.cache_path:
        config.llm.cache_path = os.path.join(args.out, "llm_cache.json")
    if args.rounds is not None:
        config.rounds = args.rounds
    if args.agents is not None:
        config.agents.n_agents = args.agents
    if args.alpha is not None:
        config.pricing.alpha = args.alpha
    config.show_reputation = not args.no_reputation
    config.show_success_history = not args.no_success_history
    return config


def main() -> None:
    """Parse arguments, run the requested simulations, write outputs."""
    args = build_parser().parse_args()
    os.makedirs(args.out, exist_ok=True)
    config = config_from_args(args)
    out = OutputConfig(output_dir=args.out, save_pdf=not args.no_pdf)

    print("Backend:", config.llm.backend, "| model:", config.llm.model_id)
    print("Config:", json.dumps(dataclasses.asdict(config.task), default=float))
    backend = build_backend(config.llm)

    if args.sim in ("1", "all"):
        run_sim1(config, backend, out)
    if args.sim in ("2", "all"):
        run_sim2(config, ReputationShockConfig(), backend, out)
    if args.sim in ("3", "all"):
        run_sim3(config, BehavioralBiasConfig(), backend, out)

    # Persist the prompt cache if the backend uses one.
    cache = getattr(backend, "cache", None)
    if cache is not None:
        cache.flush()
    print("\nDone. Outputs written to:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
