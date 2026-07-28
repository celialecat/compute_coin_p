"""Command-line entry point running all three ComputeCoin market experiments.

Usage::

    python main.py                 # run all simulations, write figures + tables
    python main.py --sim 1         # run only Simulation 1
    python main.py --rounds 100 --agents 400 --seed 7 --out outputs

The script is deterministic given ``--seed``. It writes six publication-quality
figures and CSV summaries to the output directory, and prints a concise report
(rankings + correlation/distortion metrics) to stdout for quick inspection.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from config import (
    AgentPopulationConfig,
    OutputConfig,
    PricingConfig,
    ReciprocityBiasConfig,
    ReputationShockConfig,
    SimulationConfig,
    default_model_specs,
)
from plots import (
    figure_benchmark_vs_price,
    figure_correlation_matrix,
    figure_demand_evolution,
    figure_price_evolution,
    figure_recovery,
    figure_reciprocity,
)
from simulation import (
    run_baseline,
    run_reciprocity_bias,
    run_reputation_shock,
)


def build_config(args: argparse.Namespace) -> SimulationConfig:
    """Assemble a :class:`~config.SimulationConfig` from CLI arguments."""
    return SimulationConfig(
        models=default_model_specs(),
        agents=AgentPopulationConfig(n_agents=args.agents),
        pricing=PricingConfig(alpha=args.alpha),
        rounds=args.rounds,
        seed=args.seed,
        normalization=args.normalization,
    )


def _print_header(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def run_sim1(config: SimulationConfig, out: OutputConfig) -> None:
    """Run Simulation 1 and write its figures + a correlation table."""
    _print_header("SIMULATION 1 — Baseline market")
    res = run_baseline(config, show_progress=True)
    print("Benchmark ranking :", " > ".join(res.benchmark_ranking))
    print("Price ranking     :", " > ".join(res.price_ranking))
    c = res.correlations
    print(
        f"Correlations (benchmark vs price):  "
        f"Spearman={c.spearman:.3f} (p={c.spearman_p:.3f})  "
        f"Kendall={c.kendall:.3f} (p={c.kendall_p:.3f})  "
        f"Pearson={c.pearson:.3f} (p={c.pearson_p:.3f})"
    )

    figure_benchmark_vs_price(res, out)
    figure_price_evolution(res, out)
    figure_demand_evolution(res, out)
    figure_correlation_matrix(res, out)

    # CSV summaries.
    df = pd.DataFrame(
        {
            "model": res.model_names,
            "benchmark": res.benchmark,
            "final_price": res.final_prices,
            "final_demand": res.history.demand[-1],
        }
    )
    df.to_csv(os.path.join(out.output_dir, "sim1_summary.csv"), index=False)
    pd.DataFrame([c.as_dict()]).to_csv(
        os.path.join(out.output_dir, "sim1_correlations.csv"), index=False
    )


def run_sim2(config: SimulationConfig, out: OutputConfig) -> None:
    """Run Simulation 2 (reputation shock) and write its recovery figure."""
    _print_header("SIMULATION 2 — Reputation shock and recovery")
    scenario = ReputationShockConfig(injection_round=config.rounds // 2)
    res = run_reputation_shock(config, scenario, show_progress=True)
    print(
        f"Suppressed model  : {res.model_names[res.suppressed_index]} "
        f"(reputation {scenario.suppressed_reputation} -> {scenario.restored_reputation} "
        f"at round {res.injection_round})"
    )
    print(f"Price recovery    : {res.price_recovery_rounds} rounds after injection")
    print(f"Demand recovery   : {res.demand_recovery_rounds} rounds after injection")
    print(
        f"Final Spearman (benchmark vs price): {res.correlations_final.spearman:.3f}"
    )
    figure_recovery(res, out)

    pd.DataFrame(
        [
            {
                "suppressed_model": res.model_names[res.suppressed_index],
                "injection_round": res.injection_round,
                "price_recovery_rounds": res.price_recovery_rounds,
                "demand_recovery_rounds": res.demand_recovery_rounds,
                "final_spearman": res.correlations_final.spearman,
            }
        ]
    ).to_csv(os.path.join(out.output_dir, "sim2_recovery.csv"), index=False)


def run_sim3(config: SimulationConfig, out: OutputConfig) -> None:
    """Run Simulation 3 (reciprocity bias) and write its distortion figure."""
    _print_header("SIMULATION 3 — Behavioural (reciprocity) bias")
    scenario = ReciprocityBiasConfig()
    res = run_reciprocity_bias(config, scenario, show_progress=True)
    print(f"Gifting model     : {scenario.gifting_model}")
    print(f"Gifted agents     : {res.n_gifted} ({scenario.gift_fraction:.0%})")
    for i, name in enumerate(res.model_names):
        print(
            f"  {name:9s}  share baseline={res.baseline_shares[i]:.3f}  "
            f"gift={res.gift_shares[i]:.3f}  "
            f"price distortion={res.price_distortion[i] * 100:+.1f}%"
        )
    print(
        "Ranking distortion (Spearman): "
        f"baseline={res.ranking_distortion['baseline_spearman']:.3f}  "
        f"gift={res.ranking_distortion['scenario_spearman']:.3f}  "
        f"drop={res.ranking_distortion['spearman_drop']:.3f}"
    )
    figure_reciprocity(res, out)

    pd.DataFrame(
        {
            "model": res.model_names,
            "baseline_share": res.baseline_shares,
            "gift_share": res.gift_shares,
            "price_distortion": res.price_distortion,
        }
    ).to_csv(os.path.join(out.output_dir, "sim3_shares.csv"), index=False)


def main() -> None:
    """Parse arguments and dispatch to the requested simulation(s)."""
    parser = argparse.ArgumentParser(
        description="ComputeCoin market-evaluation simulator."
    )
    parser.add_argument(
        "--sim",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Which simulation to run (default: all).",
    )
    parser.add_argument("--rounds", type=int, default=60, help="Number of rounds T.")
    parser.add_argument("--agents", type=int, default=200, help="Number of agents M.")
    parser.add_argument("--alpha", type=float, default=0.15, help="Price responsiveness.")
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed.")
    parser.add_argument(
        "--normalization",
        choices=["minmax", "zscore"],
        default="minmax",
        help="Signal normalisation method.",
    )
    parser.add_argument("--out", type=str, default="outputs", help="Output directory.")
    parser.add_argument(
        "--no-pdf", action="store_true", help="Do not also emit vector PDF figures."
    )
    args = parser.parse_args()

    config = build_config(args)
    out = OutputConfig(output_dir=args.out, save_pdf=not args.no_pdf)
    os.makedirs(out.output_dir, exist_ok=True)

    if args.sim in ("1", "all"):
        run_sim1(config, out)
    if args.sim in ("2", "all"):
        run_sim2(config, out)
    if args.sim in ("3", "all"):
        run_sim3(config, out)

    print(f"\nFigures and CSV summaries written to: {os.path.abspath(out.output_dir)}")


if __name__ == "__main__":
    main()
