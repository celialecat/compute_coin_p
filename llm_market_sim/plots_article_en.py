"""English-labelled figures for the English article (docs/figures_en/).

Regenerates, in English, the three figures whose axis labels / legends contain
text: the Sim-1 benchmark-vs-price scatter (from ``outputs/sim1_prices.csv``)
and the two robustness figures (from ``outputs/robustness/*.csv``). The other
article figures (``sim2_recovery.png``, ``sim3_reciprocity.png``) are already
in English and are copied over unchanged by the caller.

Usage: ``python plots_article_en.py [--out ../docs/figures_en]``
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BENCHMARKS = {"model-orion": 92, "model-vega": 81, "model-lyra": 68, "model-draco": 55}
WINDOW = 3  # final prices = mean of the last WINDOW rounds (see paper, appendix)
STYLE = {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}


def _save(fig, out_dir: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def figure_sim1(prices_csv: str, out_dir: str) -> None:
    df = pd.read_csv(prices_csv)
    names = [c for c in df.columns if c != "round"]
    x = np.array([BENCHMARKS[n] for n in names], dtype=float)
    y = df[names].tail(WINDOW).mean().to_numpy(dtype=float)

    spear, _ = stats.spearmanr(x, y)
    kend, _ = stats.kendalltau(x, y)
    pear, _ = stats.pearsonr(x, y)

    coef = np.polyfit(x, np.log(y), 1)
    logy = np.log(y)
    pred = np.polyval(coef, x)
    r2_log = 1.0 - float(np.sum((logy - pred) ** 2)) / float(
        np.sum((logy - logy.mean()) ** 2)
    )

    plt.rcParams.update({"font.size": 12, **STYLE})
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(x, y, s=90, color="#1f77b4", zorder=3, label="models (final price)")
    for n, xi, yi in zip(names, x, y):
        ax.annotate(
            n.replace("model-", ""),
            (xi, yi),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=10,
            style="italic",
        )
    xs = np.linspace(x.min() - 2, x.max() + 4, 200)
    ax.plot(
        xs,
        np.exp(np.polyval(coef, xs)),
        "--",
        color="#d62728",
        lw=2,
        label=rf"Exponential fit  $p \propto e^{{{coef[0]:.3f}\,b}}$"
        rf"  ($R^2_{{\log}} = {r2_log:.2f}$)",
    )
    ax.set_xlabel("Hidden benchmark score $b$")
    ax.set_ylabel("Final market price (CC)")
    ax.set_title(
        f"Rank correlation: Spearman $= {spear:.2f}$, "
        f"Kendall $= {kend:.2f}$, Pearson $= {pear:.2f}$",
        fontsize=11,
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    _save(fig, out_dir, "sim1_benchmark_vs_price")


def figure_replication(rep: pd.DataFrame, out_dir: str) -> None:
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    data = [
        rep["market_spearman"], rep["market_kendall"], rep["market_pearson"],
        rep["baseline_spearman"],
    ]
    labels = [
        "Spearman\n(market)", "Kendall\n(market)", "Pearson\n(market)",
        "Spearman\n(counting baseline)",
    ]
    ax.boxplot(
        data,
        tick_labels=labels,
        showmeans=True,
        meanprops={"marker": "^", "markerfacecolor": "#2ca02c", "markeredgecolor": "#2ca02c"},
        medianprops={"color": "#ff7f0e"},
    )
    for i, series in enumerate(data, start=1):
        xj = np.random.default_rng(0).normal(i, 0.045, len(series))
        ax.scatter(xj, series, s=18, alpha=0.5, color="#1f77b4", zorder=3)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color="#1f77b4", alpha=0.6,
                   label="one seed (correlation from one run)"),
        plt.Line2D([], [], marker="^", ls="", color="#2ca02c",
                   label="mean across 20 seeds"),
        plt.Line2D([], [], color="#ff7f0e", label="median"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="lower left")
    ax.set_ylabel("Benchmark–measure correlation")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title(
        f"Multi-seed replication (n = {len(rep)} seeds, 8 models, 16 agents)",
        fontsize=10,
    )
    _save(fig, out_dir, "robust_replication")


def figure_fraction(frac_df: pd.DataFrame, out_dir: str) -> None:
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(
        frac_df["gift_fraction"], 100 * frac_df["gift_distortion_mean"],
        yerr=100 * frac_df["gift_distortion_std"], fmt="o-", color="#2ca02c",
        capsize=3, label="gifted model (model-lyra)",
    )
    ax.errorbar(
        frac_df["gift_fraction"], 100 * frac_df["victim_distortion_mean"],
        yerr=100 * frac_df["victim_distortion_std"], fmt="o-", color="#d62728",
        capsize=3, label="immediately higher-ranked competitor (model-vega)",
    )
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Fraction of gifted agents")
    ax.set_ylabel("Price distortion vs run without gift (%)")
    ax2 = ax.twinx()
    line_swaps, = ax2.plot(
        frac_df["gift_fraction"], frac_df["swaps_mean"], "s--",
        color="#7f7f7f", alpha=0.8,
        label="rank inversions (mean, right axis)",
    )
    ax2.set_ylabel("Rank inversions vs run without gift (mean)", color="#7f7f7f")
    handles, labels_ = ax.get_legend_handles_labels()
    ax.legend(handles + [line_swaps], labels_ + [line_swaps.get_label()],
              fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.25)
    _save(fig, out_dir, "robust_fraction")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prices", default="outputs/sim1_prices.csv")
    parser.add_argument("--robust", default="outputs/robustness")
    parser.add_argument("--out", default="../docs/figures_en")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    figure_sim1(args.prices, args.out)
    figure_replication(pd.read_csv(os.path.join(args.robust, "replication_runs.csv")), args.out)
    figure_fraction(pd.read_csv(os.path.join(args.robust, "bias_fraction.csv")), args.out)


if __name__ == "__main__":
    main()
