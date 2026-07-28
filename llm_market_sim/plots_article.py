"""French-labelled figures for the research article (docs/figures/).

Regenerates the article version of the Sim-1 benchmark-vs-price figure from
the recorded price trajectories (``outputs/sim1_prices.csv``), in linear
scale, with the exponential fit overlaid.

Usage: ``python plots_article.py [--out ../docs/figures]``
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
WINDOW = 3  # final prices = mean of the last WINDOW rounds (see paper, annex)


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

    plt.rcParams.update(
        {"font.size": 12, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(x, y, s=90, color="#1f77b4", zorder=3, label="modèles (prix final)")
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
        label=rf"Ajustement exponentiel  $p \propto e^{{{coef[0]:.3f}\,b}}$"
        rf"  ($R^2_{{\log}} = {r2_log:.2f}$)",
    )
    ax.set_xlabel("Score de benchmark caché $b$")
    ax.set_ylabel("Prix final de marché (CC)")
    ax.set_title(
        f"Corrélation de rang : Spearman $= {spear:.2f}$, "
        f"Kendall $= {kend:.2f}$, Pearson $= {pear:.2f}$".replace(".", "{,}"),
        fontsize=11,
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, "sim1_benchmark_vs_price.png"),
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(out_dir, "sim1_benchmark_vs_price.pdf"), bbox_inches="tight"
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prices", default="outputs/sim1_prices.csv")
    parser.add_argument("--out", default="../docs/figures")
    args = parser.parse_args()
    figure_sim1(args.prices, args.out)


if __name__ == "__main__":
    main()
