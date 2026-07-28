"""Publication-quality figures for the three experiments.

Every function takes a result object (from :mod:`simulation`) plus an
:class:`~config.OutputConfig` and writes a figure to disk (PNG at 300 dpi and,
optionally, a vector PDF). Styling is deliberately restrained -- serif-friendly,
high-contrast, colour-blind-safe palette -- so figures drop cleanly into a LaTeX
paper.

Figures:
    1. Benchmark vs final prices (scatter + fitted line).
    2. Price evolution (line per model).
    3. Demand evolution (line per model).
    4. Correlation matrix (heatmap over benchmark/price/demand/reputation).
    5. Recovery after reputation shock (suppressed model vs leader + marker).
    6. Effect of reciprocity bias (market share baseline vs gift + distortion).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless / reproducible rendering
import matplotlib.pyplot as plt
import numpy as np

from config import OutputConfig
from simulation import (
    BaselineResult,
    ReciprocityBiasResult,
    ReputationShockResult,
)

# Colour-blind-safe qualitative palette (Wong 2011).
_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def _style() -> None:
    """Apply a consistent, paper-ready matplotlib style."""
    plt.rcParams.update(
        {
            "figure.figsize": (7.0, 4.5),
            "figure.dpi": 110,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
        }
    )


def _save(fig: plt.Figure, name: str, out: OutputConfig) -> str:
    """Save ``fig`` under ``out.output_dir`` as PNG (+ optional PDF).

    Returns the PNG path. Creates the output directory if needed.
    """
    os.makedirs(out.output_dir, exist_ok=True)
    png_path = os.path.join(out.output_dir, f"{name}.{out.fig_format}")
    fig.tight_layout()
    fig.savefig(png_path, dpi=out.dpi, bbox_inches="tight")
    if out.save_pdf:
        fig.savefig(
            os.path.join(out.output_dir, f"{name}.pdf"), bbox_inches="tight"
        )
    plt.close(fig)
    return png_path


def _color(i: int) -> str:
    return _PALETTE[i % len(_PALETTE)]


# ---------------------------------------------------------------------------
# Figure 1 -- benchmark vs final price
# ---------------------------------------------------------------------------
def figure_benchmark_vs_price(result: BaselineResult, out: OutputConfig) -> str:
    """Scatter of benchmark score vs final market price, with a least-squares line."""
    _style()
    fig, ax = plt.subplots()
    b = result.benchmark
    p = result.final_prices

    for i, name in enumerate(result.model_names):
        ax.scatter(b[i], p[i], s=90, color=_color(i), zorder=3, label=name)
        ax.annotate(
            name,
            (b[i], p[i]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )

    if np.ptp(b) > 0:
        coeffs = np.polyfit(b, p, 1)
        xs = np.linspace(b.min(), b.max(), 50)
        ax.plot(xs, np.polyval(coeffs, xs), "--", color="gray", zorder=2)

    c = result.correlations
    ax.set_title(
        f"Figure 1 — Benchmark vs final price\n"
        f"Spearman={c.spearman:.2f}, Kendall={c.kendall:.2f}, Pearson={c.pearson:.2f}"
    )
    ax.set_xlabel("Benchmark score (ground-truth quality)")
    ax.set_ylabel("Final market price (CC)")
    ax.legend(title="Model", loc="best")
    return _save(fig, "figure1_benchmark_vs_price", out)


# ---------------------------------------------------------------------------
# Figure 2 -- price evolution
# ---------------------------------------------------------------------------
def figure_price_evolution(result: BaselineResult, out: OutputConfig) -> str:
    """Line plot of each model's price over the rounds."""
    _style()
    fig, ax = plt.subplots()
    prices = result.history.prices
    rounds = np.arange(prices.shape[0])
    for i, name in enumerate(result.model_names):
        ax.plot(rounds, prices[:, i], color=_color(i), label=name)
    ax.set_title("Figure 2 — Price evolution")
    ax.set_xlabel("Round")
    ax.set_ylabel("Price (CC)")
    ax.legend(title="Model", loc="best")
    return _save(fig, "figure2_price_evolution", out)


# ---------------------------------------------------------------------------
# Figure 3 -- demand evolution
# ---------------------------------------------------------------------------
def figure_demand_evolution(result: BaselineResult, out: OutputConfig) -> str:
    """Line plot of each model's per-round demand."""
    _style()
    fig, ax = plt.subplots()
    demand = result.history.demand
    rounds = np.arange(demand.shape[0])
    for i, name in enumerate(result.model_names):
        ax.plot(rounds, demand[:, i], color=_color(i), label=name)
    ax.set_title("Figure 3 — Demand evolution")
    ax.set_xlabel("Round")
    ax.set_ylabel("Credits demanded per round")
    ax.legend(title="Model", loc="best")
    return _save(fig, "figure3_demand_evolution", out)


# ---------------------------------------------------------------------------
# Figure 4 -- correlation matrix
# ---------------------------------------------------------------------------
def figure_correlation_matrix(result: BaselineResult, out: OutputConfig) -> str:
    """Heatmap of the Pearson correlation matrix among key model-level variables.

    Variables: benchmark score, final price, final-round demand and reputation.
    This visualises *why* the market ranks as it does (e.g. price strongly
    correlated with benchmark and demand).
    """
    _style()
    hist = result.history
    variables = {
        "benchmark": result.benchmark,
        "final price": result.final_prices,
        "final demand": hist.demand[-1],
        "reputation": hist.reputation[-1],
    }
    labels = list(variables.keys())
    data = np.vstack([variables[k] for k in labels]).astype(float)

    # Guard against constant rows (reputation is constant in Simulation 1):
    # corrcoef divides by a zero std, so silence the expected warning and map
    # the resulting NaNs to 0 (no linear relationship detectable).
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(data)
    corr = np.nan_to_num(corr, nan=0.0)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                color="black", fontsize=9,
            )
    ax.set_title("Figure 4 — Correlation matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.grid(False)
    return _save(fig, "figure4_correlation_matrix", out)


# ---------------------------------------------------------------------------
# Figure 5 -- recovery after reputation shock
# ---------------------------------------------------------------------------
def figure_recovery(result: ReputationShockResult, out: OutputConfig) -> str:
    """Price and demand recovery of the suppressed model after signal injection."""
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    hist = result.history
    sup = result.suppressed_index
    rounds = np.arange(hist.prices.shape[0])
    sup_name = result.model_names[sup]
    others = [i for i in range(len(result.model_names)) if i != sup]

    # Prices
    ax1.plot(rounds, hist.prices[:, sup], color=_PALETTE[1], label=f"{sup_name} (suppressed)")
    ax1.plot(
        rounds, hist.prices[:, others].max(axis=1), color=_PALETTE[0],
        linestyle="--", label="Market leader (others' max)",
    )
    ax1.axvline(result.injection_round, color="gray", linestyle=":", label="Signal injected")
    ax1.set_title("Price recovery")
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Price (CC)")
    ax1.legend(loc="best", fontsize=9)

    # Demand
    ax2.plot(rounds, hist.demand[:, sup], color=_PALETTE[1], label=f"{sup_name} (suppressed)")
    ax2.plot(
        rounds, hist.demand[:, others].max(axis=1), color=_PALETTE[0],
        linestyle="--", label="Market leader (others' max)",
    )
    ax2.axvline(result.injection_round, color="gray", linestyle=":", label="Signal injected")
    ax2.set_title("Demand recovery")
    ax2.set_xlabel("Round")
    ax2.set_ylabel("Credits demanded per round")
    ax2.legend(loc="best", fontsize=9)

    pr = result.price_recovery_rounds
    dr = result.demand_recovery_rounds
    fig.suptitle(
        "Figure 5 — Recovery after reputation shock  "
        f"(price: {pr if pr is not None else 'n/a'} rounds, "
        f"demand: {dr if dr is not None else 'n/a'} rounds)",
        fontsize=13,
    )
    return _save(fig, "figure5_recovery", out)


# ---------------------------------------------------------------------------
# Figure 6 -- reciprocity bias effect
# ---------------------------------------------------------------------------
def figure_reciprocity(result: ReciprocityBiasResult, out: OutputConfig) -> str:
    """Grouped bars: market share (baseline vs gift) and price distortion per model."""
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    names = result.model_names
    x = np.arange(len(names))
    width = 0.38

    ax1.bar(x - width / 2, result.baseline_shares, width, label="Baseline", color=_PALETTE[0])
    ax1.bar(x + width / 2, result.gift_shares, width, label="Gift scenario", color=_PALETTE[1])
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_title("Market share (equilibrium window)")
    ax1.set_ylabel("Share of purchases")
    ax1.legend(loc="best")
    # Highlight the gifting model.
    ax1.get_xticklabels()[result.gifting_index].set_fontweight("bold")

    pdist = np.nan_to_num(result.price_distortion, nan=0.0) * 100.0
    colors = [_PALETTE[2] if v >= 0 else _PALETTE[3] for v in pdist]
    ax2.bar(x, pdist, color=colors)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.set_title("Price distortion vs baseline")
    ax2.set_ylabel("Relative price change (%)")
    ax2.get_xticklabels()[result.gifting_index].set_fontweight("bold")

    drop = result.ranking_distortion["spearman_drop"]
    fig.suptitle(
        f"Figure 6 — Reciprocity bias effect  "
        f"({result.n_gifted} gifted agents; Spearman drop = {drop:.2f})",
        fontsize=13,
    )
    return _save(fig, "figure6_reciprocity", out)
