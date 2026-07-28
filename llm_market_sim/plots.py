"""Publication-quality figures for the LLM-agent market experiments.

Uses a headless Agg backend, a colourblind-safe palette (Wong 2011) and serif
fonts. Each function saves a PNG (and optional PDF) and returns the output path.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from metrics import CorrelationResult  # noqa: E402
from simulation import (  # noqa: E402
    BaselineResult,
    BehavioralBiasResult,
    ReputationShockResult,
)

# Colourblind-safe qualitative palette (Wong, Nature Methods 2011).
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "font.family": "serif",
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig, output_dir: str, name: str, dpi: int, save_pdf: bool) -> str:
    """Save a figure as PNG (+ optional PDF); return the PNG path."""
    os.makedirs(output_dir, exist_ok=True)
    png = os.path.join(output_dir, f"{name}.png")
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    if save_pdf:
        fig.savefig(os.path.join(output_dir, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    return png


def figure_benchmark_vs_price(
    result: BaselineResult, output_dir: str, dpi: int = 300, save_pdf: bool = True
) -> str:
    """Figure 1: hidden benchmark vs emergent final price (scatter + fit)."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = result.benchmarks
    y = result.final_prices
    ax.scatter(x, y, s=80, color=PALETTE[0], zorder=3)
    for i, name in enumerate(result.names):
        ax.annotate(
            name, (x[i], y[i]), textcoords="offset points", xytext=(6, 6), fontsize=9
        )
    if np.ptp(x) > 0 and np.all(y > 0):
        coef = np.polyfit(x, np.log(y), 1)
        pred = np.polyval(coef, x)
        logy = np.log(y)
        ss_res = float(np.sum((logy - pred) ** 2))
        ss_tot = float(np.sum((logy - logy.mean()) ** 2))
        r2_log = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(
            xs,
            np.exp(np.polyval(coef, xs)),
            "--",
            color=PALETTE[1],
            alpha=0.8,
            label=rf"fit exp: $p \propto e^{{{coef[0]:.3f}\,b}}$ ($R^2_{{\log}}={r2_log:.2f}$)",
        )
        ax.legend(fontsize=9, loc="upper left")
    c = result.correlations
    ax.set_title(
        "Hidden benchmark vs emergent market price\n"
        f"Spearman={c.spearman:.2f}  Kendall={c.kendall:.2f}  Pearson={c.pearson:.2f}"
    )
    ax.set_xlabel("Hidden benchmark score (never shown to agents)")
    ax.set_ylabel("Emergent market price (CC)")
    return _save(fig, output_dir, "figure1_benchmark_vs_price", dpi, save_pdf)


def figure_price_evolution(
    result: BaselineResult, output_dir: str, dpi: int = 300, save_pdf: bool = True
) -> str:
    """Figure 2: price trajectory per model over rounds."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    prices = result.history.price_array()
    for i, name in enumerate(result.names):
        ax.plot(prices[:, i], marker="o", ms=3, color=PALETTE[i % len(PALETTE)], label=name)
    ax.set_title("Price evolution (baseline market)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Price (CC)")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, output_dir, "figure2_price_evolution", dpi, save_pdf)


def figure_demand_evolution(
    result: BaselineResult, output_dir: str, dpi: int = 300, save_pdf: bool = True
) -> str:
    """Figure 3: demand trajectory per model over rounds."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    demand = result.history.demand_array()
    for i, name in enumerate(result.names):
        ax.plot(demand[:, i], marker="s", ms=3, color=PALETTE[i % len(PALETTE)], label=name)
    ax.set_title("Demand evolution (baseline market)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Agents renting the model")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, output_dir, "figure3_demand_evolution", dpi, save_pdf)


def figure_correlation_matrix(
    correlations: CorrelationResult,
    output_dir: str,
    dpi: int = 300,
    save_pdf: bool = True,
) -> str:
    """Figure 4: the three benchmark-vs-price correlation coefficients."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    labels = ["Spearman", "Kendall", "Pearson"]
    values = [correlations.spearman, correlations.kendall, correlations.pearson]
    colors = [PALETTE[0], PALETTE[2], PALETTE[3]]
    bars = ax.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.06),
            f"{v:.2f}", ha="center", fontsize=10,
        )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(min(-1.05, min(values) - 0.1), 1.1)
    ax.set_ylabel("Correlation with hidden benchmark")
    ax.set_title("Benchmark vs price-ranking agreement")
    return _save(fig, output_dir, "figure4_correlation_matrix", dpi, save_pdf)


def figure_recovery(
    result: ReputationShockResult,
    output_dir: str,
    dpi: int = 300,
    save_pdf: bool = True,
) -> str:
    """Figure 5: price recovery of the suppressed model after the shock."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    prices = result.history.price_array()
    for i, name in enumerate(result.names):
        is_target = i == result.target_index
        ax.plot(
            prices[:, i],
            marker="o" if is_target else None,
            ms=4,
            lw=2.4 if is_target else 1.2,
            color=PALETTE[i % len(PALETTE)],
            alpha=1.0 if is_target else 0.55,
            label=(f"{name} (suppressed, high quality)" if is_target else name),
        )
    ax.axvline(
        result.injection_round, color="k", ls="--", alpha=0.7,
        label="positive signal injected",
    )
    if result.recovery_rounds is not None:
        rec_round = result.injection_round + result.recovery_rounds
        ax.axvline(rec_round, color=PALETTE[2], ls=":", alpha=0.9, label="recovered")
    ax.set_title(
        "Reputation shock and recovery\n"
        + (
            f"recovered {result.recovery_rounds} rounds after signal"
            if result.recovery_rounds is not None
            else "no full recovery within horizon"
        )
    )
    ax.set_xlabel("Round")
    ax.set_ylabel("Price (CC)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, output_dir, "figure5_recovery", dpi, save_pdf)


def figure_reciprocity(
    result: BehavioralBiasResult,
    output_dir: str,
    dpi: int = 300,
    save_pdf: bool = True,
) -> str:
    """Figure 6: baseline vs gift-scenario prices (distortion from a bias)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    n = len(result.names)
    x = np.arange(n)
    w = 0.38
    ax.bar(x - w / 2, result.baseline_prices, w, color=PALETTE[0], label="baseline")
    ax.bar(x + w / 2, result.gift_prices, w, color=PALETTE[1], label="reciprocity gift")
    for i, name in enumerate(result.names):
        if name == result.gifting_model:
            ax.annotate(
                "gifting model",
                (i + w / 2, result.gift_prices[i]),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=8,
                color=PALETTE[1],
            )
    ax.set_xticks(x)
    ax.set_xticklabels(result.names, rotation=15, ha="right")
    ax.set_ylabel("Window-averaged price (CC)")
    ax.set_title(
        "Effect of a reciprocity gift on prices\n"
        f"ranking transpositions vs baseline: {result.ranking_swaps}"
    )
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, output_dir, "figure6_reciprocity_bias", dpi, save_pdf)
