"""Publication figures for the robustness/sensitivity analyses."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLE = {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}


def _save(fig, output_dir: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(output_dir, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def figure_replication(rep: pd.DataFrame, output_dir: str) -> None:
    """Distribution of per-seed correlations: market vs counting baseline."""
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    data = [
        rep["market_spearman"], rep["market_kendall"], rep["market_pearson"],
        rep["baseline_spearman"],
    ]
    labels = [
        "Spearman\n(marché)", "Kendall\n(marché)", "Pearson\n(marché)",
        "Spearman\n(baseline comptage)",
    ]
    ax.boxplot(
        data,
        tick_labels=labels,
        showmeans=True,
        meanprops={"marker": "^", "markerfacecolor": "#2ca02c", "markeredgecolor": "#2ca02c"},
        medianprops={"color": "#ff7f0e"},
    )
    for i, series in enumerate(data, start=1):
        x = np.random.default_rng(0).normal(i, 0.045, len(series))
        ax.scatter(x, series, s=18, alpha=0.5, color="#1f77b4", zorder=3)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color="#1f77b4", alpha=0.6,
                   label="une graine (corrélation d'un run)"),
        plt.Line2D([], [], marker="^", ls="", color="#2ca02c",
                   label="moyenne des 20 graines"),
        plt.Line2D([], [], color="#ff7f0e", label="médiane"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="lower left")
    ax.set_ylabel("Corrélation benchmark–mesure")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title(
        f"Réplication multi-graines (n = {len(rep)} graines, 8 modèles, 16 agents)",
        fontsize=10,
    )
    _save(fig, output_dir, "robust_replication")


def _errorbar(ax, x, m, hw, xlabel):
    ax.errorbar(x, m, yerr=hw, fmt="o-", color="#1f77b4", capsize=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Spearman moyen (± IC 95 %)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.25)


def figure_sensitivity(alpha_df: pd.DataFrame, slope_df: pd.DataFrame, output_dir: str) -> None:
    """Spearman vs alpha (price responsiveness) and vs success-logistic slope."""
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    _errorbar(
        axes[0], alpha_df["alpha"], alpha_df["spearman_mean"],
        alpha_df["spearman_ci95"], r"Réactivité des prix $\alpha$",
    )
    _errorbar(
        axes[1], slope_df["slope"], slope_df["spearman_mean"],
        slope_df["spearman_ci95"], "Pente de la logistique de succès",
    )
    axes[1].set_ylabel("")
    _save(fig, output_dir, "robust_sensitivity")


def figure_shock(shock_df: pd.DataFrame, output_dir: str) -> None:
    """Recovery time vs injected signal magnitude."""
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.errorbar(
        shock_df["injected_reputation"], shock_df["recovery_mean"],
        yerr=shock_df["recovery_std"], fmt="o-", color="#1f77b4", capsize=3,
        label="temps de récupération moyen",
    )
    ax2 = ax.twinx()
    ax2.plot(
        shock_df["injected_reputation"], shock_df["never_recovered_frac"],
        "s--", color="#d62728", label="fraction jamais récupérée",
    )
    ax2.set_ylabel("Fraction de runs jamais récupérés", color="#d62728")
    ax2.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Réputation injectée (ampleur du signal)")
    ax.set_ylabel("Tours pour récupérer (moyenne ± é.-t.)")
    ax.grid(True, alpha=0.25)
    _save(fig, output_dir, "robust_shock")


def figure_fraction(frac_df: pd.DataFrame, output_dir: str) -> None:
    """Distortion and rank swaps vs the fraction of biased agents."""
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(
        frac_df["gift_fraction"], 100 * frac_df["gift_distortion_mean"],
        yerr=100 * frac_df["gift_distortion_std"], fmt="o-", color="#2ca02c",
        capsize=3, label="modèle gratifié (model-lyra)",
    )
    ax.errorbar(
        frac_df["gift_fraction"], 100 * frac_df["victim_distortion_mean"],
        yerr=100 * frac_df["victim_distortion_std"], fmt="o-", color="#d62728",
        capsize=3, label="concurrent de rang juste supérieur (model-vega)",
    )
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Fraction d'agents gratifiés")
    ax.set_ylabel("Distorsion de prix vs run sans cadeau (%)")
    ax2 = ax.twinx()
    line_swaps, = ax2.plot(
        frac_df["gift_fraction"], frac_df["swaps_mean"], "s--",
        color="#7f7f7f", alpha=0.8,
        label="inversions de rang (moyenne, axe droit)",
    )
    ax2.set_ylabel("Inversions de rang vs run sans cadeau (moyenne)", color="#7f7f7f")
    handles, labels_ = ax.get_legend_handles_labels()
    ax.legend(handles + [line_swaps], labels_ + [line_swaps.get_label()],
              fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.25)
    _save(fig, output_dir, "robust_fraction")


def all_figures(rep, alpha_df, slope_df, shock_df, frac_df, output_dir: str) -> None:
    figure_replication(rep, output_dir)
    figure_sensitivity(alpha_df, slope_df, output_dir)
    figure_shock(shock_df, output_dir)
    figure_fraction(frac_df, output_dir)
