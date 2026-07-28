"""Robustness and sensitivity analyses for the market-evaluation experiments.

Addresses the statistical-power and construct-validity concerns a reviewer
would raise about single-seed, four-model runs:

* ``replication_study``  — many seeds x more models; reports the mean, standard
  deviation and 95% CI of the benchmark-price correlations, together with
  exact p-values, and compares the market ranking to a *no-market statistical
  baseline* (ranking models by their raw observed success rate).
* ``alpha_sensitivity``  — sweep of the price responsiveness ``alpha``.
* ``slope_sensitivity``  — sweep of the task-success logistic slope.
* ``shock_magnitude_sweep`` — Sim-2 recovery time as a function of the size of
  the injected reputation signal.
* ``bias_fraction_sweep``   — Sim-3 price distortion and rank transpositions as
  a function of the fraction of gifted (biased) agents.

All sweeps use the deterministic rule-based backend (same observable-signal
constraint as the LLM agents) so that hundreds of runs are tractable on CPU;
this is stated explicitly wherever the results are reported.
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from backends import DeterministicBackend
from config import (
    AssetSpec,
    BehavioralBiasConfig,
    ReputationShockConfig,
    SimulationConfig,
)
from metrics import ranking, ranking_distortion
from simulation import (
    _window_avg_prices,
    run_baseline,
    run_behavioral_bias,
    run_reputation_shock,
)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def make_assets(n_models: int, low: float = 45.0, high: float = 95.0) -> list[AssetSpec]:
    """Evenly spaced hidden benchmarks for ``n_models`` neutral assets."""
    scores = np.linspace(high, low, n_models)
    return [
        AssetSpec(name=f"model-{i:02d}", hidden_benchmark=float(s))
        for i, s in enumerate(scores)
    ]


def make_config(
    n_models: int = 8,
    n_agents: int = 16,
    rounds: int = 12,
    seed: int = 42,
    alpha: float | None = None,
    slope: float | None = None,
) -> SimulationConfig:
    """A :class:`SimulationConfig` for robustness runs (no plotting)."""
    cfg = SimulationConfig()
    cfg.assets = make_assets(n_models)
    cfg.agents = dataclasses.replace(cfg.agents, n_agents=n_agents, seed=seed + 1000)
    cfg.rounds = rounds
    cfg.seed = seed
    if alpha is not None:
        cfg.pricing = dataclasses.replace(cfg.pricing, alpha=alpha)
    if slope is not None:
        cfg.task = dataclasses.replace(cfg.task, success_slope=slope)
    return cfg


def _correlations(benchmarks: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """Spearman/Kendall/Pearson coefficients and p-values."""
    s, sp = stats.spearmanr(benchmarks, values)
    k, kp = stats.kendalltau(benchmarks, values)
    p, pp = stats.pearsonr(benchmarks, values)
    return {
        "spearman": float(s), "spearman_p": float(sp),
        "kendall": float(k), "kendall_p": float(kp),
        "pearson": float(p), "pearson_p": float(pp),
    }


def _ci95(x: np.ndarray) -> tuple[float, float]:
    """Mean and 95% normal-approximation half-width."""
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    if len(x) < 2:
        return m, 0.0
    hw = 1.96 * float(x.std(ddof=1)) / np.sqrt(len(x))
    return m, hw


# ---------------------------------------------------------------------------
# 1. Multi-seed replication with a statistical baseline
# ---------------------------------------------------------------------------
@dataclass
class ReplicationResult:
    """Per-seed correlations for the market price and the counting baseline."""

    n_models: int
    n_agents: int
    rounds: int
    seeds: list[int]
    rows: list[dict] = field(default_factory=list)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self) -> dict:
        df = self.frame()
        out: dict = {
            "n_models": self.n_models,
            "n_agents": self.n_agents,
            "rounds": self.rounds,
            "n_seeds": len(self.seeds),
        }
        for col in [
            "market_spearman", "market_kendall", "market_pearson",
            "baseline_spearman", "market_spearman_p",
        ]:
            m, hw = _ci95(df[col].to_numpy())
            out[f"{col}_mean"] = m
            out[f"{col}_ci95"] = hw
        return out


def replication_study(
    n_models: int = 8,
    n_agents: int = 16,
    rounds: int = 12,
    n_seeds: int = 20,
    seed0: int = 42,
    show_progress: bool = True,
) -> ReplicationResult:
    """Run the baseline market across many seeds and larger model rosters.

    For each seed, records (a) the correlation between hidden benchmarks and
    final (window-averaged) market prices, and (b) the correlation obtained by
    the *no-market baseline* that simply ranks models by their final observed
    success rate — the statistic agents could compute directly from the public
    history. Comparing (a) and (b) isolates what the market mechanism adds
    beyond raw success counting.
    """
    seeds = [seed0 + i for i in range(n_seeds)]
    result = ReplicationResult(n_models, n_agents, rounds, seeds)
    iterator = tqdm(seeds, desc="replication", disable=not show_progress)
    for seed in iterator:
        cfg = make_config(n_models, n_agents, rounds, seed)
        res = run_baseline(cfg, DeterministicBackend(), show_progress=False)
        bench = res.benchmarks
        prices = _window_avg_prices(res.history, max(1, rounds // 4))
        market = _correlations(bench, prices)
        # No-market statistical baseline: final cumulative observed success rate.
        obs_rate = np.asarray(res.history.cumulative_rate[-1], dtype=float)
        base = _correlations(bench, obs_rate)
        result.rows.append(
            {
                "seed": seed,
                "market_spearman": market["spearman"],
                "market_spearman_p": market["spearman_p"],
                "market_kendall": market["kendall"],
                "market_kendall_p": market["kendall_p"],
                "market_pearson": market["pearson"],
                "market_pearson_p": market["pearson_p"],
                "baseline_spearman": base["spearman"],
                "baseline_kendall": base["kendall"],
            }
        )
    return result


# ---------------------------------------------------------------------------
# 2/3. Parameter sensitivity sweeps
# ---------------------------------------------------------------------------
def alpha_sensitivity(
    alphas: list[float] | None = None,
    n_models: int = 8,
    n_agents: int = 16,
    rounds: int = 12,
    n_seeds: int = 10,
    seed0: int = 42,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Mean Spearman (with CI) as a function of price responsiveness alpha."""
    alphas = alphas or [0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2]
    rows = []
    iterator = tqdm(alphas, desc="alpha sweep", disable=not show_progress)
    for a in iterator:
        vals = []
        for i in range(n_seeds):
            cfg = make_config(n_models, n_agents, rounds, seed0 + i, alpha=a)
            res = run_baseline(cfg, DeterministicBackend(), show_progress=False)
            prices = _window_avg_prices(res.history, max(1, rounds // 4))
            vals.append(stats.spearmanr(res.benchmarks, prices)[0])
        m, hw = _ci95(np.array(vals))
        rows.append({"alpha": a, "spearman_mean": m, "spearman_ci95": hw})
    return pd.DataFrame(rows)


def slope_sensitivity(
    slopes: list[float] | None = None,
    n_models: int = 8,
    n_agents: int = 16,
    rounds: int = 12,
    n_seeds: int = 10,
    seed0: int = 42,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Mean Spearman (with CI) as a function of the success-logistic slope.

    A flatter slope makes task success less informative about the hidden
    benchmark (noisier quality channel), which should degrade the market's
    ability to recover the order.
    """
    slopes = slopes or [0.02, 0.05, 0.08, 0.12, 0.2, 0.3]
    rows = []
    iterator = tqdm(slopes, desc="slope sweep", disable=not show_progress)
    for s in iterator:
        vals = []
        for i in range(n_seeds):
            cfg = make_config(n_models, n_agents, rounds, seed0 + i, slope=s)
            res = run_baseline(cfg, DeterministicBackend(), show_progress=False)
            prices = _window_avg_prices(res.history, max(1, rounds // 4))
            vals.append(stats.spearmanr(res.benchmarks, prices)[0])
        m, hw = _ci95(np.array(vals))
        rows.append({"slope": s, "spearman_mean": m, "spearman_ci95": hw})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Reputation-shock magnitude sweep (Sim 2)
# ---------------------------------------------------------------------------
def shock_magnitude_sweep(
    injected_levels: list[float] | None = None,
    n_seeds: int = 10,
    seed0: int = 42,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Recovery time as a function of the injected reputation level.

    Uses the default 4-model roster (the shocked model is the best one, as in
    the headline experiment) and reports, per level, the mean recovery time
    over seeds and the fraction of runs that never recover within the horizon.
    """
    injected_levels = injected_levels or [0.2, 0.4, 0.6, 0.8, 1.0]
    rows = []
    iterator = tqdm(injected_levels, desc="shock sweep", disable=not show_progress)
    for level in iterator:
        recs, failures = [], 0
        for i in range(n_seeds):
            cfg = SimulationConfig()
            cfg.seed = seed0 + i
            cfg.agents = dataclasses.replace(cfg.agents, seed=seed0 + i + 1000)
            shock = ReputationShockConfig(injected_reputation=level)
            res = run_reputation_shock(cfg, shock, DeterministicBackend(), show_progress=False)
            if res.recovery_rounds is None:
                failures += 1
            else:
                recs.append(res.recovery_rounds)
        rows.append(
            {
                "injected_reputation": level,
                "recovery_mean": float(np.mean(recs)) if recs else float("nan"),
                "recovery_std": float(np.std(recs)) if recs else float("nan"),
                "never_recovered_frac": failures / n_seeds,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Gift-fraction sweep (Sim 3)
# ---------------------------------------------------------------------------
def bias_fraction_sweep(
    fractions: list[float] | None = None,
    n_seeds: int = 10,
    seed0: int = 42,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Distortion and rank transpositions vs the fraction of gifted agents."""
    fractions = fractions or [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75]
    rows = []
    iterator = tqdm(fractions, desc="fraction sweep", disable=not show_progress)
    for f in iterator:
        gift_dist, victim_dist, swaps = [], [], []
        for i in range(n_seeds):
            cfg = SimulationConfig()
            cfg.seed = seed0 + i
            cfg.agents = dataclasses.replace(cfg.agents, seed=seed0 + i + 1000)
            bias = BehavioralBiasConfig(gift_fraction=f, gift_seed=7 + i)
            res = run_behavioral_bias(cfg, bias, DeterministicBackend(), show_progress=False)
            names = res.names
            gi = names.index(bias.gifting_model)
            gift_dist.append(float(res.price_distortion[gi]))
            # "Victim": the model directly above the gifted one in benchmark order.
            bench_rank = ranking(names, res.benchmarks)
            vi = names.index(bench_rank[max(0, bench_rank.index(bias.gifting_model) - 1)])
            victim_dist.append(float(res.price_distortion[vi]))
            swaps.append(ranking_distortion(res.baseline_ranking, res.gift_ranking))
        rows.append(
            {
                "gift_fraction": f,
                "gift_distortion_mean": float(np.mean(gift_dist)),
                "gift_distortion_std": float(np.std(gift_dist)),
                "victim_distortion_mean": float(np.mean(victim_dist)),
                "victim_distortion_std": float(np.std(victim_dist)),
                "swaps_mean": float(np.mean(swaps)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_all(output_dir: str = "outputs/robustness", show_progress: bool = True) -> None:
    """Run every analysis and write CSV summaries + JSON headline numbers."""
    os.makedirs(output_dir, exist_ok=True)

    rep = replication_study(show_progress=show_progress)
    rep.frame().to_csv(os.path.join(output_dir, "replication_runs.csv"), index=False)
    with open(os.path.join(output_dir, "replication_summary.json"), "w") as fh:
        json.dump(rep.summary(), fh, indent=2)

    alpha_df = alpha_sensitivity(show_progress=show_progress)
    alpha_df.to_csv(os.path.join(output_dir, "alpha_sensitivity.csv"), index=False)

    slope_df = slope_sensitivity(show_progress=show_progress)
    slope_df.to_csv(os.path.join(output_dir, "slope_sensitivity.csv"), index=False)

    shock_df = shock_magnitude_sweep(show_progress=show_progress)
    shock_df.to_csv(os.path.join(output_dir, "shock_magnitude.csv"), index=False)

    frac_df = bias_fraction_sweep(show_progress=show_progress)
    frac_df.to_csv(os.path.join(output_dir, "bias_fraction.csv"), index=False)

    import plots_robustness

    plots_robustness.all_figures(
        rep.frame(), alpha_df, slope_df, shock_df, frac_df, output_dir
    )
    print(json.dumps(rep.summary(), indent=2))


if __name__ == "__main__":
    run_all()
