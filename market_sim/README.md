# ComputeCoin Market-Evaluation Simulator

A standalone, pure-Python simulation framework that models a **market-based AI
model evaluation** system. Instead of ranking models by benchmark scores, we let
autonomous agents *buy* compute credits in a toy market and ask a simple
question:

> **Do the equilibrium market prices recover the benchmark ranking of the
> models — and how are those prices distorted by reputation shocks and
> behavioural biases?**

There is **no blockchain, no cryptography and no external API** here. This is an
experimental economics sandbox designed to produce reproducible, publication
quality figures for a research paper.

---

## Installation

Python 3.12 is recommended.

```bash
cd market_sim
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy`, `pandas`, `matplotlib`, `tqdm`, `networkx`
(the last is optional and only listed for future graph-based extensions).

---

## Quick start

```bash
python main.py                 # run all three simulations -> outputs/
python main.py --sim 1         # only Simulation 1
python main.py --rounds 100 --agents 400 --alpha 0.2 --seed 7 --out results
python main.py --no-pdf        # PNG only (skip vector PDF copies)
```

Every run is **deterministic** given `--seed`: rerunning with the same
parameters produces byte-identical numbers.

Outputs (six figures as PNG + PDF, plus CSV summaries) are written to the
`--out` directory (`outputs/` by default).

---

## The three experiments

### Simulation 1 — Baseline market
`N` models (benchmarks 95 / 90 / 80 / 70) are sold to `M` heterogeneous agents.
Each round every agent buys one credit from the model that maximises its
utility

```
utility = beta * norm_benchmark - lambda * norm_price + gamma * norm_reputation
```

and prices then update from excess demand

```
price_new = price_old * exp(alpha * (demand - mean_demand) / mean_demand).
```

We compare the final **price ranking** to the **benchmark ranking** using
Spearman, Kendall-τ and Pearson correlations. *Result:* prices recover the
benchmark order (Spearman = 1.0); the market cleanly encodes quality **in the
price**, while per-round demand equalises across models (a property of the
excess-demand rule).

### Simulation 2 — Reputation shock
One high-benchmark model (`Model A`) starts with an artificially **low
reputation**, so agents under-buy it and its price collapses. After
`injection_round` a positive signal (independent benchmark / proof of
performance) restores its reputation. We measure the **time to recover** price
and demand back to the market leader. *Result:* the suppressed model climbs
from last place back to the top over ~11 rounds.

### Simulation 3 — Behavioural (reciprocity) bias
20 % of agents receive **free credits** from one model and, via a reciprocity
bias, assign it extra utility. We compare this "gift" scenario to a bias-free
baseline on the same population and measure market share, price distortion and
ranking distortion. *Result:* the gifted (worst) model's price jumps sharply
(+70 %), the honest top models lose price — the **quality gradient
compresses** — yet the ranking survives.

> **A clean threshold result.** Because the excess-demand rule pushes every
> model toward equal *demand share*, a biased faction smaller than `1 / N`
> (here 25 %) cannot **invert** the ranking — it only compresses the price
> gradient. A faction larger than `1 / N` can. The specified 20 % gift sits
> just below the threshold, which is why the market looks robust.

---

## Six figures

| # | File | Content |
|---|------|---------|
| 1 | `figure1_benchmark_vs_price` | Benchmark score vs final price (scatter + fit) |
| 2 | `figure2_price_evolution`    | Price of each model over the rounds |
| 3 | `figure3_demand_evolution`   | Per-round demand of each model |
| 4 | `figure4_correlation_matrix` | Correlations among benchmark / price / demand / reputation |
| 5 | `figure5_recovery`           | Price & demand recovery after the reputation shock |
| 6 | `figure6_reciprocity`        | Market share & price distortion, baseline vs gift |

---

## Code structure

```
market_sim/
├── config.py       # all tunable parameters as dataclasses (no logic)
├── model.py        # Model: benchmark, price, reputation, supply state
├── agent.py        # Agent + pluggable UtilityFunction + BehavioralBias hooks
├── pricing.py      # PriceUpdater strategies (excess-demand exponential rule)
├── market.py       # Market engine: normalisation, round loop, history
├── metrics.py      # Spearman/Kendall/Pearson + distortion & recovery metrics
├── simulation.py   # the three experiments as reproducible functions
├── plots.py        # the six publication-quality figures
├── main.py         # CLI entry point
└── requirements.txt
```

### Extending the framework

**Replace the utility function** — pass any callable
`f(agent, model, context) -> float`:

```python
from simulation import build_agents
from config import SimulationConfig

def sqrt_benchmark_utility(agent, model, context):
    import numpy as np
    return agent.beta * np.sqrt(context.norm_benchmark[model.name]) \
         - agent.lambda_ * context.norm_price[model.name]

cfg = SimulationConfig()
agents = build_agents(cfg, utility_fn=sqrt_benchmark_utility)
```

**Add a new behavioural bias** — subclass `BehavioralBias` and attach it to any
agent; biases are additive and stackable:

```python
from agent import BehavioralBias

class HerdingBias(BehavioralBias):
    """Prefer whichever model is currently most expensive (bandwagon)."""
    def adjust(self, agent, model, context):
        return 0.3 if context.norm_price[model.name] == 1.0 else 0.0

agent.add_bias(HerdingBias())
```

Nothing in `market.py` needs to change: the market only calls
`agent.utility(...)` and the pricing strategy's `update(...)`.

---

## Design notes & caveats

* **This is a toy market, not a financial model.** Budgets refresh each round;
  agents buy exactly one credit; there is no inventory, secondary trading or
  cash accounting. The point is *relative* price-vs-benchmark comparison.
* **All randomness is seeded.** Agent heterogeneity, decision noise and gift
  selection each draw from dedicated, seeded generators so experiments are
  independently reproducible.
* **Normalisation lives in one place** (`MarketContext`), so utility functions
  and biases always see consistent inputs. Choose `minmax` or `zscore` via
  `--normalization`.
