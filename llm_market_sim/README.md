# `llm_market_sim` — Market-based evaluation of AI models with **LLM agents**

A research-grade, fully-local simulation framework in which **real (small,
open-weight) LLM agents** buy compute in a market, and the **emergent
equilibrium prices** are compared, *ex post*, against a hidden benchmark
ranking. It is the scientifically-hardened successor to the heuristic
`market_sim/` framework.

> **Central scientific constraint.** Model quality (the benchmark score) is
> **never** injected into an agent's decision. It is used only to (1) generate a
> hidden ground-truth task-success process and (2) evaluate correlations after
> the fact. Agents observe *only* market-visible signals — price, reputation,
> and an observed success/failure track record — and must **infer** quality. The
> market price is therefore an *emergent* outcome of autonomous LLM behaviour,
> not a re-encoding of the benchmark.

---

## Why this design is valid

The earlier `market_sim/` injected `benchmark_score` directly into a utility
function, so "prices recover benchmarks" was almost tautological. Here the only
channel from quality to the market is a **noisy, earned signal**:

```
hidden_benchmark  --logistic-->  success_probability  --Bernoulli-->  observed successes/attempts
        (secret)                       (secret)                      (OBSERVABLE, noisy)
```

Each round every model attempts a batch of tasks and succeeds stochastically.
Agents see only the accumulated success counts (plus price and reputation), so
recovering the benchmark order is a genuine inference/aggregation problem. The
mapping lives in `tasks.py` and is referenced nowhere in the agent/prompt code —
grep for `hidden_benchmark` or `success_probability` and you will find them only
in the driver, the task process, and the metrics.

The agents face a real economic decision: renting a model costs its price and
pays a fixed **task reward** only on success, so each agent tries to maximise
expected profit under a budget. As good models get crowded and their prices
rise, price-sensitive agents substitute down the quality ladder — which is what
prices the *entire* ranking rather than only the top model.

---

## The experiments

| Sim | Question | Mechanism |
|-----|----------|-----------|
| **1 — Baseline** | Do emergent prices recover the hidden benchmark order without ever revealing it? | Agents observe price + reputation + track record, choose a model; prices move by excess demand. |
| **2 — Reputation shock** | Can the market correct an initially *wrong* public perception? | A genuinely good model starts with a poor reputation; an external positive signal is injected mid-run; we measure price recovery time. |
| **3 — Behavioural bias** | How much does a *non-quality* factor distort the signal? | A subset of agents receive a reciprocity "gift" from one model; we measure market-share, price and ranking distortion vs a baseline run. |

### Robustness & sensitivity (`robustness.py`)

`python robustness.py` runs the statistical-power and sensitivity analyses
(deterministic backend, so hundreds of runs are tractable on CPU) and writes
CSVs + figures under `outputs/robustness/`:

- **Multi-seed replication** — 20 seeds, 8 models, 16 agents; mean ± 95% CI of
  the benchmark–price correlations and their p-values, plus a *no-market
  counting baseline* (rank models by observed success rate) for comparison.
- **`alpha` sensitivity** — Spearman vs the price-responsiveness parameter.
- **Slope sensitivity** — Spearman vs the task-success logistic slope
  (informativeness of the quality channel).
- **Shock-magnitude sweep** (Sim 2) — recovery time vs injected reputation level.
- **Gift-fraction sweep** (Sim 3) — price distortion and rank transpositions vs
  the fraction of biased agents (0 → 0.75).

---

## Install

Python **3.12**. Everything runs locally; no paid APIs.

```bash
cd llm_market_sim
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`torch` is a large dependency. CPU-only is sufficient for the small default
model; if the default wheel fails, install the build for your platform from
<https://pytorch.org/get-started/locally/>.

---

## Run

```bash
# Fast, no-LLM ablation (rule-based agents over the SAME observable signals).
# Great for a smoke test / CI and as a "competent agent" reference.
python main.py --backend deterministic --sim all

# Real local LLM agents (Hugging Face; downloads the model on first run).
python main.py --backend hf --model-id Qwen/Qwen2.5-3B-Instruct --sim all

# Smaller/faster local model (weaker reasoning — see "capability" below).
python main.py --backend hf --model-id Qwen/Qwen2.5-1.5B-Instruct --sim 1

# Local Ollama server instead of transformers.
python main.py --backend ollama --model-id qwen2.5:3b --sim all
```

Useful flags: `--rounds`, `--agents`, `--alpha` (price responsiveness),
`--temperature`, `--seed`, `--out`, `--no-reputation`, `--no-success-history`,
`--no-cache`, `--no-pdf`.

### Fully-local inference

* **Hugging Face (`--backend hf`)** downloads weights to `~/.cache/huggingface`
  on first use and then runs offline. The default `Qwen/Qwen2.5-3B-Instruct`
  (Apache-2.0) runs on CPU at a few seconds per decision. Any local causal-LM
  works via `--model-id` (e.g. `meta-llama/Llama-3.2-3B-Instruct`,
  `mistralai/Mistral-7B-Instruct-v0.3`).
* **Ollama (`--backend ollama`)** talks to a local daemon; `ollama pull qwen2.5:3b`
  first. No Python package required.
* **Deterministic (`--backend deterministic`)** needs none of the LLM
  dependencies at all.

### Reproducibility

* A single master `--seed` drives (a) the task-outcome RNG, (b) agent budgets and
  persona assignment, and (c) a distinct per-`(agent, round)` decode seed passed
  to the model via `transformers.set_seed` / Ollama `options.seed`.
* Greedy decoding (`--temperature 0`) is bit-for-bit deterministic; sampling is
  reproducible given the fixed per-call seeds.
* A JSON **prompt cache** (`outputs/llm_cache.json`) memoises identical prompts
  so reruns are fast and identical; disable with `--no-cache`.
* Every prompt, raw response, decision, price, demand and reputation value is
  written to CSV/JSON (below).

---

## Outputs (under `--out`, default `outputs/`)

Figures (PNG + PDF, 300 dpi):

1. `figure1_benchmark_vs_price` — hidden benchmark vs emergent price (scatter).
2. `figure2_price_evolution` — price trajectory per model.
3. `figure3_demand_evolution` — demand trajectory per model.
4. `figure4_correlation_matrix` — Spearman / Kendall / Pearson.
5. `figure5_recovery` — reputation-shock recovery curve (Sim 2).
6. `figure6_reciprocity_bias` — baseline vs gift prices (Sim 3).

Data: `sim{1,2,3}_prices.csv`, `_demand.csv`, `_reputation.csv`,
`_decisions.csv` (per-round, per-agent choice/confidence/reason/persona), and
`summary_sim{1,2,3}.json` (rankings, correlations, recovery time, distortions).

---

## Code structure

```
config.py       Immutable dataclass configuration (models, tasks, LLM, agents, pricing, ...)
assets.py       MarketAsset: hidden benchmark + observable state; the observable() view
tasks.py        TaskEnvironment: hidden benchmark -> noisy observed success (THE only channel)
backends.py     LLMBackend: HFTransformersBackend | OllamaBackend | DeterministicBackend (+ cache)
prompts.py      Observable-only prompt construction + robust JSON action parser
agent.py        DecisionContext, Action, ReciprocityGift, LLMAgent
pricing.py      ExcessDemandPricing (no benchmark term)
market.py       Market loop: decide -> demand -> task outcomes -> reputation -> prices -> log
metrics.py      Spearman/Kendall/Pearson, market shares, price/ranking distortion, recovery time
simulation.py   run_baseline / run_reputation_shock / run_behavioral_bias (the 3 experiments)
plots.py        The six figures
main.py         CLI entry point + CSV/JSON logging
```

### Extension points

* **Swap the model** — `--model-id` or `LLMConfig.model_id`; add a backend by
  subclassing `LLMBackend`.
* **Change the decision** — edit prompt construction in `prompts.py`; the
  observable-only contract is enforced by `MarketAsset.observable()`.
* **Add a behavioural bias** — model it as extra *state* on `DecisionContext`
  (as `ReciprocityGift` does) so it never touches the quality signal.
* **Change the pricing rule** — implement an alternative updater with the same
  interface as `ExcessDemandPricing`.

---

## Design choices, limitations & threats to validity

* **Agent competence bounds evaluation quality.** Market evaluation is only as
  good as the agents' ability to reason over noisy evidence. The deterministic
  ablation (a competent rule) recovers the benchmark order essentially perfectly
  (Spearman ≈ 1). A capable LLM (Qwen2.5-3B) also recovers it; a weaker LLM
  (Qwen2.5-1.5B) identifies the top model but discriminates the mid-tier poorly.
  This *capability threshold* is a first-class result, not a bug.
* **Observed success is a proxy.** Quality reaches the market only through noisy
  task outcomes. This is deliberate and is the permitted channel — but it means
  the market inherits the task process's noise and any mismatch between "task
  success" and the benchmark being targeted (a Goodhart risk).
* **Payoff aid.** Prompts optionally show `expected earnings = observed_rate ×
  reward` (arithmetic on observables only, no benchmark). It compensates for
  small models' weak mental arithmetic. Disable with `--no-success-history`-style
  ablation (`SimulationConfig.show_expected_reward = False`) to study its effect.
* **Small markets are shallow.** With few models/agents, prices are noisier and
  a behavioural faction can distort them; rankings can invert below a critical
  quality gap. Scale `--agents`/`--rounds` for tighter estimates.
* **Reflexivity.** Prices feed back into agent decisions, which move prices;
  equilibria can depend on path and seed. We report seeds and full trajectories.
* **Toy market by design.** This is a mechanism validator, not a realistic
  financial simulation, and not blockchain/crypto. It complements benchmarks; it
  does not replace them.
