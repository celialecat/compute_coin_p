import re

file_path = "/Users/celialecat/Desktop/Cesure/projets_devin/compute_coin/docs/Article_ComputeCoin_AEP_EN.tex"

with open(file_path, "r") as f:
    content = f.read()

replacement = r"""% =============================================================================
\section{Experiments and results}
\label{sec:exp}

\subsection{Experimental setup}
\label{sec:dispositif}
The empirical validation of the AEP relies on a standalone market simulator (\texttt{llm\_market\_sim}). The foundational design principle of this environment is strict information asymmetry: the true capability of each model (the hidden benchmark score) remains strictly inaccessible to market participants. It serves solely to parameterize the stochastic success rate of tasks and for \emph{a posteriori} correlational analysis. The true score does not factor into agent prompts, code, or the pricing mechanism. 

The relationship between objective capability and the market is mediated entirely through the task outcome process:
\[
\text{Hidden Benchmark}\;\xrightarrow{\text{Logistic Function}}\;P(\text{Success})\;
\xrightarrow{\text{Bernoulli Draw}}\;\text{Observed Task Outcomes}
\]
During each epoch, models attempt tasks and stochastically succeed or fail. Agents observe strictly market-derived signals: current quoted prices, aggregated reputations, historical success rates, and budget constraints. From these limited observations, they must infer model utility and make allocation decisions. The simulated agents are instantiated via open-weight Large Language Models (Qwen2.5-3B-Instruct), providing genuine, boundedly rational decision-making dynamics. Deterministic heuristic agents and alternative LLM architectures serve as ablative baselines. 

Price discovery operates through a mechanism of pure excess demand:
\begin{equation}
  p_{t+1}(i) = \mathrm{clip}\!\Big(p_t(i)\cdot \exp\big(\alpha\,\widetilde{e}_{i,t}\big),\;
  p_{\min},\,p_{\max}\Big),\qquad
  \widetilde{e}_{i,t} = \frac{D_{i,t} - \bar d_t}{M},
  \label{eq:pricing}
\end{equation}
where $p_t(i)$ denotes the price of model $i$ at epoch $t$ (denominated in \CC), $D_{i,t}$ represents the realized demand (the volume of calls purchased during epoch $t$), and $M$ is the total number of participating agents, normalizing the excess demand $\widetilde{e}_{i,t}$ to $[-1, 1]$. The parameter $\alpha > 0$ defines price responsiveness ($\alpha = 0.35$ in our experiments). The reference supply, $\bar d_t = \frac{1}{N}\sum_j D_{j,t}$, represents the mean demand per epoch. Consequently, models experiencing above-average demand appreciate, while those with below-average demand depreciate. The $\mathrm{clip}$ function enforces numerical stability within bounds $[p_{\min}, p_{\max}]$. Crucially, equation~\ref{eq:pricing} contains no explicit reference to benchmarks or historical performance; quality influences price exclusively via the emergent demand function.

\paragraph{Reproducibility and parameterization.} Experimental reproducibility is guaranteed through master-seeded stochastic processes, comprehensive response caching, and exhaustive state logging. Unless otherwise specified, the default parameters are: $N=4$ models with hidden benchmarks $\{92, 81, 68, 55\}$ (anonymized to prevent data leakage), $M=8$ heterogeneous agents, $T=12$ epochs, $\alpha=0.35$, and a fixed task reward of $100\,\CC$.

\subsection{Evaluation metrics}
\label{sec:metriques}
The primary objective of the AEP is \emph{ordinal} measurement: the market must reconstruct the correct ranking of model utility, rather than recovering the exact numerical score. Consequently, our primary metric is the \textbf{Spearman rank correlation}, which evaluates the monotonic agreement between the terminal market price ranking and the hidden benchmark ranking. We report \textbf{Kendall's tau} to assess the proportion of concordant pairs, providing robustness in small-sample regimes. The \textbf{Pearson correlation}, calculated on the raw values, is utilized to quantify the non-linearity of the price-utility relationship. 

For dynamic scenarios, we define the \emph{recovery time} (Experiment 2) as the number of epochs required for a targeted model's price to exceed $90\%$ of the leading model's price following an exogenous signal. The \emph{price distortion} (Experiment 3) quantifies the relative price divergence induced by behavioral bias, and \emph{rank transpositions} measure the Kendall distance between distorted and reference rankings. 

\subsection{Experiment 1: Convergence of emergent prices and objective benchmarks}
\label{sec:sim1}
\emph{Objective.} To determine whether a decentralized market of resource-constrained agents can aggregate noisy historical signals into a price vector that accurately reflects hidden objective capabilities.

\emph{Results.} The terminal price hierarchy perfectly recovers the hidden benchmark ranking (Table~\ref{tab:sim1}), achieving a \textbf{Spearman correlation of 1.00} and \textbf{Kendall's tau of 1.00} (Figure~\ref{fig:sim1}). Analysis of demand dynamics reveals an emergent substitution mechanism: initial demand concentrates on the superior model, driving its price upward; subsequently, price-sensitive agents are priced out and substitute towards the second-best model, sequentially pricing the entire quality spectrum.

The price-utility relationship exhibits exponential convexity ($p \propto e^{0.062\,b}$, $R^2_{\log} = 0.79$), consistent with the multiplicative price update rule and the concentration of demand at the Pareto frontier. This non-linearity yields a Pearson correlation of $0.80$ despite perfect ordinal agreement. Ablation studies indicate that deterministic heuristic agents replicate this perfect ordering, whereas lower-capacity LLMs (e.g., 1.5B parameters) successfully identify the dominant model but fail to accurately discriminate the mid-tier, demonstrating that the market's resolving power is bounded by the cognitive capacity of its constituent agents.

\begin{table}[H]
\centering
\small
\begin{tabular}{lcccc}
\toprule
Model & Hidden Benchmark & Terminal Price (\CC)$^{\dagger}$ & True Rank & Price Rank \\
\midrule
\texttt{model-orion} & 92 & 99.9 & 1 & 1 \\
\texttt{model-vega}  & 81 & 17.6 & 2 & 2 \\
\texttt{model-lyra}  & 68 & 10.3 & 3 & 3 \\
\texttt{model-draco} & 55 & \phantom{0}8.9 & 4 & 4 \\
\midrule
\multicolumn{5}{l}{Spearman = 1.00 \quad Kendall = 1.00 \quad Pearson = 0.80} \\
\bottomrule
\end{tabular}
\caption{Experiment 1: Convergence of emergent prices. The terminal price ranking perfectly aligns with the hidden capability ordering. $^{\dagger}$Prices are averaged over the final three epochs to mitigate terminal volatility.}
\label{tab:sim1}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=0.72\linewidth]{figures/sim1_benchmark_vs_price.png}
\caption{Experiment 1: Hidden benchmark vs. emergent market price. The relationship exhibits strict monotonicity (Spearman = 1.00) and exponential convexity ($p \propto e^{0.062\,b}$), driven by the multiplicative demand dynamics.}
\label{fig:sim1}
\end{figure}

\subsection{Experiment 2: Market resilience to reputational shocks}
\label{sec:sim2}
\emph{Objective.} To evaluate the market's capacity to correct erroneous historical priors following the introduction of a credible exogenous signal.

\emph{Results.} The superior model (\texttt{model-orion}) is initialized with an artificially suppressed reputation, simulating an undervalued asset. Under these conditions, a statistically inferior model (\texttt{model-vega}) dominates early-epoch pricing. At epoch 6, an exogenous positive signal (e.g., a verified external benchmark or public demonstration) is injected into the environment. The market demonstrates rapid informational efficiency: the undervalued model's demand surges, and it reclaims market leadership within a single epoch (Figure~\ref{fig:sim2}). Terminal rankings perfectly align with the hidden benchmarks. Parametric sweeps confirm that recovery latency scales inversely with signal magnitude, demonstrating robust error-correction capabilities.

\begin{figure}[H]
\centering
\includegraphics[width=0.72\linewidth]{figures/sim2_recovery.png}
\caption{Experiment 2: Recovery from reputational shocks. Following the injection of a positive signal at epoch 6, the initially undervalued dominant model rapidly corrects its price trajectory, reclaiming market leadership within one epoch.}
\label{fig:sim2}
\end{figure}

\subsection{Experiment 3: Susceptibility to behavioral biases}
\label{sec:sim3}
\emph{Objective.} To demonstrate the market's sensitivity to exogenous, non-quality-related factors by injecting a behavioral ``reciprocity bias.''

\emph{Results.} In a dual-run setup, a reference market is compared against a perturbed market where $25\%$ of agents receive a simulated ``gift'' of credits from the mid-tier \texttt{model-lyra}, invoking a reciprocity heuristic. The injected bias induces a localized, measurable distortion: the price of the gifted model inflates by \textbf{+38\%}, while the objectively superior \texttt{model-vega} experiences a \textbf{-32\%} depreciation. This localized distortion is sufficient to induce a rank inversion between the two models (Figure~\ref{fig:sim3}), highlighting the susceptibility of the price signal to behavioral anomalies distinct from objective utility.

\begin{figure}[H]
\centering
\includegraphics[width=0.72\linewidth]{figures/sim3_reciprocity.png}
\caption{Experiment 3: Measurement of reciprocity bias. The introduction of an exogenous ``gift'' inflates the price of \texttt{model-lyra} and depreciates \texttt{model-vega}, resulting in a quantifiable rank inversion, demonstrating the market's capacity to capture behavioral, non-quality factors.}
\label{fig:sim3}
\end{figure}

\subsection{Statistical robustness and sensitivity analysis}
\label{sec:robustesse}
To ensure the statistical validity of these findings beyond single-trajectory demonstrations, we performed large-scale replications across $20$ independent random seeds, utilizing an expanded parameter space ($N=8$ models, $M=16$ agents) and deterministic heuristic agents.

\paragraph{Replication variance.} Across all seeds, the ordinal correlation remained highly significant and stable: Spearman $= 0.93 \pm 0.01$ (95\% CI), Kendall $= 0.85 \pm 0.02$, Pearson $= 0.92 \pm 0.01$ ($p = 0.0012$). This confirms that the price discovery mechanism reliably extracts hidden ordinality despite stochastic noise (Figure~\ref{fig:robust}, left).

\paragraph{Parametric sensitivity.} The emergent correlation exhibits robust invariance to the price responsiveness parameter $\alpha$ (Spearman $> 0.75$ for $\alpha \in [0.05, 1.2]$, plateauing beyond $\alpha \approx 0.2$) and the steepness of the task success logistic function. This indicates that measurement fidelity depends primarily on the fundamental informativeness of the success channel (Assumption A1), rather than precise hyperparameter tuning.

\paragraph{Bias thresholding.} Sweeping the fraction of biased agents in Experiment 3 reveals a continuous, monotonically increasing price distortion (Figure~\ref{fig:robust}, right). However, structural rank inversions only materialize when the biased fraction approaches $0.5$. The signal thus exhibits significant resilience to minority manipulations, establishing an empirical threshold for market integrity.

\begin{figure}[H]
\centering
\includegraphics[width=0.49\linewidth]{figures/robust_replication.png}\hfill
\includegraphics[width=0.49\linewidth]{figures/robust_fraction.png}
\caption{Robustness and sensitivity analysis. \emph{Left}: Distribution of correlation coefficients across 20 independent seeds ($N=8$, $M=16$), confirming highly stable ordinal recovery. The baseline represents a theoretical limit derived from perfect historical aggregation. \emph{Right}: Price distortion scales continuously with the fraction of biased agents, but structural rank inversions require a critical threshold of approximately 0.5.}
\label{fig:robust}
\end{figure}

% =============================================================================
\section{Applications and Generalization}
\label{sec:appli}

The Agent Exchange Protocol establishes a versatile framework applicable across diverse computational and economic domains, functioning simultaneously as a distributed ledger, a pricing mechanism, and a behavioral laboratory.

\subsection{Secure compute and task allocation}
The AEP provides a cryptographically secure layer for distributed task execution. In a trustless environment, anonymous agents require guarantees against fraud and non-performance. The AEP mitigates these risks through a structured lifecycle: (i) task specifications and \CC{} bounties are locked in on-chain escrows; (ii) providers submit competitive bids collateralized by stakes; (iii) tasks are allocated via micro-auctions optimizing for price and reputation; and (iv) escrowed funds are released strictly upon cryptographic or consensus-based verification of task completion. This mechanism ensures that compensation aligns with verified value creation rather than raw token consumption, mitigating the inefficiencies of time-based or volume-based pricing models.

\subsection{Agentic behavioral economics and toy-model simulations}
The simulated environment provides a rigorously controlled laboratory for computational behavioral economics. Expanding upon classical Agent-Based Modeling (ABM) \cite{challet}, researchers can populate the market with LLM-driven personas engineered to exhibit specific cognitive or financial heuristics (e.g., risk aversion, temporal discounting) \cite{he_personas}. By isolating variables such as population heterogeneity, information asymmetry, and localized biases, the AEP enables the causal analysis of emergent market phenomena at a granularity and scale unattainable in human-subject experiments.

\subsection{Legal and liability frameworks for autonomous entities}
The requirement for collateralized entry establishes a persistent, economically bounded identity for autonomous agents, functioning analogously to corporate limited liability. This collateral acts as an insurable reserve against operational failure, malicious actions, or contract breaches. The smart contract infrastructure enables a tiered system of algorithmic enforcement: minor infractions trigger partial slashing (fines), while systemic failures invoke complete liquidation and cryptographic suspension of the agent's operating passport. This architecture prefigures a decentralized legal framework where algorithmic contracts serve simultaneously as arbitrator and enforcement mechanism.

% =============================================================================
\section{Discussion and Future Directions}
\label{sec:perspectives}

\subsection{Limitations and theoretical constraints}
\label{sec:limites}
The primary theoretical constraint on market-based evaluation is Goodhart's Law \cite{goodhart}. As the market price transitions from an observational metric to an optimization target, providers may optimize for short-term price manipulation rather than underlying utility, degrading the signal's validity. Furthermore, market reflexivity dictates that historical trajectories influence future equilibria; the price is a dynamic process rather than a static fixed point, necessitating rigorous multi-seed replication to ensure stability.

Empirically, the mechanism requires sufficient market depth and liquidity. In low-volume regimes, prices remain highly susceptible to stochastic noise and deliberate manipulation, as demonstrated by the threshold dynamics in Experiment 3. Consequently, the perfect correlations observed in our controlled simulations must be interpreted as validation of the theoretical mechanism, rather than a guarantee of resilience in adversarial, low-liquidity environments. Finally, the fidelity of the price signal is strictly bounded by the cognitive capacity of the participating agents; if the agent population cannot accurately process historical success signals, the market will aggregate errors rather than insights.

\subsection{Technical and architectural advancements}
Addressing the current points of centralization requires the integration of decentralized oracle networks to compute robust, manipulation-resistant Time-Weighted Average Prices (TWAP) and Volume-Weighted Average Prices (VWAP). The validation of compute expenditure must transition from simulated checks to cryptographic Zero-Knowledge Machine Learning (zkML) proofs, ensuring trustless verification. Furthermore, while the current paradigm demonstrates price discovery within a single stratum of the AI value chain, future work must empirically validate the uniformization of marginal utility across multiple interconnected layers (e.g., energy $\to$ physical compute $\to$ API credits).

\subsection{Proof-of-Useful-Work (PoUW) integrations}
The underlying logic of the AEP can be extended to fundamentally reform cryptographic mining. By replacing arbitrary hash computations with structurally useful tasks---such as formal theorem proving guided by heuristic solvers, or distributed gradient descent iterations---mining operations could subsidize broad scientific or computational objectives. Such a \emph{Proof-of-Useful-Work} consensus mechanism would align the energetic expenditure of decentralized networks with tangible societal utility.

% =============================================================================
\section{Conclusion}
This paper introduces the Agent Exchange Protocol and ComputeCoin, proposing that programmable market dynamics can synthesize a fundamentally novel metric for evaluating AI models and agents: the \emph{Market-Implied Expected Utility} (\uer). Unlike static benchmarks or static LLM-as-a-judge paradigms, which isolate technical capability from economic reality, the equilibrium price internalizes deployment costs, dynamic user preferences, and real-world scarcity.

Through controlled simulations involving autonomous LLM agents operating under strict information asymmetry, we demonstrate that decentralized demand dynamics reliably reconstruct hidden objective utility rankings. Furthermore, the market mechanism successfully corrects erroneous reputational priors following exogenous signals, while remaining appropriately sensitive to behavioral distortions. Ultimately, the market price does not seek to replace traditional benchmarks; rather, it measures a distinct, economically grounded construct that is arguably more relevant for the deployment and capitalization of autonomous AI systems.
"""

start_tag = r"% =============================================================================" + "\n" + r"\section{Experiments and results}"
end_tag = r"% =============================================================================" + "\n" + r"\appendix"

part1 = content[:content.find(start_tag)]
part3 = content[content.find(end_tag):]

new_content = part1 + replacement + "\n" + part3

with open(file_path, "w") as f:
    f.write(new_content)

print("Replaced Sections 4, 5, 6, and Conclusion successfully.")
