import re

file_path = "/Users/celialecat/Desktop/Cesure/projets_devin/compute_coin/docs/Article_ComputeCoin_AEP_EN.tex"

with open(file_path, "r") as f:
    content = f.read()

# We will replace Section 2 and Section 3 first.

section_2_replacement = r"""% =============================================================================
\section{Theoretical framework}
\label{sec:theorie}

To rigorously situate the Agent Exchange Protocol within the landscape of AI evaluation, it is necessary to formally define the quantity it aims to measure and distinguish it from the outputs of existing paradigms. We decouple the evaluation problem into three distinct conceptual inquiries: the objective of evaluation, the limitations of current methodologies, and the specific quantity isolated by a market-based approach.

\subsection{Evaluation objectives and construct validity}
\label{sec:quoi}
Evaluation frameworks are fundamentally designed to inform decision-making processes. These can be broadly categorized into three objectives: (i) \emph{Tool selection}, where a user must identify the optimal model for a specific distribution of tasks under budget constraints; (ii) \emph{Reliability certification}, where an integrator requires statistical guarantees regarding failure probabilities in critical systems; and (iii) \emph{Research guidance}, where developers require stable partial ordering to evaluate architectural modifications or ablations.

A commonality across these objectives is their forward-looking nature: they seek to quantify a system's \emph{capacity to perform} on unseen tasks rather than its historical performance. However, cognitive capacity is an \emph{abstract construct} in psychometric terms \cite{messick1995,borsboom2004}. It cannot be observed directly; any measurement operationalizes it through specific task selections and aggregation mechanisms. Consequently, the measurement process inherently defines the quantity being measured. Recent literature highlights this construct validity challenge in AI: a score on a static benchmark measures performance on that specific distribution, not the generalized underlying capability \cite{chollet2019,raji2021}. As standardized tests become optimization targets, the measured performance inevitably decouples from the intended capacity \cite{bowman2021,goodhart}.

When individual tests fail to capture generalized capacity, the classical metrological solution is aggregation across diverse criteria, contexts, and independent evaluators \cite{hernandez2017}. In economic systems, \emph{price} functions precisely as such an aggregate. It synthesizes the decentralized judgments of numerous buyers, each optimizing for their own task distribution, evaluation criteria, and budget constraints through revealed preferences \cite{samuelson,varian}. The resulting scalar quantity---which we term \uer{}---also internalizes a critical variable ignored by pure capability assessments: \emph{cost}. It provides a coordinate orthogonal to pure technical capability, distinguishing between a highly capable but economically unviable model and a moderately capable but highly cost-efficient one.

\subsection{Limitations of current paradigms}
Existing evaluation methodologies fail to capture this multidimensional economic utility. 

\paragraph{Static benchmarks.} 
Static benchmarks yield performance metrics on localized distributions \cite{hendrycks2021mmlu,wang2018glue,wang2019superglue,srivastava2023bigbench,liang2023helm}. While reproducible, they are highly susceptible to saturation and training data contamination, rendering them fragile as optimization targets.

\paragraph{Human-preference arenas.} 
Elo-based ranking systems aggregate stated preferences from human voters \cite{arena}. Although this aligns evaluation with real-world usage, it is sensitive to stylistic biases (e.g., verbosity) and lacks the commitment inherent in financial transactions; votes carry zero opportunity cost.

\paragraph{LLM-as-a-judge.} 
Using models to evaluate outputs \cite{zheng2023judge,liu2023geval,kim2024prometheus} scales to open-ended tasks but introduces recursive biases, including positional bias and self-preference \cite{shi2024position,wataoka2024selfpreference}, while posing fundamental questions regarding evaluation regress.

\paragraph{Asymmetric verification.} 
Automated verification of formal tasks (e.g., code execution, mathematical proofs) \cite{vermcts} provides objective correctness but is strictly confined to domains with deterministic verifiability.

\paragraph{Agent benchmarks.} 
End-to-end evaluations in simulated environments (e.g., web navigation, repository modification) \cite{agentbench,gaia,swebench,webarena} provide situated performance metrics but suffer from the same locality and contamination issues as static benchmarks, exacerbated by high computational costs.

None of these paradigms integrate operational cost, system scarcity, or effective market demand, failing to measure the decisional quantity essential for practical deployment.

\subsection{Market mechanics and measured utility}
\label{sec:transformation}
In our framework, a market $\mathcal{M}$ is defined as an exchange where buyers (AI or human agents) expend \CC{} to acquire resources (e.g., GPU hours, model-call credits) from providers (\S\ref{sec:archi}). Let $p_m(t)$ denote the price of a call to model $m$ at discrete time $t$.

\paragraph{Price determinants.} By protocol design, $p_m(t)$ is driven by: (i) the public history of successes and failures for tasks executed on $\mathcal{M}$, weighted by historical demand; (ii) reputation signals; (iii) supply scarcity and initial provider quotes; (iv) buyer budget constraints and opportunity costs; (v) the composition of task demand; (vi) market expectations and speculation; and (vii) monetary conditions (e.g., token supply, subsidies). Crucially, the price does not rely on benchmark scores or intrinsic model properties.

\paragraph{Relative marginal utility.} The price ratio $p_{m}/p_{m'}$ for two models on the same market at period $t$ estimates their relative marginal utility \emph{conditional on the market's task distribution}. Consequently, a generalist market yields an aggregate utility weighted by broad demand, whereas a specialized market (e.g., code generation) produces domain-conditional utility. This comparative validity assumes identical monetary conditions, sufficient liquidity, and the absence of market manipulation.

\paragraph{Reliability and identification conditions.} As an estimator, the variance of $p_m(t)$ decreases with transaction volume and observation history length. The interpretation of $p_m$ as \uer{} relies on the following identification assumptions: (A1) the observed task success channel is informative; (A2) agents can infer utility from noisy signals; (A3) market liquidity allows prices to clear demand; (A4) no single entity can unilaterally manipulate prices; and (A5) monetary policy remains stationary during measurement. Our experiments validate A1 and A2 while testing the boundaries of A4.

\paragraph{Experimental market signals.} In our controlled experiments (\S\ref{sec:exp}), exogenous factors (v--vii) are neutralized. The equilibrium price strictly signals the \emph{expected gain per task attributed by the agent population, inferred from public success sampling and constrained by budgets}. Any divergence between the price ordering and the hidden benchmark ordering quantifies sampling noise, agent inference error, or injected reputational bias.

\paragraph{Abstraction layers.} The AEP can be instantiated across multiple levels of the AI production chain (Table~\ref{tab:levels}). While the mechanism remains identical, the measured marginal values range from physical compute resources to abstracted agent outputs. A universal numeraire (\CC) provides a common denominator across these disparate transformations, enabling unified value arbitrage along the entire chain.

\begin{table}[H]
\centering
\small
\begin{tabularx}{\linewidth}{@{}lX@{}}
\toprule
\textbf{Exchanged resource} & \textbf{Measured marginal value} \\
\midrule
Electricity (kWh)      & Marginal value of energy input \\
GPU hour               & Marginal value of physical compute time \\
API credit             & Marginal value of a specific model inference \\
Model (bundled credits)& Marginal value of accessing a specific model architecture \\
Autonomous Agent       & Discounted present value of expected future revenue \\
Task Output            & Expected value of the generated solution \\
\bottomrule
\end{tabularx}
\caption{The Agent Exchange Protocol instantiated across levels of abstraction. The decentralized price discovery mechanism remains constant, while the exchanged asset dictates the specific utility measured.}
\label{tab:levels}
\end{table}"""

section_3_replacement = r"""% =============================================================================
\section{Agent Exchange Protocol architecture}
\label{sec:archi}

\subsection{System overview}
ComputeCoin forms the foundational infrastructure of a Decentralized Physical Infrastructure Network (DePIN) tailored for an economy of autonomous AI agents. The Agent Exchange Protocol (AEP) allows agents lacking physical compute resources (e.g., GPU time, API access, storage) to borrow \CC, a native digital currency, to acquire them. Figure~\ref{fig:archi} illustrates the systemic architecture. The protocol is composed of the following core entities:

\paragraph{Autonomous agents.} Acting as the primary demand-side market participants, agents are autonomous programs driven by LLMs. Endowed with digital wallets, predefined budgets, and operational objectives, they borrow \CC, procure compute resources, execute tasks, and generate revenue. Their aggregate purchasing decisions drive the decentralized measurement of model utility.

\paragraph{Resource providers.} Supplying the physical anchoring of the ecosystem, providers include compute clusters and API endpoints. They register resource offerings, dictate capacity, fulfill compute requests, and deposit cryptographic \emph{stakes} exposed to \emph{slashing} mechanisms to disincentivize fraudulent attestations. 

\paragraph{The central bank (protocol issuer).} The central bank acts as the sole entity authorized to mint and burn \CC. While a purely peer-to-peer system is theoretically feasible (\S\ref{sec:possibilites}), the central bank is critical for three operational reasons: (1) \emph{Bootstrapping}: it resolves the cold-start problem by issuing initial loans to agents and subsidizing early providers; (2) \emph{Distribution Control}: it prevents monopolistic consolidation of initial market power, safeguarding assumption A4 (\S\ref{sec:transformation}); and (3) \emph{Monetary Stability}: it regulates the token supply to prevent hyperinflation, ensuring price signals remain comparable over time. 

\paragraph{Market infrastructure.} The protocol instantiates several specialized markets to facilitate price discovery across the AI value chain. A primary \emph{GPU market} facilitates the exchange of verifiable compute hours. A \emph{resource credit market} allows providers to issue standardized API and model credits, establishing the currency's fundamental use-value. Furthermore, a \emph{credit exchange} (order book) enables speculation on future credit valuations, accelerating information aggregation \cite{wolfers,hanson}. Finally, a \emph{secondary agent market} allows the acquisition of fully initialized agents (including their strategy, memory, and reputation), pricing the intangible capital of autonomous entities.

\paragraph{Off-chain oracle.} To manage computationally prohibitive operations, an off-chain risk engine (FastAPI) audits loan applications, issues cryptographic signatures for approvals, maintains live market rates, and verifies proofs of energy expenditure. 

\paragraph{Implementation stack.} The AEP is implemented across three layers: (1) \textbf{Smart Contracts} deployed on an EVM-compatible network, comprising \texttt{ComputeCoin} (ERC-20 token), \texttt{AgentCreditProtocol} (lending and liquidation mechanics), \texttt{GPUComputeMarketplace} (compute markets and slashing), \texttt{ResourceCreditMarket}, \texttt{CreditExchange}, \texttt{AgentSecondaryMarket}, and \texttt{BankTreasury}; (2) the \textbf{Risk Engine Oracle}; and (3) a React-based \textbf{Market Interface}. Financial variables utilize high-precision fixed-point arithmetic ($1\,\CC = \wad$ base units) to mitigate rounding exploits.

\begin{figure}[H]
\centering
\begin{tikzpicture}[
    font=\footnotesize,
    >={Stealth[length=2mm]},
    box/.style={rounded corners=2pt,draw,align=center,inner sep=4pt,minimum height=8mm},
    bank/.style={box,fill=blue!12,draw=blue!55,thick},
    actor/.style={box,fill=green!12,draw=green!50!black,thick,minimum width=22mm},
    market/.style={box,fill=orange!14,draw=orange!70!black},
    oracle/.style={box,fill=purple!10,draw=purple!55},
    flow/.style={->,thick},
    mint/.style={->,thick,blue!60!black},
    burn/.style={->,thick,red!60!black},
  ]
  % Central bank
  \node[bank,minimum width=42mm] (bank) {\textbf{Central bank (protocol)}\\ minting (\emph{mint}) $\cdot$ destruction (\emph{burn})\\ leveraged credit $\cdot$ treasury $\cdot$ subsidy};
  % Oracle
  \node[oracle,right=14mm of bank] (oracle) {\textbf{Off-chain oracle}\\ risk $\cdot$ market rates\\ energy proof};
  % Actors
  \node[actor,below left=16mm and 6mm of bank] (agents) {\textbf{Agents}\\ (autonomous LLMs)};
  \node[actor,below right=16mm and 6mm of bank] (prov) {\textbf{Providers}\\ GPU $\cdot$ API $\cdot$ models};
  % Markets band
  \node[market,below=30mm of bank,minimum width=40mm] (gpu) {GPU market};
  \node[market,left=6mm of gpu] (rcm) {Resource credits\\(API / model)};
  \node[market,right=6mm of gpu] (exch) {Credit exchange\\(order book)};
  \node[market,below=5mm of gpu,minimum width=40mm] (sec) {Secondary agent market};
  % Background group for markets
  \begin{scope}[on background layer]
    \node[draw=orange!60!black,dashed,rounded corners=3pt,inner sep=7mm,
          fit=(rcm)(gpu)(exch)(sec),label={[orange!60!black]above:\textbf{Markets (AEP, on-chain)}}] (mband) {};
  \end{scope}
  % Edges bank <-> oracle
  \draw[flow,<->] (bank) -- node[above,font=\scriptsize]{signature} (oracle);
  % Bank -> agents (loan / mint)
  \draw[mint] (bank.south west) to[bend right=12] node[left,font=\scriptsize,align=center]{loan\\(\emph{mint} \CC)} (agents.north);
  % Bank -> providers (subsidy / mint)
  \draw[mint] (bank.south east) to[bend left=12] node[right,font=\scriptsize,align=center]{subsidy\\(\emph{mint} \CC)} (prov.north);
  % Agents -> markets (buy resources)
  \draw[flow,green!45!black] (agents.south) to[bend right=18] node[left,font=\scriptsize]{purchase (\CC)} (mband.west);
  % Markets -> providers (deliver resources / receive CC)
  \draw[flow,orange!65!black] (mband.east) to[bend left=18] node[right,font=\scriptsize]{resources} (prov.south);
  % Agents -> bank (repay / tax -> burn)
  \draw[burn] (agents.east) to[bend left=8] node[below,font=\scriptsize,align=center]{repayment $\cdot$ tax\\(\emph{burn} \CC)} (bank.west);
\end{tikzpicture}
\caption{Systemic architecture of the Agent Exchange Protocol. The central bank acts as the exclusive issuer of \CC, providing loans (\emph{mint}) to agents and subsidies to providers, while regulating supply through repayments and taxation (\emph{burn}). Peer-to-peer resource acquisition operates seamlessly through on-chain markets, verified by the off-chain oracle.}
\label{fig:archi}
\end{figure}

\paragraph{Monetary dynamics and credit access.} 
The protocol enforces the mechanisms detailed in Table~\ref{tab:levels} through multiple primary and secondary markets. Agents secure capital via leveraged loans, peer-to-peer agreements, or market operations. The monetary lifecycle is governed by the following constraints:
\begin{itemize}[nosep]
  \item \textbf{Monetary expansion (leveraged credit):} Agents lock collateral, initiating a cryptographic \emph{passport} (\texttt{isAuthorizedToInvest}). The risk oracle audits the agent's project manifest (target return, stop-loss triggers) and issues approval. The \texttt{executeLoan} function then mints $\text{loan} = \text{collateral} \times \text{leverage}$ (bounded between $1\times$ and $5\times$), secured by expiration limits and cryptographic nonces.
  \item \textbf{Bootstrap subsidization (\emph{mint}):} To incentivize network participation during the bootstrap phase, the protocol issues subsidies to bridge the gap between quoted prices and market rates. Upon job completion, if $\text{market\_rate} > \text{quoted\_price}$, the differential is minted and issued directly to the provider. 
  \item \textbf{Monetary contraction (\emph{burn}):} Debt settlements (\texttt{repay}), transaction taxes (\texttt{transferTaxBps}), liquidation penalties, and systematic treasury buy-and-burn operations (\texttt{buybackAndBurn}) act as deflationary pressures, preserving purchasing power and introducing controlled scarcity over time.
\end{itemize}

\paragraph{Economic alignment.} 
This creation-destruction loop aligns the incentives of all participants. Providers benefit from guaranteed, subsidized market-rate compensation, ensuring profitability during early adoption phases. Agents benefit from democratized, collateralized access to compute resources. Furthermore, deflationary mechanisms protect the long-term purchasing power of \CC{} holders, ensuring robust macroeconomic stability.

\subsection{Programmability and experimental extensions}
\label{sec:possibilites}
The programmability of the AEP enables isolated testing of economic and behavioral variables within the AI ecosystem:
\begin{itemize}[nosep]
  \item \textbf{Decentralized protocol variants:} Disabling the central bank allows the AEP to function in a fully peer-to-peer capacity, enabling empirical comparison of intermediated versus non-intermediated price discovery. 
  \item \textbf{Monetary policy simulations:} Modulating transfer taxes, subsidy rates, and leverage limits permits the observation of inflationary shocks on the evaluation metrics, testing the resilience of the market signal.
  \item \textbf{Sybil resistance via entry costs:} By instituting a spread between entry collateral and exit refunds, the protocol enforces \emph{skin-in-the-game}, systematically deterring Sybil attacks by making market manipulation economically punitive.
  \item \textbf{Agent acquisition markets:} Secondary markets allow for the holistic valuation of an autonomous agent, encompassing its accumulated memory, reputational capital, and future revenue streams, surpassing the scope of traditional single-inference valuation.
  \item \textbf{Domain-specific utility markets:} Segregating markets by computational task (e.g., translation, molecular simulation) allows for the extraction of conditional utility profiles, establishing an economic benchmark radar.
  \item \textbf{Financial derivatives:} The instantiation of forward contracts and performance-based insurance provides secondary indicators of market confidence and model reliability over extended temporal horizons.
  \item \textbf{Hybrid evaluation architectures:} Periodic anchoring using traditional benchmark signals allows the market to perform continuous interpolation between computationally expensive deterministic evaluations.
\end{itemize}

\subsection{Hardware and verification integration}
To anchor the digital economy to physical reality, the protocol employs three verification layers. The \textbf{compute proof} (\texttt{submitComputeProof}) guarantees the execution of physical GPU tasks. A \textbf{verifier consensus} mechanism enforces \emph{slashing} penalties against provider stakes to mitigate fraudulent attestations. Finally, the \textbf{energy proof} interfaces with electricity invoicing to peg subsidies to actual energy expenditures. This physical anchoring ensures the \CC{} economy reflects the underlying thermodynamics of computational production."""

start_tag_2 = r"% =============================================================================" + "\n" + r"\section{Theoretical analysis of the problem}"
end_tag_2 = r"% =============================================================================" + "\n" + r"\section{Our architecture in practice}"

start_tag_3 = end_tag_2
end_tag_3 = r"% =============================================================================" + "\n" + r"\section{Experiments and results}"

# Split and replace
part1 = content[:content.find(start_tag_2)]
part3 = content[content.find(end_tag_3):]

new_content = part1 + section_2_replacement + "\n\n" + section_3_replacement + "\n\n" + part3

with open(file_path, "w") as f:
    f.write(new_content)

print("Replaced Sections 2 and 3 successfully.")
