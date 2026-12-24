"""Make the prediction-horizon definition (Advisory 90, Watch 60, Warning 30 days) the early
warning system of manuscript_22_12_25.tex; the other definitions go to a separate report."""
P = "/home/user/covid_19_cox_2026/manuscript/manuscript_22_12_25.tex"
TAB = "/home/user/covid_19_cox_2026/manuscript/tables/"
s = open(P).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)


def region(start, end, new):
    global s
    i = s.index(start); j = s.index(end, i)
    assert s.count(start) == 1
    s = s[:i] + new + s[j:]


# ---------------------------------------------------------------- abstract
rep("Furthermore, we developed a practical early warning system that monitors the recent increase in predicted risk using the estimated survival curves",
    "Furthermore, we developed a practical early warning system that monitors \\upd{the predicted probability of reaching the RED stage within the coming weeks} using the estimated survival curves")
i = s.index("The system provides 3 alert escalation levels to balance early detection against false alarms\\new{")
j = s.index("enabling timely intervention according to different levels of risk tolerance.", i)
s = s[:i] + ("The system provides 3 alert escalation levels to balance early detection against false alarms\\new{. \\upd{The Advisory, Watch and Warning levels monitor the probability of reaching RED within 90, 60 and 30 days, and their thresholds} are found automatically from the data, each threshold being set by a prespecified false-alarm rate (30\\%, 15\\% and 10\\%). In nested cross-validation on countries not used for this selection, with the outcome observed until December 2022, the Advisory, Watch and Warning levels detected \\upd{81\\%, 63\\% and 50\\%} of the RED transitions at least 30 days in advance, on average \\upd{about six, four and three months} before the transition, with false-alarm rates of \\upd{31\\%, 13\\% and 10\\%}}, ") + s[j:]

# ---------------------------------------------------------------- methods
METH = r"""\subsection{\new{Automatic selection of early warning points}}\label{sec:ewsmethod}
\new{The early warning system is built on the survival curves predicted by the piece-wise Cox model for countries not used to fit it (leave-one-out cross-validation, section~\ref{sec:ews}).} The absolute survival probability at a single time point is not sufficient for issuing early warnings. At the observed RED transition time, several event countries still retained survival probabilities above 0.5, whereas some censored countries reached comparable or even lower survival probabilities by the end of the observation period\new{ (Figure~\ref{fig:curves})}. In contrast, countries that eventually transitioned to the RED stage generally exhibited a more rapid decline in survival probability over time. \upd{To suggest an early warning system, we therefore monitor, at each day $t$, the predicted probability that a country which has not reached RED yet reaches it within the next $h$ days,
\begin{equation}
P(t,h) = 1 - \frac{S(t+h)}{S(t)},
\label{eq:risk}
\end{equation}
where $S(t)$ denotes the predicted survival probability at time $t$. Three alert levels of increasing severity are defined by decreasing horizons: the Advisory level monitors the probability of reaching RED within $h = 90$ days, the Watch level within $h = 60$ days and the Warning level within $h = 30$ days, so that the levels are ordered by the imminence of the predicted transition. A warning of a level is issued whenever its probability exceeds the threshold $T_\ell$ of that level. $P(t,h)$ uses the curve $S$ beyond day $t$, which is the model's prediction for the coming days; the outcome of the country is never used.}

\begin{newtextblock}
\paragraph{Methods on which the procedure builds.}
The procedure combines several established methods. \upd{The risk score is the conditional probability of an event within a fixed prediction window given survival up to the prediction time, as in dynamic prediction from survival models \citep{vanhouwelingen2007}.} The warnings are evaluated as outbreak detection systems are, by their sensitivity (true positive rate), false-alarm rate and timeliness (lead time) \citep{kleinman2006,buckeridge2007}. Each alert threshold is fixed by a prespecified false-alarm rate, as clinical early warning scores are operated at a chosen specificity \citep{smith2013,henry2015}. This is the Neyman--Pearson paradigm of classification, which bounds the type I error while maximizing detection \citep{rigollet2011,tong2018}, and the threshold is the order statistic of split conformal prediction, which gives a finite-sample guarantee on the false-alarm rate \citep{vovk2005,lei2018,angelopoulos2023}. The selection is evaluated by nested cross-validation \citep{varma2006,cawley2010} with bootstrap confidence intervals \citep{efron1993}.

"""
OUTC_START = "\\paragraph{Outcome labels for the early warning system.}"
i = s.index(OUTC_START); j = s.index("\n\n", i)
OUTC = s[i:j]

SEL = r"""

\begin{updtextblock}
\paragraph{Automatic selection of the early warning points.}
The thresholds of the three alert levels are selected automatically from the LOOCV survival curves. Let $i = 1, \dots, n$ index the countries, $\delta_i$ be the outcome label of country $i$ and $D_i$ its outcome time (its RED day if $\delta_i = 1$, its last day of follow-up if $\delta_i = 0$), $C_i \le D_i$ the last day of its survival curve (see the outcome labels above), and $S_i(t)$ its predicted survival curve, read as a step function. Let $N_1$ and $N_0$ denote the $n_1$ RED and the $n_0$ non-RED countries, and $L$ a minimum lead time: a warning is useful only if it is issued at least $L$ days before the transition. The admissible days of country $i$ are
\begin{equation}
\mathcal{A}_i = \{\, t : 0 \le t \le \min(C_i,\; D_i - L\,\delta_i) \,\},
\end{equation}
and each country is summarized, for each level $\ell$ with horizon $h_\ell$, by its highest score over these days,
\begin{equation}
M_{i\ell} = \max_{t \in \mathcal{A}_i} P_i(t,h_\ell), \qquad M_{i\ell} = -\infty \text{ if } \mathcal{A}_i = \emptyset .
\end{equation}
For a non-RED country, any warning during its follow-up is a false alarm; for a RED country, only warnings issued at least $L$ days before the transition are counted as detections. Each alert level $\ell \in \{\text{Advisory}, \text{Watch}, \text{Warning}\}$ is defined by a maximal false-alarm rate $\alpha_\ell$. Its threshold is an order statistic of the non-RED scores,
\begin{equation}
T_\ell = M_{(r_\ell)\ell}, \qquad r_\ell = \left\lceil (1-\alpha_\ell)(n_0+1) \right\rceil,
\end{equation}
where $M_{(1)\ell} \le \dots \le M_{(n_0)\ell}$ are the sorted scores of the non-RED countries ($T_\ell = +\infty$ if $r_\ell > n_0$). The scores do not depend on $\alpha_\ell$: the rate only selects the rank of the threshold, and for a new non-RED country exchangeable with the $n_0$ countries used to set it, this choice guarantees that the probability of a false alarm does not exceed $\alpha_\ell$ \citep{vovk2005,lei2018,tong2018}. The true positive rate of level $\ell$ is $\mathrm{TPR}_\ell = n_1^{-1}\,\#\{ i \in N_1 : M_{i\ell} > T_\ell\}$. The early warning point of country $i$ at level $\ell$ is the first admissible day on which its score exceeds the threshold,
\begin{equation}
\tau_{i,\ell} = \min\{\, t \in \mathcal{A}_i : P_i(t,h_\ell) > T_\ell \,\},
\end{equation}
and its lead time is $D_i - \tau_{i,\ell} \ge L$. The average lead time (ALT) of a level is the mean lead time over the detected RED countries.

Because the thresholds are selected on the same curves as those on which they are evaluated, their performance on these curves is optimistic. The selection rule was therefore evaluated by stratified nested 5-fold cross-validation \citep{varma2006}: in each outer fold, the three thresholds were selected on the training countries only and then applied once to the held-out countries; the results of the five held-out folds were pooled, and 95\% confidence intervals were obtained from 2000 bootstrap resamples of countries \citep{efron1993}. The final rule reported for practical use is obtained by applying the same selection to all 194 countries. The whole procedure is summarized in Algorithm~\ref{alg:ews}. We used false-alarm rates of 30\% (Advisory), 15\% (Watch) and 10\% (Warning), and report two minimum lead times, $L = 30$ and $L = 15$ days.

\begin{algorithm}[H]
\caption{Automatic selection of the early warning points}
\label{alg:ews}
\begin{algorithmic}[1]
\State \textbf{Input:} LOOCV survival curves $S_i$ up to day $C_i$, outcome time $D_i$ and label $\delta_i$ (observed until 31/12/2022), $i = 1,\dots,n$; rates $\alpha_\ell$ and horizons $h_\ell$; lead time $L$
\Function{Scores}{$L$}
\For{each country $i$ and each level $\ell$}
\State $M_{i\ell} \gets \max_{t \in \mathcal{A}_i} \left(1 - S_i(t+h_\ell)/S_i(t)\right)$ \Comment{$-\infty$ if $\mathcal{A}_i$ is empty}
\EndFor
\EndFunction
\Function{SelectRule}{$M$, countries}
\For{each level $\ell$}
\State $T_\ell \gets$ the $\lceil (1-\alpha_\ell)(n_0+1) \rceil$-th smallest $M_{i\ell}$ of the non-RED countries
\EndFor
\State \Return $\{T_\ell\}_\ell$
\EndFunction
\State $M \gets$ \Call{Scores}{$L$} \Comment{each $M_{i\ell}$ uses only the curve of country $i$}
\For{each outer fold $f$ of a stratified 5-fold split}
\State $T_f \gets$ \Call{SelectRule}{$M$, training countries of $f$}
\State issue warnings $\tau_{i,\ell}$ for the held-out countries of $f$ with $T_f$
\EndFor
\State pool the held-out warnings: TPR, FPR and ALT per level; 95\% CI by bootstrap over countries
\State $T^* \gets$ \Call{SelectRule}{$M$, all countries} \Comment{final rule}
\end{algorithmic}
\end{algorithm}

\paragraph{Covariates known at the time of the warning.}
In the piece-wise Cox model, each time-dependent covariate enters every stage through its summary over the whole stage (maximum of the cumulative tests and vaccination, mean of the stringency index, section~\ref{sec:cox}). A survival curve built from these summaries therefore uses, at day $t$, covariate values that are only observed after $t$. The procedure was thus also evaluated with \emph{covariates known at day $t$}: at each day $t$, the summaries are computed from the days up to $t$ only (the summary of the current stage is updated every day, and a stage that has not been reached yet takes the last value of the previous one), and $P_i(t,h)$ is computed from the curve predicted with these summaries. The fitted model is the same; only the covariates used for the prediction at day $t$ change, as they would in prospective use.
\end{updtextblock}
\end{newtextblock}

"""
region("\\subsection{\\new{Automatic selection of early warning points}}", "\\section{Results}", METH + OUTC + SEL)

# ---------------------------------------------------------------- results 4.2
i = s.index("\\subsection{\\new{Prediction: global risk curves and the early warning system}}")
j = s.index("The proposed piece-wise Cox model demonstrates good predictive performance", i)
HEAD = s[i:j]
TABH = open(TAB + "tab_ews_horizon_pop100k.tex").read().strip()
RESU = r"""The proposed piece-wise Cox model demonstrates good predictive performance, as reflected by a C-index of \upd{0.83 (0.832)} and the clear separation between the predicted survival curves of event and censored countries. \new{The early warning points were selected from these curves by the procedure of section~\ref{sec:ewsmethod}.}

\begin{updtextblock}
\paragraph{Performance of the early warning system.}
Figure~\ref{fig:tprk}a shows, for each level, the highest predicted probability of reaching RED within its horizon over the admissible days, for the RED and the non-RED countries, with the thresholds selected on all countries. Most non-RED countries never exceed a predicted probability of 0.1 within 90 days, whereas the RED countries are spread over the whole range. The three early warning points are reached when the predicted probability of reaching RED exceeds 0.106 within 90 days (Advisory), 0.170 within 60 days (Watch) and 0.135 within 30 days (Warning). The Warning threshold is lower than the Watch threshold because it applies to a shorter horizon: a probability of 0.135 of reaching RED within 30 days is reached later than a probability of 0.170 within 60 days, and is exceeded by fewer non-RED countries. These thresholds do not depend on the minimum lead time, which only changes the days on which RED countries can be warned. Table~\ref{tab:ews} reports the performance of these levels on held-out countries.

\begin{table}[H]
\centering
\caption{Performance of the early warning system in nested 5-fold cross-validation (held-out countries pooled; 95\% bootstrap confidence intervals in brackets). Outcome observed until 31 December 2022: 132 RED and 62 non-RED countries. Final rule selected on all 194 countries: thresholds 0.106 (Advisory, $h = 90$ days), 0.170 (Watch, $h = 60$ days) and 0.135 (Warning, $h = 30$ days) with full-stage covariates; 0.223, 0.357 and 0.311 with covariates known at day $t$.}
\label{tab:ews}
\small
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lllccc}
\toprule
Covariates & Minimum lead time & Level (horizon, false-alarm rate $\alpha_\ell$) & TPR (\%) & FPR (\%) & ALT (days)\\
\midrule
""" + TABH + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

With a minimum lead time of 30 days, the Advisory level, which prioritizes early detection, detects 81\% of the RED transitions on average 179 days in advance, at the cost of a false-alarm rate of 31\%. The Watch level provides a more balanced trade-off, detecting 63\% of the transitions 129 days in advance with 13\% false alarms. The Warning level prioritizes warning reliability: it raises false alarms for 10\% of the non-RED countries and still detects 50\% of the transitions, 104 days in advance. Reducing the minimum lead time to 15 days increases the detection rates of the three levels to 82\%, 65\% and 57\% with the same false-alarm rates, at the price of slightly shorter lead times (177, 125 and 94 days). The observed false-alarm rates stay close to the prespecified rates, although their confidence intervals are wide because each outer fold contains only 12 or 13 non-RED countries (Figure~\ref{fig:tprk}b). The three levels escalate in time: for the 71 RED countries warned at the three levels ($L = 30$), the Watch alert follows the Advisory alert after a median of 51 days and the Warning alert follows the Watch alert after a median of 30 days, and two levels are reached on the same day for only one of them. The three countries that reached RED after June 2022 (Micronesia, Guatemala and China) were warned at all three levels, 100 to 531 days before their transition. Only one RED country, Kiribati, turned RED within its first 30 days (day 9) and can never be warned in advance, for either minimum lead time.

When the covariates are restricted to those known at the day of the warning, the Advisory level detects as many transitions (80\% for $L = 30$, with 29\% false alarms), and the Watch and Warning levels detect 55\% and 33\% of them with false-alarm rates of 16\% and 10\%. The lead times are longer (236, 178 and 164 days). The performance of the system is therefore not due to the covariate values observed after the day of the warning, although the shortest horizon benefits most from them. Together, these three alert levels provide a flexible warning framework that allows decision-makers to select an appropriate level of intervention according to their operational requirements.
\end{updtextblock}

\begin{figure}[H]
\centering
\begin{subfigure}{\textwidth}\centering
\includegraphics[width=0.95\textwidth]{fig_horizon_scores_pop100k.png}
\caption{\upd{Highest predicted probability of reaching RED within the horizon of each level over the admissible days ($L = 30$ days, full-stage covariates), for the RED and non-RED countries; dashed lines: thresholds selected on all 194 countries.}}
\end{subfigure}
\begin{subfigure}{\textwidth}\centering
\includegraphics[width=0.95\textwidth]{fig_horizon_nested_cv_pop100k.png}
\caption{\new{TPR (left) and FPR (right) on held-out countries in nested cross-validation, with 95\% bootstrap intervals; dotted lines: prespecified false-alarm rates.}}
\end{subfigure}
\caption{\new{Automatic selection and performance of the early warning system.}}
\label{fig:tprk}
\end{figure}

Figure~\ref{fig:examples} illustrates the operation of the proposed warning system using \new{Japan} as an example. \upd{Japan reached RED on day 751 after its first reported case (late January 2022). The Advisory alert is issued on day 549 (early July 2021), when the predicted probability of reaching RED within 90 days exceeds 0.106, the Watch alert on day 600 (late August 2021) and the Warning alert on day 630 (late September 2021), that is, 202, 151 and 121 days before the transition. The three levels are reached about seven weeks and one month apart, as the predicted transition becomes more imminent; the survival curve of Japan falls sharply shortly after the change point (day 621), which the 90-day horizon anticipates first. In practice, the Advisory level signals that the risk has started to rise and calls for closer monitoring and preparedness; the Watch level, reached after a further rise, supports targeted measures such as reinforced testing and vaccination; and the Warning level, the most reliable of the three, marks an imminent transition that justifies stronger interventions.}

\begin{figure}[H]
\centering
\includegraphics[width=0.7\textwidth]{fig9_examples_horizon_pop100k.png}
\caption{Example of early warning system for country \new{Japan. Top: predicted survival curve with the Advisory (blue), Watch (yellow) and Warning (green) alert days and the RED transition (red cross).}\upd{ Bottom: predicted probabilities of reaching RED within 90, 60 and 30 days, $P(t, h)$, with the thresholds of the corresponding levels (dashed lines); the dotted vertical line marks 30 days before the transition.}}
\label{fig:examples}
\end{figure}

"""
region("\\subsection{\\new{Prediction: global risk curves and the early warning system}}", "\\section{Conclusion and discussion}", HEAD + RESU)

# ---------------------------------------------------------------- conclusion
rep("The proposed dynamic risk score captures recent changes in predicted risk, enabling early detection while balancing warning lead time against false alarms.",
    "\\upd{The proposed risk score, the predicted probability of reaching RED within a given horizon, enables early detection while balancing warning lead time against false alarms.}")
rep("The monitoring window and the three early warning points are found automatically from the data",
    "\\upd{The} three early warning points are found automatically from the data")
i = s.index("\\upd{With a window of 7 days,"); j = s.index("}}", i) + 2
s = s[:i] + "\\upd{With horizons of 90, 60 and 30 days, the Advisory, Watch and Warning levels detected 81\\%, 63\\% and 50\\% of the RED transitions at least 30 days in advance, on average 104 to 179 days before the transition, with false-alarm rates (31\\%, 13\\% and 10\\%) close to the prespecified rates; requiring only 15 days of lead time raised the detection rates to 82\\%, 65\\% and 57\\%, and using only the covariates known at the time of the warning still detected 80\\%, 55\\% and 33\\% of the transitions. As illustrated by Japan, the three levels escalate progressively as the transition approaches, giving decision-makers successive opportunities to prepare, reinforce and finally enact interventions well before a country reaches the RED level.}}" + s[j:]

# ---------------------------------------------------------------- supplementary
FOLDS = open(TAB + "tab_folds_horizon_pop100k.tex").read().strip()
SUPP = r"""\begin{newtextblock}
\subsection{Nested cross-validation of the early warning system}\label{sec:nestedcv}
\begin{updtextblock}
Table~\ref{tab:folds} gives the thresholds selected in each outer fold of the nested cross-validation (full-stage covariates, $L = 30$ days) and the detection and false-alarm rates of the three levels on the held-out countries of that fold (outcome observed until 31 December 2022). The thresholds are stable across folds except in fold 3, whose held-out countries include several non-RED countries with a high predicted risk, so that its training countries give lower thresholds and its false-alarm rates are higher (38.5\% for the Watch and Warning levels, 5 of 13 non-RED countries). This illustrates the variability of the false-alarm rate estimated on 12 or 13 non-RED countries; pooled over the five folds, the false-alarm rates are 30.6\%, 12.9\% and 9.7\%.

\begin{table}[H]
\centering
\caption{Thresholds selected in each outer fold and performance on the held-out countries of the fold (full-stage covariates, $L = 30$ days; outcome observed until 31 December 2022).}
\label{tab:folds}
\small
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{cccccccc}
\toprule
 & & \multicolumn{3}{c}{Threshold} & \multicolumn{3}{c}{TPR / FPR (\%)}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Outer fold & RED / non-RED & Advisory & Watch & Warning & Advisory & Watch & Warning\\
\midrule
""" + FOLDS + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\subsection{Computation time}
Table~\ref{tab:time} reports the computation time of the prediction part of the study on a machine with 4 virtual CPUs (Intel Xeon, 2.80 GHz) and 16 GB of memory. Almost all of the time is spent in the leave-one-out computation of the survival curves, and 98\% of each iteration is spent refitting MissForest; the automatic selection of the warning points takes less than half a second because it reuses these curves.

\begin{table}[H]
\centering
\caption{Computation time of the prediction part.}
\label{tab:time}
\small
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{p{7.5cm}p{3.5cm}p{3.8cm}}
\toprule
Part & Per fold & Total\\
\midrule
1. Survival curves, LOOCV with 194 folds & 129.6 $\pm$ 31.9 s (60--239 s)\textsuperscript{a} & 6.99 h\\
\quad of which MissForest (fit on 193 countries, impute the held-out one) & 126.7 s (98\%) & \\
\quad of which Cox fit and prediction & 2.9 s & \\
2. Warning points, $L = 30$ days (nested CV, bootstrap, final rule) & & 0.40 s\\
2. Warning points, $L = 15$ days (nested CV, bootstrap, final rule) & & 0.18 s\\
\bottomrule
\end{tabular}\end{adjustbox}

\vspace{1ex}\footnotesize\raggedright
\textsuperscript{a} Some folds shared the CPUs with other jobs, which explains part of the variation between folds.
\end{table}
\end{updtextblock}
\end{newtextblock}

"""
region("\\begin{newtextblock}\n\\subsection{Nested cross-validation of the early warning system}", "\\end{document}", SUPP)

for bad in ("R(t,k)", "R(t, k)", "k^*", "tab:ewssettings", "fig_tpr_vs_k", "shared window"):
    assert bad not in s, bad
open(P, "w").write(s)
print("ok")
