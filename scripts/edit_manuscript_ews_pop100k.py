import re, sys
P = "/home/user/covid_19_cox_2026/manuscript/manuscript_22_12_25.tex"
s = open(P).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:80])
    s = s.replace(old, new)


def rep_par(start, new):
    """Replace the paragraph (up to the next blank line) that starts with `start`."""
    global s
    i = s.index(start)
    assert s.count(start) == 1, start
    j = s.index("\n\n", i)
    s = s[:i] + new + s[j:]


# ---------------------------------------------------------------- header
rep("% \\ewpending{...} marks parts of the early warning section not yet re-run on the new data (hidden in the clean version).\n", "")
rep("and the regression analysis is re-run.} {\\color{pendtext}Orange boxes mark the early warning results, which have not yet been re-run on the new data.}",
    "and the regression analysis and the early warning system are re-run.}")

# ---------------------------------------------------------------- abstract
rep("which were predicted by leave-one-out cross-validation with a C-index of 0.81}",
    "which were predicted by leave-one-out cross-validation with a C-index of \\upd{0.83}}")
rep("The monitoring window (29 days)", "The monitoring window (\\upd{7} days)")
rep("the Advisory, Watch and Warning levels detected 60\\%, 51\\% and 41\\% of the RED transitions at least 30 days in advance, on average about five months before the transition, with false-alarm rates of 32\\%, 16\\% and 10\\%}",
    "the Advisory, Watch and Warning levels detected \\upd{57\\%, 36\\% and 31\\%} of the RED transitions at least 30 days in advance, on average about \\upd{four} months before the transition, with false-alarm rates of \\upd{31\\%, 13\\% and 10\\%}. \\upd{Defining the three levels instead by the predicted probability of reaching RED within 90, 60 and 30 days raised the detection rates to 81\\%, 63\\% and 50\\% at the same false-alarm rates}}")

# ---------------------------------------------------------------- methods: outcome labels
rep_par("The survival curves use covariates up to the end of the study period (30 June 2022)",
        "The survival curves use covariates up to the end of the study period (30 June 2022), at which date \\upd{65} countries were censored. \\upd{Three} of them reached RED in the following months: \\upd{Micronesia, Guatemala and China}, between July and December 2022; no country reached RED after December 2022. Their predicted risk scores are among the highest of the censored countries. Counting a warning for these countries as a false alarm would penalize warnings that were in fact correct, and would raise the alert thresholds accordingly. For the selection and the evaluation of the early warning points, the outcome label is therefore read from the data extended to 31 December 2022, while the survival curves are left unchanged. These \\upd{three} countries are treated as RED countries ($\\delta_i = 1$) with their observed RED day $D_i$, but a warning can only be raised from their survival curve, that is, up to their censoring day $C_i$ (30 June 2022), and must still be issued at least $L$ days before $D_i$. For all other countries, $C_i = D_i$. With these labels, the evaluation comprises \\upd{$n_1 = 132$} RED and $n_0 = 62$ non-RED countries. Only the outcome after the end of the study period is used in this way, never the covariates: a warning issued on day $t$ is judged by what happened after $t$, as it would be in prospective use. The regression results of section~\\ref{sec:reg} and the survival curves are not affected by this labelling.")

rep("The final rule reported for practical use is obtained by applying the same selection to all 230 countries.",
    "The final rule reported for practical use is obtained by applying the same selection to all \\upd{194} countries.")

ALT = r"""
\begin{updtextblock}
\paragraph{Alternative definitions of the alert levels.}
Two variants of the procedure were evaluated in the same way (same false-alarm rates, thresholds $T_\ell$ set by the same order statistic, same nested cross-validation).
\begin{enumerate}
\item \emph{One window per level.} Instead of one window shared by the three levels, each level has its own window, chosen with the same tolerance rule on its own detection rate,
\begin{equation}
k_\ell^* = \min\left\{ k \in \mathcal{K} : \mathrm{TPR}_\ell(k) \ge \max_{k' \in \mathcal{K}} \mathrm{TPR}_\ell(k') - \varepsilon \right\},
\end{equation}
and level $\ell$ is reached when $R_i(t, k_\ell^*) > T_\ell(k_\ell^*)$.
\item \emph{Prediction horizon per level.} Instead of the past increase of the risk, each level monitors the predicted probability of reaching RED within a fixed horizon $h_\ell$, given that the country has not reached it at day $t$,
\begin{equation}
P_i(t, h) = 1 - \frac{S_i(t+h)}{S_i(t)},
\label{eq:horizon}
\end{equation}
with $h = 90$ days for the Advisory level, $h = 60$ days for the Watch level and $h = 30$ days for the Warning level, so that the levels are ordered by the imminence of the predicted transition and no window has to be selected. The score $M_i$ of a country is then $\max_{t \in \mathcal{A}_i} P_i(t, h_\ell)$ and the threshold is set as above. $P_i(t, h)$ uses the curve $S_i$ beyond $t$, which is the model's prediction for the coming days; the outcome of the country is never used.
\end{enumerate}
In the piece-wise Cox model, each time-dependent covariate enters every stage through its summary over the whole stage (maximum of the cumulative tests and vaccination, mean of the stringency index, section~\ref{sec:cox}). A survival curve built from these summaries therefore uses, at day $t$, covariate values that are only observed after $t$. All definitions were thus also evaluated with \emph{covariates known at day $t$}: at each day $t$, the summaries are computed from the days up to $t$ only (the summary of the current stage is updated every day, and a stage that has not been reached yet takes the last value of the previous one), and $R_i(t,k)$ and $P_i(t,h)$ are computed from the curve predicted with these summaries. The fitted model is the same; only the covariates used for the prediction at day $t$ change, as they would in prospective use.
\end{updtextblock}
"""
rep("\\State $(k^*, T^*) \\gets$ \\Call{SelectRule}{$M$, all countries} \\Comment{final rule}\n\\end{algorithmic}\n\\end{algorithm}\n",
    "\\State $(k^*, T^*) \\gets$ \\Call{SelectRule}{$M$, all countries} \\Comment{final rule}\n\\end{algorithmic}\n\\end{algorithm}\n" + ALT)

# ---------------------------------------------------------------- section 4.2
i = s.index("\\ewpending{The results of this section (survival curves")
j = s.index("\n", i)
s = s[:i] + s[j + 1:]
rep("refitted in every iteration on the 229 training countries only", "refitted in every iteration on the \\upd{193} training countries only")
rep("\\includegraphics[width=0.8\\textwidth]{fig7_curves.png}\n\\caption{Predicted survival curves for countries.}",
    "\\includegraphics[width=0.8\\textwidth]{fig7_curves_pop100k.png}\n\\caption{Predicted survival curves for countries\\upd{ (leave-one-out cross-validation, 194 countries; outcome at 30 June 2022)}.}")
rep("as reflected by a C-index of 0.81 \\new{(0.813)}", "as reflected by a C-index of \\upd{0.83 (0.832)}")

i = s.index("\\paragraph{Performance of the early warning system.}")
j = s.index("\\begin{figure}[H]\n\\centering\n\\begin{subfigure}", i)
TABEWS = open("/home/user/covid_19_cox_2026/manuscript/tables/tab_ews_pop100k.tex").read().strip()
TABSET = open("/home/user/covid_19_cox_2026/manuscript/tables/tab_ews_settings_pop100k.tex").read().strip()
PERF = r"""\paragraph{Performance of the early warning system.}
\begin{updtextblock}
Figure~\ref{fig:tprk}a shows the detection rate of each level as a function of the window $k$ when the thresholds are set on all countries. The curves are flat: the mean detection rate varies only between 0.38 and 0.41 for windows from 7 to 150 days, and the tolerance rule retains the shortest window, $k^* = 7$ days for $L = 30$ ($k^* = 8$ days for $L = 15$). The final rule therefore monitors the increase of the predicted risk over the previous week, and the three early warning points are reached when this increase exceeds 0.025 (Advisory), 0.049 (Watch) and 0.056 (Warning). Table~\ref{tab:ews} reports the performance of these levels on held-out countries.

\begin{table}[H]
\centering
\caption{Performance of the early warning system in nested 5-fold cross-validation (held-out countries pooled; 95\% bootstrap confidence intervals in brackets). Outcome observed until 31 December 2022: 132 RED and 62 non-RED countries. Final rule selected on all 194 countries: $k^* = 7$ days, thresholds 0.025 (Advisory), 0.049 (Watch) and 0.056 (Warning) for $L = 30$; $k^* = 8$ days, thresholds 0.035, 0.066 and 0.077 for $L = 15$.}
\label{tab:ews}
\small
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llccc}
\toprule
Minimum lead time & Level (false-alarm rate $\alpha_\ell$) & TPR (\%) & FPR (\%) & ALT (days)\\
\midrule
""" + TABEWS + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

With a minimum lead time of 30 days, the Advisory level, which prioritizes early detection, detects 57\% of the RED transitions on average 139 days in advance, at the cost of a false-alarm rate of 31\%. The Watch level detects 36\% of the transitions 123 days in advance with 13\% false alarms, and the Warning level, which prioritizes warning reliability, raises false alarms for 10\% of the non-RED countries and still detects 31\% of the transitions, 119 days in advance. Reducing the minimum lead time to 15 days increases the detection rates of the three levels to 64\%, 45\% and 40\% with similar false-alarm rates (29\%, 11\% and 10\%), at the price of shorter lead times (126, 98 and 96 days). The observed false-alarm rates stay close to the prespecified rates, although their confidence intervals are wide because each outer fold contains only 12 or 13 non-RED countries (Figure~\ref{fig:tprk}b). The three countries that reached RED after June 2022 (Micronesia, Guatemala and China) were warned at all three levels, 91 to 441 days before their transition. Only one RED country, Kiribati, turned RED within its first 30 days (day 9) and can never be warned in advance, for either minimum lead time; of the five other such countries of the previous analysis, four (Andorra, Cook Islands, Niue and San Marino) are excluded as territories with fewer than 100,000 inhabitants, and the RED date of the fifth (Estonia) was corrected.

Compared with the previous analysis of 230 countries and territories ($k^* = 29$ days; detection rates of 60\%, 51\% and 41\% for $L = 30$), the detection rates of the Watch and Warning levels are lower. With a one-week window, the Watch and Warning thresholds are close (0.049 and 0.056), and a sharp increase of the predicted risk usually exceeds both on the same day: among the RED countries detected at the three levels, the Watch and Warning alerts are issued on the same day for 73\% of them ($L = 30$), so that the three levels add little to each other.

\paragraph{Alternative definitions of the alert levels.}
Table~\ref{tab:ewssettings} compares the shared window with the two alternatives of section~\ref{sec:ewsmethod}, with full-stage covariates (as in the survival curves of Figure~\ref{fig:curves}) and with covariates known at day $t$. Choosing a window per level changes little: the Advisory level keeps the one-week window, and the Watch and Warning levels, with windows of 50 and 36 days, detect 35\% and 33\% of the transitions ($L = 30$), against 36\% and 31\% with the shared window. The prediction horizons give the largest improvement: at the same false-alarm rates, the Advisory (90 days), Watch (60 days) and Warning (30 days) levels detect 81\%, 63\% and 50\% of the transitions ($L = 30$; 82\%, 65\% and 57\% for $L = 15$), that is 19 to 27 percentage points more than the shared window, and the confidence intervals of the two definitions do not overlap for any of the three levels (Figure~\ref{fig:tprk}b). The horizon levels are also better separated in time: the median gaps between the Advisory and Watch alerts and between the Watch and Warning alerts are 51 and 30 days, and the alerts of two levels fall on the same day for only 1\% of the countries. With covariates known at day $t$, the horizon levels still detect 80\%, 55\% and 33\% of the transitions ($L = 30$), with longer lead times (236, 178 and 164 days), whereas the shared window detects 65\%, 38\% and 26\%. The gain of the horizon definition is therefore not due to the covariate values observed after day $t$.

\begin{table}[H]
\centering
\caption{Nested 5-fold cross-validation of the three definitions of the alert levels (held-out countries pooled; outcome observed until 31 December 2022). Window or horizon: final rule selected on all 194 countries. TPR, FPR and ALT are given for the Advisory / Watch / Warning levels (false-alarm rates 30\%, 15\% and 10\%).}
\label{tab:ewssettings}
\small
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{clllccc}
\toprule
$L$ & Definition & Covariates & Window $k$ / horizon $h$ (days) & TPR (\%) & FPR (\%) & ALT (days)\\
\midrule
""" + TABSET + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}
\end{updtextblock}

"""
s = s[:i] + PERF + s[j:]
# the old performance block was inside a newtextblock opened before the paragraph; keep it balanced
rep("\\begin{newtextblock}\n\n\\paragraph{Performance of the early warning system.}", "\\paragraph{Performance of the early warning system.}")

rep("\\includegraphics[width=0.95\\textwidth]{fig_tpr_vs_k.png}\n\\caption{\\new{Detection rate (TPR) of each level against the window $k$, thresholds set on all 230 countries.}}",
    "\\includegraphics[width=0.95\\textwidth]{fig_tpr_vs_k_pop100k.png}\n\\caption{\\new{Detection rate (TPR) of each level against the window $k$, thresholds set on all \\upd{194} countries.}}")
rep("\\includegraphics[width=0.95\\textwidth]{fig_nested_cv_performance.png}\n\\caption{\\new{TPR (left) and FPR (right) on held-out countries in nested cross-validation, with 95\\% bootstrap intervals; dotted lines: prespecified false-alarm rates.}}",
    "\\includegraphics[width=0.95\\textwidth]{fig_nested_cv_performance_pop100k.png}\n\\caption{\\new{TPR (left) and FPR (right) on held-out countries in nested cross-validation, with 95\\% bootstrap intervals; dotted lines: prespecified false-alarm rates.}\\upd{ Top: $L = 30$ days; bottom: $L = 15$ days. Definitions of the levels: 1, shared window; 2, one window per level; 3, prediction horizons of 90, 60 and 30 days; with full-stage covariates or with covariates known at day $t$ (no look-ahead).}}")

rep_par("Figure~\\ref{fig:examples} illustrates the operation of the proposed warning system using \\new{Japan} as an example.",
        "Figure~\\ref{fig:examples} illustrates the operation of the proposed warning system using \\new{Japan} as an example. \\upd{Japan reached RED on day 751 after its first reported case (late January 2022). Its predicted survival curve declines slowly during the first stage of the pandemic and falls sharply after the change point (day 621). With the shared one-week window, the three alerts are issued on the same day, day 639 (early October 2021), 112 days before the transition, when the weekly increase of the predicted risk exceeds the three thresholds at once. With the prediction horizons, the Advisory alert is issued on day 549 (early July 2021), when the predicted probability of reaching RED within 90 days exceeds 0.106, the Watch alert on day 600 (late August 2021) and the Warning alert on day 630 (late September 2021), that is, 202, 151 and 121 days before the transition. In practice, the Advisory level signals that the risk has started to rise and calls for closer monitoring and preparedness; the Watch level, reached after a further rise, supports targeted measures such as reinforced testing and vaccination; and the Warning level, the most reliable of the three, marks an imminent transition that justifies stronger interventions. The horizon definition gives these three steps in succession, whereas with the shared window they coincide for Japan.}")
rep("\\includegraphics[width=0.7\\textwidth]{fig9_examples.png}\n\\caption{Example of early warning system for country \\new{Japan. Top: predicted survival curve with the Advisory (blue), Watch (yellow) and Warning (green) alert days and the RED transition (red cross). Bottom: risk score $R(t, 29)$ with the three thresholds (dashed lines); the dotted vertical line marks 30 days before the transition.}}",
    "\\includegraphics[width=0.7\\textwidth]{fig9_examples_pop100k.png}\n\\caption{Example of early warning system for country \\new{Japan. Top: predicted survival curve with the Advisory (blue), Watch (yellow) and Warning (green) alert days and the RED transition (red cross)}\\upd{; circles: shared window (definition 1), squares: prediction horizons (definition 3). Middle: risk score $R(t, 7)$ with the three thresholds (dashed lines). Bottom: predicted probabilities of reaching RED within 90, 60 and 30 days, $P(t, h)$, with the thresholds of the corresponding levels. The dotted vertical line marks 30 days before the transition.}}")

# ---------------------------------------------------------------- conclusion
rep("With a window of 29 days, the Advisory, Watch and Warning levels detected 60\\%, 51\\% and 41\\% of the RED transitions at least 30 days in advance, on average 145 to 156 days before the transition, with false-alarm rates (32\\%, 16\\% and 10\\%) close to the prespecified rates; requiring only 15 days of lead time raised the detection rates to 65\\%, 54\\% and 46\\%. As illustrated by Japan, the three levels escalate progressively as the predicted risk accelerates, giving decision-makers successive opportunities to prepare, reinforce and finally enact interventions well before a country reaches the RED level.}",
    "\\upd{With a window of 7 days, the Advisory, Watch and Warning levels detected 57\\%, 36\\% and 31\\% of the RED transitions at least 30 days in advance, on average 119 to 139 days before the transition, with false-alarm rates (31\\%, 13\\% and 10\\%) close to the prespecified rates; requiring only 15 days of lead time raised the detection rates to 64\\%, 45\\% and 40\\%. Defining the levels by the predicted probability of reaching RED within 90, 60 and 30 days detected 81\\%, 63\\% and 50\\% of the transitions at the same false-alarm rates, and 80\\%, 55\\% and 33\\% when only the covariates known at the time of the warning are used. As illustrated by Japan, with this definition the three levels escalate progressively as the transition approaches, giving decision-makers successive opportunities to prepare, reinforce and finally enact interventions well before a country reaches the RED level.}}")

# ---------------------------------------------------------------- supplementary
rep("MissForest is trained on the 229 training countries", "MissForest is trained on the \\upd{193} training countries")
rep("With this in-fold imputation, the LOOCV C-index was 0.813 and the Brier score at the end of follow-up was 0.364.",
    "With this in-fold imputation, the LOOCV C-index was \\upd{0.832} and the Brier score at the end of follow-up was \\upd{0.360}.")

i = s.index("\\subsection{Nested cross-validation of the early warning system}\\label{sec:nestedcv}")
j = s.index("\\begin{table}[H]", i)
FOLDS = open("/home/user/covid_19_cox_2026/manuscript/tables/tab_folds_pop100k.tex").read().strip()
s = s[:i] + r"""\subsection{Nested cross-validation of the early warning system}\label{sec:nestedcv}
\begin{updtextblock}
Table~\ref{tab:folds} gives the window $k$ selected in each outer fold of the nested cross-validation (shared window, full-stage covariates) and the detection and false-alarm rates of the Warning level on the held-out countries of that fold (outcome observed until 31 December 2022). The selected window varies between folds (from 8 to 50 days with $L = 30$, 7 or 8 days with $L = 15$) because the detection rate is almost flat in $k$ (Figure~\ref{fig:tprk}a). The false-alarm rate of the Warning level is 0\% in three folds and 38.5\% (5 of 13 non-RED countries) in fold 3, which illustrates the variability of the false-alarm rate on 12 or 13 non-RED countries; pooled over the five folds it is 9.7\%.
\end{updtextblock}

""" + s[j:]
i = s.index("\\label{tab:folds}")
s = s.replace("\\caption{Window selected in each outer fold and Warning level on the held-out countries of the fold (46 countries per fold: 33--34 RED, 12--13 non-RED; outcome observed until 31 December 2022).}",
              "\\caption{Window selected in each outer fold and Warning level on the held-out countries of the fold (\\upd{38--39 countries per fold: 26--27 RED, 12--13 non-RED}; outcome observed until 31 December 2022).}")
i = s.index("\\label{tab:folds}"); a = s.index("\\midrule\n", i) + len("\\midrule\n"); b = s.index("\\bottomrule", a)
s = s[:a] + FOLDS + "\n" + s[b:]

i = s.index("\\subsection{Computation time}")
j = s.index("\\end{table}", i) + len("\\end{table}")
s = s[:i] + r"""\subsection{Computation time}
\begin{updtextblock}
Table~\ref{tab:time} reports the computation time of the prediction part of the study on a machine with 4 virtual CPUs (Intel Xeon, 2.80 GHz) and 16 GB of memory. Almost all of the time is spent in the leave-one-out computation of the survival curves, and 98\% of each iteration is spent refitting MissForest; the automatic selection of the warning points takes about 10 seconds for each minimum lead time, most of it for the 2000 bootstrap resamples, because it reuses these curves.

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
2. Warning points, shared window, $L = 30$ days (nested CV, bootstrap, final rule) & about 0.19 s per outer fold & 9.7 s\\
2. Warning points, shared window, $L = 15$ days (nested CV, bootstrap, final rule) & about 0.17 s per outer fold & 9.1 s\\
\bottomrule
\end{tabular}\end{adjustbox}

\vspace{1ex}\footnotesize\raggedright
\textsuperscript{a} Some folds shared the CPUs with other jobs, which explains part of the variation between folds.
\end{table}
\end{updtextblock}""" + s[j:]

assert "ewpending{" not in s.replace("\\newcommand{\\ewpending}", ""), "ewpending left"
open(P, "w").write(s)
print("ok")
