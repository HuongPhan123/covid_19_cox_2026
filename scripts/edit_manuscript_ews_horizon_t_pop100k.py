"""manuscript_22_12_25: the early warning system uses only the covariates known at the day of the
warning; the full-stage results go to the separate report."""
P = "/home/user/covid_19_cox_2026/manuscript/manuscript_22_12_25.tex"
TAB = "/home/user/covid_19_cox_2026/manuscript/tables/"
s = open(P).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100])
    s = s.replace(old, new)


def region(start, end, new):
    global s
    assert s.count(start) == 1, start
    i = s.index(start); j = s.index(end, i)
    s = s[:i] + new + s[j:]


# ---------------------------------------------------------------- abstract
rep("the Advisory, Watch and Warning levels detected \\upd{81\\%, 63\\% and 50\\%} of the RED transitions at least 30 days in advance, on average \\upd{about six, four and three months} before the transition, with false-alarm rates of \\upd{31\\%, 13\\% and 10\\%}}",
    "\\upd{and using only the covariates known at the day of each warning,} the Advisory, Watch and Warning levels detected \\upd{80\\%, 55\\% and 33\\%} of the RED transitions at least 30 days in advance, on average \\upd{about eight, six and five months} before the transition, with false-alarm rates of \\upd{29\\%, 16\\% and 10\\%}}")

# ---------------------------------------------------------------- methods
rep("""P(t,h) = 1 - \\frac{S(t+h)}{S(t)},
\\label{eq:risk}
\\end{equation}
where $S(t)$ denotes the predicted survival probability at time $t$.""",
    """P(t,h) = 1 - \\frac{S_t(t+h)}{S_t(t)},
\\label{eq:risk}
\\end{equation}
where $S_t(u)$ denotes the survival probability at time $u$ predicted on day $t$, that is, with the covariates known at day $t$ (see below).""")
rep("$P(t,h)$ uses the curve $S$ beyond day $t$, which is the model's prediction for the coming days; the outcome of the country is never used.}",
    "$P(t,h)$ uses the curve $S_t$ beyond day $t$, which is the model's prediction for the coming days; neither the covariates observed after day $t$ nor the outcome of the country are used.}\n\n"
    "\\begin{updtextblock}\n\\paragraph{Covariates known at the day of the warning.}\n"
    "In the piece-wise Cox model, each time-dependent covariate enters every stage through its summary over the whole stage (maximum of the cumulative tests and vaccination, mean of the stringency index, section~\\ref{sec:cox}). A survival curve built from these summaries, such as those of Figure~\\ref{fig:curves}, therefore uses, at day $t$, covariate values that are only observed after $t$. A warning issued on day $t$ can only use what is known on that day. The curve $S_t$ is therefore predicted with summaries computed from the days up to $t$ only: the summary of the current stage is updated every day, and a stage that has not been reached yet takes the last value of the previous one. The fitted model is the same for every $t$; only the covariates used for the prediction change, as they would in prospective use, so that a new curve $S_t$ is predicted every day.\n\\end{updtextblock}")
rep("and $S_i(t)$ its predicted survival curve, read as a step function.",
    "and $S_{i,t}$ its survival curve predicted on day $t$, read as a step function.")
rep("M_{i\\ell} = \\max_{t \\in \\mathcal{A}_i} P_i(t,h_\\ell),", "M_{i\\ell} = \\max_{t \\in \\mathcal{A}_i} P_i(t,h_\\ell), \\quad P_i(t,h) = 1 - \\frac{S_{i,t}(t+h)}{S_{i,t}(t)},")
rep("\\State \\textbf{Input:} LOOCV survival curves $S_i$ up to day $C_i$,",
    "\\State \\textbf{Input:} LOOCV fold models; curves $S_{i,t}$ predicted with the covariates known at day $t$, $t \\le C_i$,")
rep("\\State $M_{i\\ell} \\gets \\max_{t \\in \\mathcal{A}_i} \\left(1 - S_i(t+h_\\ell)/S_i(t)\\right)$",
    "\\State $M_{i\\ell} \\gets \\max_{t \\in \\mathcal{A}_i} \\left(1 - S_{i,t}(t+h_\\ell)/S_{i,t}(t)\\right)$")
region("\\paragraph{Covariates known at the time of the warning.}", "\\end{updtextblock}\n\\end{newtextblock}", "")
s = s.replace("\\end{algorithm}\n\n\\end{updtextblock}\n\\end{newtextblock}", "\\end{algorithm}\n\\end{updtextblock}\n\\end{newtextblock}")

# ---------------------------------------------------------------- results
TABT = open(TAB + "tab_ews_horizon_t_pop100k.tex").read().strip()
RES = r"""\begin{updtextblock}
\paragraph{Performance of the early warning system.}
The warnings are issued from the curves $S_{i,t}$ predicted every day with the covariates known on that day (section~\ref{sec:ewsmethod}), not from the curves of Figure~\ref{fig:curves}. Figure~\ref{fig:tprk}a shows, for each level, the highest predicted probability of reaching RED within its horizon over the admissible days, for the RED and the non-RED countries, with the thresholds selected on all countries. Half of the non-RED countries never exceed a predicted probability of 0.15 of reaching RED within 90 days, whereas half of the RED countries exceed 0.63. The three early warning points are reached when the predicted probability of reaching RED exceeds 0.223 within 90 days (Advisory), 0.357 within 60 days (Watch) and 0.311 within 30 days (Warning). The Warning threshold is lower than the Watch threshold because it applies to a shorter horizon, over which the predicted probabilities are smaller. These thresholds do not depend on the minimum lead time, which only changes the days on which RED countries can be warned. Table~\ref{tab:ews} reports the performance of these levels on held-out countries.

\begin{table}[H]
\centering
\caption{Performance of the early warning system in nested 5-fold cross-validation (covariates known at the day of the warning; held-out countries pooled; 95\% bootstrap confidence intervals in brackets). Outcome observed until 31 December 2022: 132 RED and 62 non-RED countries. Final rule selected on all 194 countries: thresholds 0.223 (Advisory, $h = 90$ days), 0.357 (Watch, $h = 60$ days) and 0.311 (Warning, $h = 30$ days).}
\label{tab:ews}
\small
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llccc}
\toprule
Minimum lead time & Level (horizon, false-alarm rate $\alpha_\ell$) & TPR (\%) & FPR (\%) & ALT (days)\\
\midrule
""" + TABT + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

With a minimum lead time of 30 days, the Advisory level, which prioritizes early detection, detects 80\% of the RED transitions on average 236 days in advance, at the cost of a false-alarm rate of 29\%. The Watch level provides a more balanced trade-off, detecting 55\% of the transitions 178 days in advance with 16\% false alarms. The Warning level prioritizes warning reliability: it raises false alarms for 10\% of the non-RED countries and still detects 33\% of the transitions, 164 days in advance. Reducing the minimum lead time to 15 days increases the detection rates of the three levels to 82\%, 60\% and 39\% with the same false-alarm rates, at the price of shorter lead times (232, 166 and 142 days). The observed false-alarm rates stay close to the prespecified rates, although their confidence intervals are wide because each outer fold contains only 12 or 13 non-RED countries (Figure~\ref{fig:tprk}b). The three levels escalate in time: for the 54 RED countries warned at the three levels ($L = 30$), the Watch alert follows the Advisory alert after a median of 51 days and the Warning alert follows the Watch alert after a median of 30 days, and two levels are reached on the same day for only one of them. The lead times are long: the predicted risk of many countries rises well before their transition, so that the system signals an elevated risk early, but cannot time the transition precisely. The three countries that reached RED after June 2022 (Micronesia, Guatemala and China) were warned at all three levels, 100 to 713 days before their transition. Only one RED country, Kiribati, turned RED within its first 30 days (day 9) and can never be warned in advance, for either minimum lead time. Together, these three alert levels provide a flexible warning framework that allows decision-makers to select an appropriate level of intervention according to their operational requirements.
\end{updtextblock}

\begin{figure}[H]
\centering
\begin{subfigure}{\textwidth}\centering
\includegraphics[width=0.95\textwidth]{fig_scores_horizon_t_pop100k.png}
\caption{\upd{Highest predicted probability of reaching RED within the horizon of each level over the admissible days ($L = 30$ days, covariates known at the day of the warning), for the RED and non-RED countries; dashed lines: thresholds selected on all 194 countries.}}
\end{subfigure}
\begin{subfigure}{\textwidth}\centering
\includegraphics[width=0.8\textwidth]{fig_nested_cv_horizon_t_pop100k.png}
\caption{\new{TPR (left) and FPR (right) on held-out countries in nested cross-validation, with 95\% bootstrap intervals; dotted lines: prespecified false-alarm rates.}}
\end{subfigure}
\caption{\new{Automatic selection and performance of the early warning system.}}
\label{fig:tprk}
\end{figure}

Figure~\ref{fig:examples} illustrates the operation of the proposed warning system using \new{Japan} as an example. \upd{Japan reached RED on day 751 after its first reported case (late January 2022). The Advisory alert is issued on day 178 (late June 2020), when the probability of reaching RED within 90 days predicted with the covariates known on that day exceeds 0.223; the Watch alert follows on day 411 (mid-February 2021) and the Warning alert on day 441 (mid-March 2021), that is, 573, 340 and 310 days before the transition. On these days, before vaccination had started in Japan or while its coverage was still low, the curves predicted from the covariates known at the time decline steeply (Figure~\ref{fig:examples}, top), whereas the curve built with the covariates of the whole follow-up, which include the high vaccination coverage reached later, stays close to one until the second stage. The warnings of Japan are therefore early: they signal a high risk that the later covariate values, in particular the vaccination coverage, lowered, long before the transition at the end of January 2022. In practice, the Advisory level signals that the risk has started to rise and calls for closer monitoring and preparedness; the Watch level, reached after a further rise, supports targeted measures such as reinforced testing and vaccination; and the Warning level, the most reliable of the three, marks an imminent transition that justifies stronger interventions.}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{fig9_examples_horizon_t_pop100k.png}
\caption{Example of early warning system for country \new{Japan.}\upd{ Top: survival curves predicted on the Advisory (blue), Watch (yellow) and Warning (green) alert days with the covariates known on those days, drawn up to the end of the horizon of the level (vertical tick), and the curve predicted with the covariates of the whole follow-up (dashed); red cross: RED transition. Bottom: predicted probabilities of reaching RED within 90, 60 and 30 days, $P(t, h)$, with the thresholds of the corresponding levels (dashed lines); the dotted vertical line marks 30 days before the transition.}}
\label{fig:examples}
\end{figure}

"""
region("\\begin{updtextblock}\n\\paragraph{Performance of the early warning system.}", "\\section{Conclusion and discussion}", RES)

# ---------------------------------------------------------------- conclusion
i = s.index("\\upd{With horizons of 90, 60 and 30 days,"); j = s.index("}}", i) + 2
s = s[:i] + "\\upd{With horizons of 90, 60 and 30 days and only the covariates known at the day of each warning, the Advisory, Watch and Warning levels detected 80\\%, 55\\% and 33\\% of the RED transitions at least 30 days in advance, on average 164 to 236 days before the transition, with false-alarm rates (29\\%, 16\\% and 10\\%) close to the prespecified rates; requiring only 15 days of lead time raised the detection rates to 82\\%, 60\\% and 39\\%. The three levels escalate progressively, giving decision-makers successive opportunities to prepare, reinforce and finally enact interventions well before a country reaches the RED level; the long lead times also show that the system signals an elevated risk early rather than the precise timing of the transition.}}" + s[j:]

# ---------------------------------------------------------------- supplementary
FOLDS = open(TAB + "tab_folds_horizon_t_pop100k.tex").read().strip()
i = s.index("\\label{tab:folds}"); a = s.index("\\midrule\n", i) + len("\\midrule\n"); b = s.index("\\bottomrule", a)
s = s[:a] + FOLDS + "\n" + s[b:]
rep("Table~\\ref{tab:folds} gives the thresholds selected in each outer fold of the nested cross-validation (full-stage covariates, $L = 30$ days)",
    "Table~\\ref{tab:folds} gives the thresholds selected in each outer fold of the nested cross-validation ($L = 30$ days)")
i = s.index("The thresholds are stable across folds except in fold 3,"); j = s.index("\n", i)
s = s[:i] + "The thresholds vary between folds, in particular in fold 3, whose held-out countries include several non-RED countries with a high predicted risk, so that its training countries give lower thresholds and its false-alarm rates are higher (53.8\\%, 46.2\\% and 38.5\\%). This illustrates the variability of the false-alarm rate estimated on 12 or 13 non-RED countries; pooled over the five folds, the false-alarm rates are 29.0\\%, 16.1\\% and 9.7\\%." + s[j:]
rep("\\caption{Thresholds selected in each outer fold and performance on the held-out countries of the fold (full-stage covariates, $L = 30$ days;",
    "\\caption{Thresholds selected in each outer fold and performance on the held-out countries of the fold ($L = 30$ days;")

import json
n = json.load(open(TAB + "ews_numbers_horizon_t_pop100k.json"))
rep("2. Warning points, $L = 30$ days (nested CV, bootstrap, final rule) & & 0.40 s\\\\",
    f"2. Warning points, $L = 30$ days (curves $S_{{i,t}}$, nested CV, bootstrap, final rule) & & {n['select_time_L30']:.2f} s\\\\")
rep("2. Warning points, $L = 15$ days (nested CV, bootstrap, final rule) & & 0.18 s\\\\",
    f"2. Warning points, $L = 15$ days (curves $S_{{i,t}}$, nested CV, bootstrap, final rule) & & {n['select_time_L15']:.2f} s\\\\")
rep("the automatic selection of the warning points takes less than half a second because it reuses these curves.",
    "the automatic selection of the warning points takes less than a second because it reuses the fold models.")

for bad in ("full-stage", "Full-stage", "fig_horizon_scores_pop100k", "fig9_examples_horizon_pop100k", "0.106"):
    assert bad not in s, bad
open(P, "w").write(s)
print("ok", n["select_time_L30"], n["select_time_L15"])
