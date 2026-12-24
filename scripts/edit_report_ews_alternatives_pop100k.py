P = "/home/user/covid_19_cox_2026/manuscript/early_warning_alternative_settings_22_12_25.tex"
TAB = "/home/user/covid_19_cox_2026/manuscript/tables/"
s = open(P).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)


rep("""The manuscript (\\texttt{manuscript\\_22\\_12\\_25.tex}) defines the three alert levels by prediction horizons: the Advisory, Watch and Warning levels monitor the predicted probability of reaching RED within 90, 60 and 30 days, $P(t,h) = 1 - S(t+h)/S(t)$. This report gathers the results of the other definitions that were evaluated on the same 194 countries and are not included in the paper:""",
    """The manuscript (\\texttt{manuscript\\_22\\_12\\_25.tex}) defines the three alert levels by prediction horizons: the Advisory, Watch and Warning levels monitor the predicted probability of reaching RED within 90, 60 and 30 days, $P(t,h) = 1 - S_t(t+h)/S_t(t)$, where the curve $S_t$ is predicted on day $t$ with the covariates known on that day. This report gathers the results of the other approaches that were evaluated on the same 194 countries and are not included in the paper: the two definitions based on the past increase of the predicted risk, and all definitions computed with full-stage covariates, including the prediction horizons:""")
rep("\\item \\textbf{Prediction horizons} (the definition of the paper), given for comparison.",
    "\\item \\textbf{Prediction horizons.} The definition of the paper; with covariates known at day $t$ it is given for comparison, with full-stage covariates its results are reported in section~\\ref{sec:fullstage}.")
rep("Each definition is evaluated with \\emph{full-stage covariates} (the stage summaries of the time-dependent covariates over the whole stage, as in the survival curves of the paper) and with \\emph{covariates known at day $t$} (the summaries computed from the days up to $t$ only, as in prospective use).",
    "Each definition is evaluated with \\emph{full-stage covariates} (the stage summaries of the time-dependent covariates over the whole stage, as in the leave-one-out survival curves of Figure~4 of the paper, which use at day $t$ covariate values observed after $t$) and with \\emph{covariates known at day $t$} (the summaries computed from the days up to $t$ only, as in prospective use; the setting of the paper).")
rep("Japan reached RED on day 751 after its first reported case (late January 2022). With the shared one-week window,",
    "Japan reached RED on day 751 after its first reported case (late January 2022). With full-stage covariates and the shared one-week window,")
rep("With the horizons, the Advisory, Watch and Warning alerts are issued on days 549, 600 and 630, that is 202, 151 and 121 days before the transition (Figure~\\ref{fig:japan}).",
    "With full-stage covariates and the horizons, the Advisory, Watch and Warning alerts are issued on days 549, 600 and 630, that is 202, 151 and 121 days before the transition (Figure~\\ref{fig:japan}). With the covariates known at day $t$ (the paper), they are issued much earlier, on days 178, 411 and 441 (573, 340 and 310 days before the transition), because the curves predicted in 2020 and early 2021 do not yet include the high vaccination coverage reached later.")
rep("The horizon definition retained in the paper detects more transitions than either.",
    "The definition of the paper (horizons, covariates known at day $t$) detects 80\\%, 55\\% and 33\\% of the transitions with false-alarm rates of 29\\%, 16\\% and 10\\%: more transitions than the previous analysis at the Advisory and Watch levels, fewer at the Warning level, without using covariate values observed after the warning.")
rep("The version of the manuscript with the shared window as the main definition is kept as \\texttt{manuscript/manuscript\\_22\\_12\\_25\\_shared\\_k.tex}.",
    "The versions of the manuscript with the shared window and with the horizons computed from full-stage covariates as the main definition are kept as \\texttt{manuscript/manuscript\\_22\\_12\\_25\\_shared\\_k.tex} and \\texttt{manuscript/manuscript\\_22\\_12\\_25\\_horizon\\_fullstage.tex}. Scripts of the horizon figures: \\texttt{scripts/manuscript\\_assets\\_ews\\_horizon\\_pop100k.py} (full-stage) and \\texttt{scripts/manuscript\\_assets\\_ews\\_horizon\\_t\\_pop100k.py} (paper).")

rows = [l for l in open(TAB + "tab_ews_horizon_pop100k.tex").read().splitlines()]
full = []
for l in rows:
    if l.startswith("\\midrule"):
        break
    full.append(l.replace("\\multirow{6}{*}{Full-stage} ", "").split("&", 1)[1].lstrip() if l.startswith("\\multirow{6}") or l.startswith(" &") else l)
full = [l if not l.startswith("\\cmidrule") else "\\midrule" for l in full]
FOLDS = open(TAB + "tab_folds_horizon_pop100k.tex").read().strip()
SEC = r"""\section{Prediction horizons with full-stage covariates}\label{sec:fullstage}
With full-stage covariates, the warnings are computed from the leave-one-out survival curves of the paper (Figure~4 of the paper), $P(t,h) = 1 - S(t+h)/S(t)$. The thresholds selected on all 194 countries are 0.106 (Advisory, $h = 90$ days), 0.170 (Watch, $h = 60$ days) and 0.135 (Warning, $h = 30$ days). The three levels detect 81\%, 63\% and 50\% of the transitions ($L = 30$), on average 179, 129 and 104 days in advance, with false-alarm rates of 31\%, 13\% and 10\% (Table~\ref{tab:fullstage}). For the 71 RED countries warned at the three levels, the Watch alert follows the Advisory alert after a median of 51 days and the Warning alert follows the Watch alert after a median of 30 days. The three countries that reached RED after June 2022 were warned at all three levels, 100 to 531 days before their transition. Compared with the covariates known at day $t$ (the paper: 80\%, 55\% and 33\%), the detection rates are higher at the Watch and Warning levels and the lead times shorter; these curves, however, use at day $t$ covariate values that are only observed after $t$.

\begin{table}[H]
\centering
\caption{Prediction horizons, full-stage covariates: performance in nested 5-fold cross-validation (95\% bootstrap confidence intervals in brackets).}
\label{tab:fullstage}
\small
\begin{tabular}{llccc}
\toprule
Minimum lead time & Level (horizon, false-alarm rate $\alpha_\ell$) & TPR (\%) & FPR (\%) & ALT (days)\\
\midrule
""" + "\n".join(full) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{fig_horizon_scores_pop100k.png}
\caption{Prediction horizons, full-stage covariates: highest predicted probability of reaching RED within the horizon of each level over the admissible days ($L = 30$ days); dashed lines: thresholds selected on all 194 countries.}
\end{figure}

\begin{table}[H]
\centering
\caption{Prediction horizons, full-stage covariates: thresholds selected in each outer fold and performance on the held-out countries of the fold ($L = 30$ days).}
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

\begin{figure}[H]
\centering
\includegraphics[width=0.7\textwidth]{fig9_examples_horizon_pop100k.png}
\caption{Japan, prediction horizons with full-stage covariates. Top: leave-one-out survival curve with the Advisory (blue), Watch (yellow) and Warning (green) alert days and the RED transition (red cross). Bottom: $P(t, h)$ for $h = 90$, 60 and 30 days with the thresholds (dashed lines); the dotted vertical line marks 30 days before the transition.}
\end{figure}

"""
rep("\\section{Separation of the alert levels in time}", SEC + "\\section{Separation of the alert levels in time}")
open(P, "w").write(s)
print("\n".join(full))
