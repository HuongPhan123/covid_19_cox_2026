"""Standalone PDF of the alert lead-time tables (run scripts/alert_lead_times.py first)."""
import os, subprocess
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "early_warning")
OUT = os.path.join(ROOT, "reports", "alert_lead_times")
os.makedirs(OUT, exist_ok=True)

def esc(x):
    s = "" if pd.isna(x) else str(x)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return s

def num(x):
    return "--" if pd.isna(x) else f"{int(x)}"

summ = pd.read_csv(os.path.join(RES, "alert_lead_times_summary.csv"))
lines = []
for L in (30, 15):
    for r in summ[summ.min_lead_L == L].itertuples():
        lines.append(f"{L} & {r.level} & {r.threshold:.3f} & {r.warned}/{r.RED_countries} ({100 * r.warned / r.RED_countries:.1f}\\%) & "
                     f"{r.lead_mean:.0f} & {r.lead_median:.0f} ({r.lead_Q1:.0f}--{r.lead_Q3:.0f}) & {r.lead_min:.0f}--{r.lead_max:.0f}\\\\")
    lines.append("\\midrule")
summary_tex = "\n".join(lines[:-1])

def country_table(L):
    t = pd.read_csv(os.path.join(RES, f"alert_lead_times_L{L}.csv"))
    rows = []
    for i, r in enumerate(t.itertuples(), 1):
        star = "$^{*}$" if r.RED_after_study_end else ""
        rows.append(f"{i} & {esc(r.country)}{star} & {esc(r.continent)} & {r.first_case} & {r.RED_date} & {r.RED_day} & "
                    f"{num(r.Advisory_day)} & {num(r.Advisory_lead_days)} & {num(r.Watch_day)} & {num(r.Watch_lead_days)} & "
                    f"{num(r.Warning_day)} & {num(r.Warning_lead_days)}\\\\")
    return "\n".join(rows)

head = r"""\toprule
 & & & First & RED & RED & \multicolumn{2}{c}{Advisory} & \multicolumn{2}{c}{Watch} & \multicolumn{2}{c}{Warning}\\
\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}
No. & Country & Continent & case & date & day & day & lead & day & lead & day & lead\\
\midrule"""

doc = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[a4paper,margin=1.6cm,landscape]{geometry}
\usepackage{booktabs,longtable}
\begin{document}
\section*{Lead time from each alert level to the RED transition}
Early warning rule selected on all 230 countries (outcome observed until 31 December 2022): monitoring window $k = 29$ days, risk score $R(t,29) = 1 - S(t)/S(t-29)$ from the leave-one-out survival curves, thresholds 0.069 (Advisory, false-alarm rate 30\%), 0.097 (Watch, 15\%) and 0.128 (Warning, 10\%). An alert at a level is the first day on which the risk score exceeds its threshold, at least $L$ days before the RED day. \emph{Day} counts days since the first reported case; \emph{lead} = RED day $-$ alert day (days). ``--'': no alert at that level. $^{*}$ Country censored on 30/06/2022 that reached RED between July and December 2022 (alerts taken from its curve up to 30/06/2022). Because the rule is selected on all countries, the shares warned are slightly higher than the nested cross-validation estimates reported in the paper (Table 2).

\subsection*{Summary (168 RED countries)}
\begin{center}
\begin{tabular}{rlrrrrr}
\toprule
$L$ (days) & Level & Threshold & Countries warned & Mean lead & Median lead (Q1--Q3) & Min--max\\
\midrule
""" + summary_tex + r"""
\bottomrule
\end{tabular}
\end{center}
"""
for L in (30, 15):
    doc += r"""
\clearpage
\subsection*{All RED countries, minimum lead time $L = """ + str(L) + r"""$ days}
{\small\setlength{\tabcolsep}{5pt}
\begin{longtable}{rllllrrrrrrr}
""" + head + r"""
\endfirsthead
""" + head + r"""
\endhead
\bottomrule
\endfoot
""" + country_table(L) + r"""
\end{longtable}}
"""
doc += r"\end{document}" + "\n"
open(os.path.join(OUT, "alert_lead_times.tex"), "w").write(doc)
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "alert_lead_times.tex"], cwd=OUT,
                   stdout=subprocess.DEVNULL)
for ext in ("aux", "log"):
    p = os.path.join(OUT, f"alert_lead_times.{ext}")
    if os.path.exists(p): os.remove(p)
print("written", os.path.join(OUT, "alert_lead_times.pdf"))
