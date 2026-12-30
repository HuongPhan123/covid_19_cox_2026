"""Split section 2 (Covid-19 dataset) of manuscript_22_12_25.tex into six subsections."""
P = "/home/user/covid_19_cox_2026/manuscript/manuscript_22_12_25.tex"
s = open(P).read()
head = "\\section{\\new{Covid-19 dataset}}\\label{sec:data}\n"
i = s.index(head) + len(head); j = s.index("\\FloatBarrier\n\\section{\\new{Methodology}}", i)
old = s[i:j]


def take(start, end, incl_end=True):
    a = old.index(start); b = old.index(end, a) + (len(end) if incl_end else 0)
    assert old.count(start) == 1
    return old[a:b]


p_agg = take("The dataset was mainly aggregated", "definition of the time-to-event data.}")
fig_src = take("\\begin{figure}[!tbp]\n\\centering\n\\begin{adjustbox}", "\\label{fig:sources}\n\\end{figure}")
p_tte = take("The COVID-19 dataset was then arranged", "of the supplementary.")
p_end = take("Although the collected data extend to June 2024", "were excluded.")
p_jhu = take("Two further steps were taken to make the RED dates reliable.", "(April 2021).")
p_pop = take("Second, countries and territories with fewer than 100,000", "of 908 days.")
fig_sp = take("\\begin{figure}[!tbp]\n\\centering\n\\includegraphics[width=0.7\\textwidth]{study_period_diagnostics_pop100k.png}", "\\label{fig:studyperiod}\n\\end{figure}")
p_comb = take("Combining four large datasets from different sources", "of the supplementary.\n\n\\begin{figure}[H]", False)
fig_map = take("\\begin{figure}[H]\n\\centering\n\\includegraphics[width=0.95\\textwidth]{fig2_map_pop100k.png}", "\\label{fig:map}\n\\end{figure}")
p_map = take("Figure~\\ref{fig:map} shows the geographical map", "(January 2020 to June 2022)}.")

# split the "Combining..." paragraph into its reliability and missingness parts
k = p_comb.index("The second key challenge is the data missingness.")
rel_part = p_comb[:k].strip()
mis_part = p_comb[k:].strip()
rel_part = rel_part.replace("Combining four large datasets from different sources into one survival dataset posed many challenges, two keys of which were data reliability and data missing. Firstly, we aim",
                            "Combining four large datasets from different sources into one survival dataset posed many challenges, two keys of which were data reliability and data missing. \\upd{For the reliability,} we aim")
assert "\\upd{For the reliability,}" in rel_part
mis_part = mis_part.replace("The second key challenge is the data missingness.", "\\upd{The second key challenge is the data missingness.}")

p_jhu = p_jhu.replace("Two further steps were taken to make the RED dates reliable. First, the RED date of every country",
                      "To make the RED dates reliable, the RED date of every country")
p_end = p_end.replace(", and the two territories whose first case was reported after it (Pitcairn and Saint Helena) were excluded.",
                      ", and the territories whose first case was reported after it were excluded \\upd{(section~\\ref{sec:filters})}.")
assert "sec:filters" in p_end

T = lambda t: f"\\subsection{{\\upd{{{t}}}}}"
new = "\n".join([
    T("Data aggregation") + "\\label{sec:aggregation}",
    p_agg, "", fig_src, "",
    T("Time-to-event definition") + "\\label{sec:tte}",
    p_tte, "",
    T("Optimal ending point") + "\\label{sec:endpoint}",
    "\\begin{newtextblock}", p_end, "\\end{newtextblock}", "", fig_sp, "",
    T("Data reliability") + "\\label{sec:reliability}",
    rel_part, "",
    "\\begin{updtextblock}", p_jhu, "\\end{updtextblock}", "",
    T("Observation filters") + "\\label{sec:filters}",
    "\\begin{updtextblock}",
    "Starting from the 232 countries and territories with a reported first case, two filters were applied. First, the two territories whose first case was reported after the end of the study period (Pitcairn and Saint Helena) were excluded, leaving 230 countries and territories.",
    "",
    p_pop, "\\end{updtextblock}", "", fig_map, "", p_map, "",
    T("Missing value imputation") + "\\label{sec:imputationmain}",
    mis_part, "", ""])
s = s[:i] + new + s[j:]
open(P, "w").write(s)
print("ok")
