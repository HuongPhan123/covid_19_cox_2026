"""
Tables and figures of the main analysis (results/main_analysis/pop100k) and comparison with
the analysis of the manuscript (230 countries, original imputation, cutting point 561).

    python scripts/main_analysis_assets.py
"""
import json
import os
import sys
import warnings

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "scripts"))
warnings.filterwarnings("ignore")

from src.imputation import apply_corrections  # noqa: E402
from src.study_period import plot_calendar_diagnostics, candidate_table  # noqa: E402
import run_main_analysis as R  # noqa: E402

NEW = os.path.join(ROOT, "results", "main_analysis", "pop100k")
MIN_POP = 100_000
NAMES = {"classification_HIGH-INCOME": "classif. HIGH-INCOME",
         "classification_LOW-INCOME": "classif. LOW-INCOME",
         "classification_LOWER-MIDDLE INCOME": "classif. LOWER-MIDDLE INCOME",
         "people_fully_vaccinated_per_hundred::strata_1": "people vaccinated::strata 1",
         "people_fully_vaccinated_per_hundred::strata_2": "people vaccinated::strata 2",
         "stringency_index::strata_1": "stringency index::strata 1",
         "stringency_index::strata_2": "stringency index::strata 2",
         "total_tests_per_thousand::strata_1": "total tests::strata 1",
         "total_tests_per_thousand::strata_2": "total tests::strata 2"}


def label(c):
    return NAMES.get(c, c.replace("_", " "))


# ------------------------------------------------ manuscript model (reference)
tdp = pd.read_csv(os.path.join(ROOT, "data", "time-dependent-variables-MissForest.csv"),
                  usecols=R.TDP_COLS)
idp = pd.read_csv(os.path.join(ROOT, "data", "time-independent-variables-MissForest.csv")).drop(
    columns=["location", "Overall_score"])
tdp, idp = R.truncate_study_period(tdp, idp, R.END_DATE)
tdp, idp = R.prepare(tdp, idp)
m_old, _ = R.fitting_model(tdp, idp, R.AGG, [561], 0.0, 0.51, tdp_effect=True, normalized=True)
old = m_old.summary

new = pd.read_csv(os.path.join(NEW, "cox_summary.csv"), index_col=0)
res = json.load(open(os.path.join(NEW, "result.json")))


def fmt_p(p):
    return "< 0.005" if p < 0.005 else f"{p:.2f}"


comp = pd.DataFrame({
    "covariate": [label(c) for c in new.index],
    "HR manuscript (230, cut 561)": [f"{old.loc[c, 'exp(coef)']:.2f} ({old.loc[c, 'exp(coef) lower 95%']:.2f}-{old.loc[c, 'exp(coef) upper 95%']:.2f})" for c in new.index],
    "p manuscript": [fmt_p(old.loc[c, "p"]) for c in new.index],
    f"HR new ({res['countries']}, cut {res['cutting_points'][0]})": [f"{new.loc[c, 'exp(coef)']:.2f} ({new.loc[c, 'exp(coef) lower 95%']:.2f}-{new.loc[c, 'exp(coef) upper 95%']:.2f})" for c in new.index],
    "p new": [fmt_p(new.loc[c, "p"]) for c in new.index],
    "significant manuscript": (old.loc[new.index, "p"] < 0.05).to_numpy(),
    "significant new": (new["p"] < 0.05).to_numpy(),
})
comp.to_csv(os.path.join(NEW, "comparison_with_manuscript.csv"), index=False)

# LaTeX rows in the format of Table tab:cox
rows = []
for c in new.index:
    r = new.loc[c]
    p = r["p"]
    rows.append(f"{label(c)} & {r['coef']:.2f} & {r['exp(coef)']:.2f} & {r['se(coef)']:.2f} & "
                f"{r['coef lower 95%']:.2f} & {r['coef upper 95%']:.2f} & "
                f"{r['exp(coef) lower 95%']:.2f} & {r['exp(coef) upper 95%']:.2f} & {r['z']:.2f} & "
                f"{'$<$ 0.005' if p < 0.005 else f'{p:.2f}'} & {r['-log2(p)']:.2f}\\\\")
open(os.path.join(NEW, "table_cox_rows.tex"), "w").write("\n".join(rows) + "\n")

# ------------------------------------------------ study period with the new data set
owid = pd.read_csv(os.path.join(ROOT, "data", "owid.csv"))
owid = apply_corrections(owid, os.path.join(ROOT, "data", "owid_corrections.csv"))
pop = owid.groupby("iso_code")["population"].first()
owid = owid[owid["iso_code"].isin(pop[pop >= MIN_POP].index)]
cands = ["2022-03-31", "2022-06-30", "2022-12-31"]
candidate_table(owid, cands + [pd.to_datetime(owid["date"]).max().strftime("%Y-%m-%d")]).to_csv(
    os.path.join(NEW, "study_period_candidates.csv"))
plot_calendar_diagnostics(owid, cands, "2022-06-30",
                          save_path=os.path.join(NEW, "study_period_diagnostics.png"), cumulative=True)
pd.set_option("display.width", 220)
print(comp.to_string(index=False))
print(pd.read_csv(os.path.join(NEW, "study_period_candidates.csv")).to_string())
