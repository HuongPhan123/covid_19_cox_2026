"""
Corrections of three reporting errors that set a wrong RED day (see results/data_check).

  EST  Estonia: the WHO week ending 29/03/2020 holds 5,570 cases (JHU: 353), a one-week error
       (the following weeks are back to 40-45 cases per million). That week is replaced by the
       JHU 7-day mean and the series continues with the OWID data: first RED day 06/12/2020.
  BWA  Botswana: the week ending 21/02/2021 holds 181 cases and the next one 5,344 (a reporting
       backlog). Both weeks are replaced by their mean (162 per million): first RED day
       25/04/2021 in the OWID data.
  FRO  Faroe Islands: no WHO case data in 2020, so the OWID series misses the March 2020 cluster.
       The new cases per million are taken from JHU (7-day mean) until RED: 22/03/2020.

For EST and BWA the rows after the old RED day come from the full OWID panel (new cases,
tests, vaccination, stringency); the time-independent columns are copied from the country's
own rows. Covariates missing in these rows are left missing and imputed by MissForest like
any other gap. Output: data/owid_corrections.csv, read by src.imputation.load_stage1.

    python -I scripts/build_data_corrections.py <download dir>
    (owid_full.csv = owid/covid-19-data public/data/owid-covid-data.csv,
     jhu.csv = CSSE time_series_covid19_confirmed_global.csv)
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DL = sys.argv[1]
THR = 250
COLS = ["new_cases_smoothed_per_million", "total_tests_per_thousand",
        "people_fully_vaccinated_per_hundred", "stringency_index"]

proj = pd.read_csv(os.path.join(ROOT, "data", "owid.csv"))
full = pd.read_csv(os.path.join(DL, "owid_full.csv"), usecols=["iso_code", "date"] + COLS)
full = full[full["iso_code"].isin(["EST", "BWA", "FRO"])]
jhu = pd.read_csv(os.path.join(DL, "jhu.csv"))


def jhu7(country, province, pop):
    r = jhu[(jhu["Country/Region"] == country)
            & (jhu["Province/State"].fillna("") == province)].iloc[0, 4:]
    cum = r.astype(float).to_numpy()
    daily = np.clip(np.diff(np.concatenate([[0.0], cum])), 0, None)
    m = pd.Series(daily, index=pd.to_datetime(r.index, format="%m/%d/%y")).rolling(7, 1).mean()
    return m / pop * 1e6


def extend(iso, start, fix):
    """Project rows before ``start`` + full-OWID rows from ``start`` to the new RED day."""
    own = proj[proj["iso_code"] == iso]
    static = own.iloc[0].drop(labels=["date"] + COLS)
    f = full[full["date"] >= start].sort_values("date").copy()
    f = fix(f)
    red = f[f["new_cases_smoothed_per_million"] >= THR]["date"].min()
    f = f[f["date"] <= red]
    for c, v in static.items():
        f[c] = v
    return f[proj.columns], red


rows = []
# Estonia: replace the faulty week (29/03 - 04/04/2020) by the JHU 7-day mean
pop_est = proj.loc[proj["iso_code"] == "EST", "population"].iloc[0]
j_est = jhu7("Estonia", "", pop_est)


def fix_est(f):
    f = f[f["iso_code"] == "EST"].copy()
    wk = (f["date"] >= "2020-03-29") & (f["date"] <= "2020-04-04")
    f.loc[wk, "new_cases_smoothed_per_million"] = j_est.reindex(pd.to_datetime(f.loc[wk, "date"])).to_numpy().round(3)
    return f


est, est_red = extend("EST", "2020-03-29", fix_est)
rows.append(est)

# Botswana: replace the two weeks 21/02 - 06/03/2021 by their mean
def fix_bwa(f):
    f = f[f["iso_code"] == "BWA"].copy()
    wk = (f["date"] >= "2021-02-21") & (f["date"] <= "2021-03-06")
    f.loc[wk, "new_cases_smoothed_per_million"] = round(
        f.loc[wk, "new_cases_smoothed_per_million"].drop_duplicates().mean(), 3)
    return f


bwa, bwa_red = extend("BWA", "2021-02-21", fix_bwa)
rows.append(bwa)

# Faroe Islands: new cases from JHU until the first RED day, other columns unchanged
fro = proj[proj["iso_code"] == "FRO"].copy()
j_fro = jhu7("Denmark", "Faroe Islands", fro["population"].iloc[0])
fro["new_cases_smoothed_per_million"] = j_fro.reindex(pd.to_datetime(fro["date"])).fillna(0).to_numpy().round(3)
fro_red = fro[fro["new_cases_smoothed_per_million"] >= THR]["date"].min()
fro = fro[fro["date"] <= fro_red]
rows.append(fro)

out = pd.concat(rows, ignore_index=True)
out.to_csv(os.path.join(ROOT, "data", "owid_corrections.csv"), index=False)
first = proj.groupby("iso_code")["date"].min()
for iso, red in (("EST", est_red), ("BWA", bwa_red), ("FRO", fro_red)):
    old = proj[proj["iso_code"] == iso]["date"].max()
    day = (pd.Timestamp(red) - pd.Timestamp(first[iso])).days + 1
    print(f"{iso}: old RED {old} -> new RED {red} (day {day}), rows {len(out[out.iso_code == iso])}")
