"""
Lead time from each alert level to the RED transition, for every RED country.

Final rule of results/early_warning/threshold_selection_label_dec2022 (selected on all 230
countries; outcome observed until 31/12/2022), for L = 30 and L = 15 days.
Writes results/early_warning/alert_lead_times.csv and .xlsx.

    python scripts/alert_lead_times.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
warnings.filterwarnings("ignore")
import src.alert_threshold as A  # noqa: E402

TS = os.path.join(ROOT, "results", "early_warning", "threshold_selection_label_dec2022")
OUT = os.path.join(ROOT, "results", "early_warning")
LEVELS = ["Advisory", "Watch", "Warning"]

idp = pd.read_csv(os.path.join(TS, "labels.csv"))
owid = pd.read_csv(os.path.join(ROOT, "data", "owid.csv"), usecols=["iso_code", "location", "continent", "date"])
info = owid.groupby("iso_code").agg(country=("location", "first"), continent=("continent", "first"),
                                     first_case=("date", "min"))
curves = {iso: pd.read_pickle(os.path.join(ROOT, "results", "early_warning", "loocv", f"{iso}.pkl"))
          for iso in idp["iso_code"]}

tables = {}
for name, L in [("exp1_warning10_L30", 30), ("exp2_warning10_L15", 15)]:
    fr = pd.read_csv(os.path.join(TS, name, "final_rule.csv"))
    k = int(fr["k"].iloc[0]); thr = dict(zip(fr["level"], fr["threshold"]))
    rows = []
    for r in idp[idp["status"] == 1].itertuples():
        first = pd.Timestamp(info.loc[r.iso_code, "first_case"])
        row = {"iso_code": r.iso_code, "country": info.loc[r.iso_code, "country"],
               "continent": info.loc[r.iso_code, "continent"],
               "first_case": first.date(), "RED_day": int(r.duration),
               "RED_date": (first + pd.Timedelta(days=int(r.duration) - 1)).date(),
               "RED_after_study_end": bool(r.relabelled)}
        last = A.last_admissible_day(r.duration, 1, L, r.followup)
        path = A.risk_path(curves[r.iso_code], last, k) if last >= 0 else np.array([])
        for lvl in LEVELS:
            hit = np.flatnonzero(path > thr[lvl])
            day = int(hit[0]) if len(hit) else None
            row[f"{lvl}_day"] = day
            row[f"{lvl}_lead_days"] = int(r.duration) - day if day is not None else None
        rows.append(row)
    t = pd.DataFrame(rows).sort_values(["Advisory_lead_days", "country"], ascending=[False, True],
                                       na_position="last")
    for c in [c for c in t.columns if c.endswith("_day") or c.endswith("_lead_days")]:
        t[c] = t[c].astype("Int64")
    tables[L] = (t, k, thr)

summary = []
for L, (t, k, thr) in tables.items():
    for lvl in LEVELS:
        lead = t[f"{lvl}_lead_days"].dropna().astype(float)
        summary.append({"min_lead_L": L, "k": k, "level": lvl, "threshold": round(thr[lvl], 3),
                        "RED_countries": len(t), "warned": len(lead),
                        "share_warned_%": round(100 * len(lead) / len(t), 1),
                        "lead_mean": round(lead.mean(), 1), "lead_median": lead.median(),
                        "lead_Q1": lead.quantile(0.25), "lead_Q3": lead.quantile(0.75),
                        "lead_min": lead.min(), "lead_max": lead.max()})
summary = pd.DataFrame(summary)

tables[30][0].to_csv(os.path.join(OUT, "alert_lead_times_L30.csv"), index=False)
tables[15][0].to_csv(os.path.join(OUT, "alert_lead_times_L15.csv"), index=False)
summary.to_csv(os.path.join(OUT, "alert_lead_times_summary.csv"), index=False)
with pd.ExcelWriter(os.path.join(OUT, "alert_lead_times.xlsx")) as xw:
    summary.to_excel(xw, "Summary", index=False)
    tables[30][0].to_excel(xw, "L = 30 days", index=False)
    tables[15][0].to_excel(xw, "L = 15 days", index=False)
print(summary.to_string(index=False))
