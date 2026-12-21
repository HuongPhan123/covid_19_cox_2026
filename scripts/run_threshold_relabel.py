"""
Automatic alert thresholds with the outcome label observed until 31 December 2022.

The survival curves (LOOCV, results/early_warning/loocv) use covariates up to the end of the
study period (30 June 2022) and are not changed. Only the outcome used to *evaluate* and *select*
the alarms is read from the data up to 31 December 2022: six countries censored on 30 June 2022
reached RED between July and December 2022 (no country reached RED afterwards). They are now
RED countries whose true RED day is taken from the extended data, while their alarms can only
be raised from their curve, i.e. up to their censoring day, and at least L days before the true
RED day (column ``followup`` of ``src.alert_threshold``).

    python scripts/run_threshold_relabel.py
"""
import os
import sys
import warnings

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
warnings.filterwarnings("ignore")

from src.imputation import load_stage1, time_independent_table  # noqa: E402
from src.early_warning import prepare_idp  # noqa: E402
from src.alert_threshold import run_experiment  # noqa: E402

END_DATE = "2022-06-30"
LABEL_END = "2022-12-31"
OUT = os.path.join(ROOT, "results", "early_warning", "threshold_selection_label_dec2022")
EXPERIMENTS = [
    ("exp1_warning10_L30", [("Advisory", 0.30), ("Watch", 0.15), ("Warning", 0.10)], 30),
    ("exp2_warning10_L15", [("Advisory", 0.30), ("Watch", 0.15), ("Warning", 0.10)], 15),
    ("reference_warning05_L30", [("Advisory", 0.30), ("Watch", 0.15), ("Warning", 0.05)], 30),
]


def relabelled_idp() -> pd.DataFrame:
    idp = prepare_idp(time_independent_table(load_stage1(os.path.join(ROOT, "data", "owid.csv"),
                                                          END_DATE)))
    ext = prepare_idp(time_independent_table(load_stage1(os.path.join(ROOT, "data", "owid.csv"),
                                                          LABEL_END)))
    ext = ext.set_index("iso_code").loc[idp["iso_code"], ["duration", "status"]]
    late = (idp["status"].to_numpy() == 0) & (ext["status"].to_numpy() == 1)
    out = idp[["iso_code"]].copy()
    out["followup"] = idp["duration"].to_numpy()          # last day of the survival curve
    out["status"] = ext["status"].to_numpy().astype(int)
    out["duration"] = ext["duration"].to_numpy()         # true RED day (or censoring day)
    out["relabelled"] = late
    return out


if __name__ == "__main__":
    idp = relabelled_idp()
    os.makedirs(OUT, exist_ok=True)
    idp.to_csv(os.path.join(OUT, "labels.csv"), index=False)
    print(idp[idp["relabelled"]].to_string(index=False))
    curves = {iso: pd.read_pickle(os.path.join(ROOT, "results", "early_warning", "loocv",
                                               f"{iso}.pkl")) for iso in idp["iso_code"]}
    for name, levels, L in EXPERIMENTS:
        res = run_experiment(idp, curves, levels, L, out_dir=os.path.join(OUT, name), name=name)
        print(name, "k =", res["final"]["k"], res["config"]["fold_k"].iloc[0],
              "never:", res["config"]["never_detectable_iso"].iloc[0])
        print(res["final_df"].round(3).to_string(index=False))
        print(res["pooled"].round(3).to_string(index=False))
