"""
LOOCV of the early warning system on the data set of the main analysis
(results/main_analysis/pop100k: corrected RED dates, countries with at least 100,000 inhabitants),
with the cutting point and penalties selected there (cut 621, l1 0.22, l2 0).

Same protocol as scripts/run_loocv_models.py: in every fold MissForest (stage 2) is fitted on the
training countries and used to impute the held-out one, the piece-wise Cox model is fitted on
the training countries, and the fitted model is saved so that look-ahead free scores can be
computed later.

    python scripts/run_loocv_pop100k.py            # resumable
Output: results/early_warning_pop100k/loocv_models/<iso>.pkl
"""
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
warnings.filterwarnings("ignore")

from src.imputation import load_stage1, time_independent_table, impute_fold  # noqa: E402
from src.early_warning import AGG_FUNCTIONS, _shift_days, compute_survival_probabilities  # noqa: E402
from src.model import fitting_model  # noqa: E402
from src.preprocess import format_data  # noqa: E402

END_DATE = "2022-06-30"
MIN_POP = 100_000
MAIN = os.path.join(ROOT, "results", "main_analysis", "pop100k", "result.json")
BASELINE = {"continent": "Oceania", "group": "Flawed democracy",
            "classification": "UPPER-MIDDLE-INCOME"}
OUT = os.path.join(ROOT, "results", "early_warning_pop100k", "loocv_models")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def prepare_idp_fixed(idp_raw):
    """duration + 1, start_date, dummies with the baselines of the main analysis."""
    idp = idp_raw.drop(columns=["location", "Overall_score"]).copy()
    idp["duration"] = idp["duration"] + 1
    idp["status"] = idp["status"].astype(int)
    first = pd.to_datetime(idp["first_case"])
    idp["start_date"] = (first - first.min()).dt.days
    idp = idp.drop(columns=["first_case"])
    for col, base in BASELINE.items():
        for item in sorted(idp[col].unique()):
            if item != base:
                idp[f"{col}_{item}"] = (idp[col] == item).astype(int)
        idp = idp.drop(columns=[col])
    return idp.reset_index(drop=True)


def load_data():
    stage1 = load_stage1(os.path.join(ROOT, "data", "owid.csv"), END_DATE, corrections=True)
    pop = stage1.groupby("iso_code")["population"].first()
    stage1 = stage1[~stage1["iso_code"].isin(pop[pop < MIN_POP].index)].reset_index(drop=True)
    return stage1, prepare_idp_fixed(time_independent_table(stage1))


def main():
    res = json.load(open(MAIN))
    cps, l1, l2 = res["cutting_points"], res["l1"], res["l2"]
    os.makedirs(OUT, exist_ok=True)
    stage1, idp = load_data()
    isos = idp["iso_code"].tolist()
    log(f"{len(isos)} countries, {int(idp.status.sum())} events, cut {cps}, l1 {l1}, l2 {l2}")
    for n, iso in enumerate(isos, 1):
        path = os.path.join(OUT, f"{iso}.pkl")
        if os.path.exists(path):
            continue
        t0 = time.perf_counter()
        train = [x for x in isos if x != iso]
        tdp_train, tdp_test = impute_fold(stage1, train, [iso], random_state=42, n_jobs=-1)
        t_imp = time.perf_counter() - t0
        idp_train, idp_test = idp[idp["iso_code"].isin(train)], idp[idp["iso_code"] == iso]
        model, scaler = fitting_model(_shift_days(tdp_train), idp_train, AGG_FUNCTIONS, cps, l2, l1,
                                      tdp_effect=True, normalized=True)
        test_cp, _ = format_data(_shift_days(tdp_test), idp_test, AGG_FUNCTIONS, cps,
                                 tdp_effect=True, scaler=scaler, normalized=True)
        curve = compute_survival_probabilities(model, test_cp)
        obj = {"params": model.params_.copy(),
               "bch": model.baseline_cumulative_hazard_.iloc[:, 0].copy(),
               "scaler": scaler, "feature_cols": list(scaler.feature_names_in_),
               "tdp_test": _shift_days(tdp_test), "idp_test": idp_test.copy(),
               "curve": curve, "cut": cps, "time_imputation": t_imp,
               "time_total": time.perf_counter() - t0}
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(obj, f)
        os.replace(tmp, path)
        log(f"{n}/{len(isos)} {iso} {obj['time_total']:.0f} s (MissForest {t_imp:.0f} s)")


if __name__ == "__main__":
    main()
