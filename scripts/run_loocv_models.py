"""
LOOCV with in-fold MissForest (same protocol as ``run_early_warning_cv.py loocv``), saving the
fitted model of every fold so that risk scores can be recomputed without look-ahead.

For each held-out country the file results/early_warning/loocv_models/<iso>.pkl holds:
  params       : Cox coefficients (pandas Series, index = model columns)
  bch          : baseline cumulative hazard (pandas Series, index = time)
  scaler       : StandardScaler fitted on the training countries
  feature_cols : columns the scaler was fitted on, in order
  tdp_test     : imputed time-dependent data of the held-out country (days shifted by -1,
                 the time scale of the model)
  idp_test     : its time-independent row
  curve        : survival curve with full-stage covariates (must equal results/early_warning/loocv)

    python scripts/run_loocv_models.py           # resumable, ~65 s per fold on 4 cores
"""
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
from src.early_warning import (prepare_idp, AGG_FUNCTIONS, _shift_days,  # noqa: E402
                               compute_survival_probabilities)
from src.model import fitting_model  # noqa: E402
from src.preprocess import format_data  # noqa: E402

END_DATE = "2022-06-30"
CUTTING_POINTS = [561]
L2_PEN, L1_PEN = 0.0, 0.51
OUT = os.path.join(ROOT, "results", "early_warning", "loocv_models")
OLD = os.path.join(ROOT, "results", "early_warning", "loocv")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    stage1 = load_stage1(os.path.join(ROOT, "data", "owid.csv"), END_DATE)
    idp = prepare_idp(time_independent_table(stage1))
    isos = idp["iso_code"].tolist()
    only = sys.argv[1:]
    for n, iso in enumerate(isos, 1):
        if only and iso not in only:
            continue
        path = os.path.join(OUT, f"{iso}.pkl")
        if os.path.exists(path):
            continue
        t0 = time.perf_counter()
        train = [x for x in isos if x != iso]
        tdp_train, tdp_test = impute_fold(stage1, train, [iso], random_state=42, n_jobs=-1)
        idp_train, idp_test = idp[idp["iso_code"].isin(train)], idp[idp["iso_code"] == iso]
        model, scaler = fitting_model(_shift_days(tdp_train), idp_train, AGG_FUNCTIONS,
                                      CUTTING_POINTS, L2_PEN, L1_PEN, tdp_effect=True,
                                      normalized=True)
        test_cp, _ = format_data(_shift_days(tdp_test), idp_test, AGG_FUNCTIONS, CUTTING_POINTS,
                                 tdp_effect=True, scaler=scaler, normalized=True)
        curve = compute_survival_probabilities(model, test_cp)
        old = pd.read_pickle(os.path.join(OLD, f"{iso}.pkl"))
        same = (len(old) == len(curve)
                and np.allclose(old["survival_probability"], curve["survival_probability"]))
        obj = {"params": model.params_.copy(),
               "bch": model.baseline_cumulative_hazard_.iloc[:, 0].copy(),
               "scaler": scaler, "feature_cols": list(scaler.feature_names_in_),
               "tdp_test": _shift_days(tdp_test), "idp_test": idp_test.copy(),
               "curve": curve, "same_as_saved_curve": bool(same)}
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(obj, f)
        os.replace(tmp, path)
        log(f"{n}/{len(isos)} {iso} {time.perf_counter() - t0:.0f} s, same curve: {same}")


if __name__ == "__main__":
    main()
