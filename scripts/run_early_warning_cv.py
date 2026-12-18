"""
Run the early-warning cross-validation with the MissForest (stage-2) imputation inside each fold.

    python scripts/run_early_warning_cv.py loocv   # ~75 s per country, about 5 h on 4 cores
    python scripts/run_early_warning_cv.py summary # writes the CSV tables in results/early_warning

Each fold is saved as soon as it is done (results/early_warning/loocv/), so an
interrupted run continues where it stopped. The regression analysis (fitting_cox_model.ipynb)
is NOT affected: it keeps the imputation done once on the whole data set.
"""
import os
import sys
import time
import warnings

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
warnings.filterwarnings("ignore")

from src.imputation import load_stage1, time_independent_table  # noqa: E402
from src.early_warning import prepare_idp, run_loocv, c_index, brier_scores, alert_table  # noqa: E402

END_DATE = "2022-06-30"
# Hyper-parameters of the piece-wise Cox model tuned in fitting_cox_model.ipynb for END_DATE
CUTTING_POINTS = [561]
L2_PEN, L1_PEN = 0.0, 0.51          # CoxTimeVaryingFitter(penalizer=L2_PEN, l1_ratio=L1_PEN)
OUT = os.path.join(ROOT, "results", "early_warning")
N_JOBS = int(os.environ.get("N_JOBS", "-1"))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load():
    stage1 = load_stage1(os.path.join(ROOT, "data", "owid.csv"), END_DATE)
    idp = prepare_idp(time_independent_table(stage1))
    return stage1, idp


def summary():
    stage1, idp = load()
    # LOOCV
    loo_dir = os.path.join(OUT, "loocv")
    if os.path.isdir(loo_dir) and len(os.listdir(loo_dir)) == len(idp):
        curves = run_loocv(stage1, idp, CUTTING_POINTS, L2_PEN, L1_PEN, loo_dir, log=log)
        long = pd.concat([c.assign(iso_code=iso) for iso, c in curves.items()])
        long[["iso_code", "time", "survival_probability"]].to_csv(
            os.path.join(OUT, "loocv_survival_curves.csv"), index=False)
        b = brier_scores(idp, curves)
        pd.DataFrame([{"C-index": c_index(idp, curves), "Brier": b.mean(),
                       "Brier (events)": b[idp.set_index("iso_code")["status"] == 1].mean(),
                       "Brier (censored)": b[idp.set_index("iso_code")["status"] == 0].mean()}]
                     ).to_csv(os.path.join(OUT, "loocv_metrics.csv"), index=False)
        alert_table(idp, curves).to_csv(os.path.join(OUT, "loocv_alert_grid.csv"), index=False)
        log("LOOCV summary written")
    else:
        log("LOOCV not finished yet")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if what == "summary":
        summary()
    else:
        stage1, idp = load()
        log(f"{what}: {len(idp)} countries, {int(idp['status'].sum())} events")
        if what == "loocv":
            run_loocv(stage1, idp, CUTTING_POINTS, L2_PEN, L1_PEN, os.path.join(OUT, "loocv"),
                      n_jobs=N_JOBS, log=log)
        log("finished")
