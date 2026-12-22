"""
Main (regression) analysis, as in notebooks/missing_imputation.ipynb and
notebooks/fitting_cox_model.ipynb, from the raw data to the fitted piece-wise Cox model:

  1. stage-1 data (data/owid.csv, corrections of data/owid_corrections.csv), cut at END_DATE,
     countries with fewer than MIN_POP inhabitants removed;
  2. MissForest (stage 2) on the whole data set (src.imputation.MissForest, same algorithm and
     defaults as missingpy, which no longer installs);
  3. tuning of the number of stages, cutting points and penalties (Optuna TPE, 30 trials,
     stratified 5-fold CV C-index, >= 10 events per stage), exactly as in the notebook;
  4. final model on all countries.

    python scripts/run_main_analysis.py                      # MIN_POP = 100000, corrections on
    python scripts/run_main_analysis.py --original-data      # notebook check: original imputed
                                                             #   files, all 230 countries
Outputs in results/main_analysis/<tag>/.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
warnings.filterwarnings("ignore")

import optuna  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from src.imputation import load_stage1, time_independent_table, impute_fold  # noqa: E402
from src.model import fitting_model  # noqa: E402
from src.preprocess import format_data  # noqa: E402
from src.metric import C_index_calculation  # noqa: E402
from src.study_period import truncate_study_period  # noqa: E402

END_DATE = "2022-06-30"
AGG = {"total_tests_per_thousand": "max", "people_fully_vaccinated_per_hundred": "max",
       "stringency_index": "mean", "days": "min", "status": "max"}
BASELINE = {"continent": "Oceania", "group": "Flawed democracy",
            "classification": "UPPER-MIDDLE-INCOME"}
MIN_EVENTS_PER_STAGE = 10
TDP_COLS = ["iso_code", "total_tests_per_thousand", "people_fully_vaccinated_per_hundred",
            "stringency_index", "status", "days"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def prepare(tdp, idp):
    """Notebook cells 6 and 8, with the baselines of the manuscript fixed explicitly."""
    tdp, idp = tdp.copy(), idp.copy()
    idp["duration"] = idp["duration"] + 1
    tdp["days"] = tdp["days"] - 1
    first = pd.to_datetime(idp["first_case"])
    idp["start_date"] = (first - first.min()).dt.days
    idp = idp.drop(columns=["first_case"])
    for col, base in BASELINE.items():
        for item in sorted(idp[col].unique()):
            if item != base:
                idp[f"{col}_{item}"] = (idp[col] == item).astype(int)
        idp = idp.drop(columns=[col])
    idp["status"] = idp["status"].astype(bool)
    tdp["status"] = tdp["status"].astype(bool)
    return tdp, idp


def events_per_stage(idp, cps):
    bounds = [0] + sorted(cps) + [float("inf")]
    ev = idp.loc[idp["status"].astype(bool), "duration"]
    return [int(((ev > lo) & (ev <= hi)).sum()) for lo, hi in zip(bounds[:-1], bounds[1:])]


def kfold(tdp, idp, k, seed):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(idp, idp["status"]):
        a, b = idp.iloc[tr].copy(), idp.iloc[te].copy()
        is_tr = tdp["iso_code"].isin(a["iso_code"])
        yield a, b, tdp[is_tr].copy(), tdp[~is_tr].copy()


def tune(tdp, idp, n_trials=30, var=20, k_folds=5):
    stop_days = sorted(idp["duration"].tolist())

    def objective(trial):
        n_st = trial.suggest_int("stages", 2, 6)
        l1 = trial.suggest_int("l1_penalized", 0, 100, step=1) * 0.01
        l2 = trial.suggest_int("l2_penalized", 0, 100, step=1) * 0.01
        mock = len(stop_days) / n_st
        variance = min(var, mock / 2)
        cps = [trial.suggest_int(f"mock_{i}", stop_days[int(mock * i - variance)],
                                 stop_days[int(mock * i + variance)]) for i in range(1, n_st)]
        if min(events_per_stage(idp, cps)) < MIN_EVENTS_PER_STAGE:
            return 0
        cs = []
        try:
            for a, b, ta, tb in kfold(tdp, idp, k_folds, 2025):
                model, scaler = fitting_model(ta, a, AGG, cps, l2, l1, tdp_effect=True, normalized=True)
                val, _ = format_data(tb, b, AGG, cps, tdp_effect=True, scaler=scaler, normalized=True)
                cs.append(C_index_calculation(model, val))
        except Exception:
            return 0
        return sum(cs) / k_folds

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2025))
    study.optimize(objective, n_trials=n_trials)
    return study


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-pop", type=float, default=100_000)
    ap.add_argument("--no-corrections", action="store_true")
    ap.add_argument("--original-data", action="store_true",
                    help="use data/time-*-MissForest.csv as the notebook does (check)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or ("notebook_check" if args.original_data else f"pop{int(args.min_pop / 1000)}k")
    out = os.path.join(ROOT, "results", "main_analysis", tag)
    os.makedirs(out, exist_ok=True)

    if args.original_data:
        tdp = pd.read_csv(os.path.join(ROOT, "data", "time-dependent-variables-MissForest.csv"),
                          usecols=TDP_COLS)
        idp = pd.read_csv(os.path.join(ROOT, "data", "time-independent-variables-MissForest.csv"))
        idp = idp.drop(columns=["location", "Overall_score"])
        tdp, idp = truncate_study_period(tdp, idp, END_DATE)
        excluded = pd.DataFrame()
    else:
        stage1 = load_stage1(os.path.join(ROOT, "data", "owid.csv"), END_DATE,
                             corrections=not args.no_corrections)
        pop = stage1.groupby("iso_code")["population"].first()
        small = pop[pop < args.min_pop].index
        excluded = time_independent_table(stage1[stage1["iso_code"].isin(small)])
        stage1 = stage1[~stage1["iso_code"].isin(small)].reset_index(drop=True)
        log(f"countries {stage1.iso_code.nunique()} (excluded {len(small)} with population "
            f"< {args.min_pop:,.0f})")
        t0 = time.perf_counter()
        isos = stage1["iso_code"].unique().tolist()
        tdp, _ = impute_fold(stage1, isos, [], random_state=42, n_jobs=-1)
        log(f"MissForest done in {time.perf_counter() - t0:.0f} s")
        idp = time_independent_table(stage1).drop(columns=["location", "Overall_score"])
        tdp.to_csv(os.path.join(out, "time-dependent-variables-MissForest.csv"), index=False)
        idp.to_csv(os.path.join(out, "time-independent-variables.csv"), index=False)
        excluded.to_csv(os.path.join(out, "excluded_countries.csv"), index=False)

    n, ev = len(idp), int(idp["status"].astype(bool).sum())
    log(f"countries {n}, events {ev}, censored {n - ev}, max duration {idp['duration'].max()}")
    tdp, idp = prepare(tdp, idp)

    t0 = time.perf_counter()
    study = tune(tdp, idp)
    bp = study.best_params
    l1, l2 = bp["l1_penalized"] * 0.01, bp["l2_penalized"] * 0.01
    cps = [bp[f"mock_{i}"] for i in range(1, bp["stages"])]
    log(f"tuning {time.perf_counter() - t0:.0f} s: best {bp}, CV C-index {study.best_value:.4f}, "
        f"events per stage {events_per_stage(idp, cps)}")
    study.trials_dataframe().to_csv(os.path.join(out, "tuning_trials.csv"), index=False)

    model, scaler = fitting_model(tdp.copy(), idp.copy(), AGG, cps, l2, l1, tdp_effect=True,
                                  normalized=True)
    cp, _ = format_data(tdp.copy(), idp.copy(), AGG, cps, tdp_effect=True, normalized=True,
                        scaler=scaler)
    cidx = C_index_calculation(model, cp)
    summ = model.summary
    summ.to_csv(os.path.join(out, "cox_summary.csv"))
    res = {"countries": n, "events": ev, "censored": n - ev, "excluded": len(excluded),
           "best_params": bp, "cutting_points": cps, "l1": l1, "l2": l2,
           "cv_c_index": study.best_value, "c_index_all_data": cidx,
           "events_per_stage": events_per_stage(idp, cps)}
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2, default=str)
    pd.set_option("display.width", 200)
    print(summ[["coef", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(3))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
