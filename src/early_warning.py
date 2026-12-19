"""
Early-warning evaluation (Section 5.2) with the stage-2 imputation done inside each fold.

``run_loocv`` – leave-one-country-out: MissForest is fitted on the 229 training countries and
applied to the held-out country, then the piece-wise Cox model is fitted and the survival curve
of the held-out country is predicted (C-index, Brier score, alert rates).

One file per fold is saved in ``out_dir`` and folds already done are skipped, so a long run
can be resumed.
"""
import os
import pickle
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from pandas import DataFrame

from .imputation import impute_fold
from .model import fitting_model, format_data

AGG_FUNCTIONS = {
    "total_tests_per_thousand": "max",
    "people_fully_vaccinated_per_hundred": "max",
    "stringency_index": "mean",
    "days": "min",
    "status": "max",
}
K_GRID = [1, 7, 10, 14, 30, 40, 50, 60, 90, 100, 120, 150]          # grid of the notebook
THRESHOLD_GRID = [0.01, 0.03, 0.06, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]


# ---------------------------------------------------------------------------
# Data preparation (identical to early_warning_system.ipynb, Section 1)
# ---------------------------------------------------------------------------
def prepare_idp(idp_raw: DataFrame) -> DataFrame:
    """duration + 1, first_case -> start_date, dummy coding (as in the notebook)."""
    idp = idp_raw.drop(columns=["location", "Overall_score"]).copy()
    idp["duration"] = idp["duration"] + 1
    idp["status"] = idp["status"].astype(int)
    first_case = pd.to_datetime(idp["first_case"])
    idp["start_date"] = (first_case - first_case.min()).dt.days
    idp = idp.drop(columns=["first_case"])
    for col in [c for c in idp.columns if idp[c].dtype == object and c != "iso_code"]:
        items = idp[col].unique()
        for item in items[:-1]:
            idp[f"{col}_{item}"] = (idp[col] == item).astype(int)
        idp = idp.drop(columns=[col])
    return idp.reset_index(drop=True)


def _shift_days(tdp: DataFrame) -> DataFrame:
    tdp = tdp.copy()
    tdp["days"] = tdp["days"] - 1
    return tdp


# ---------------------------------------------------------------------------
# Prediction and scores (taken from early_warning_system.ipynb, Section 2)
# ---------------------------------------------------------------------------
def compute_survival_probabilities(model, subject_df: DataFrame) -> DataFrame:
    """Survival curve of one subject (counting-process rows) under a fitted Cox model.

    Same computation as in the notebook, but on a copy of the baseline hazard so that
    several subjects can be predicted with the same model.
    """
    bch = model.baseline_cumulative_hazard_.copy()
    subject_end_date = subject_df["stop"].max()
    if subject_end_date not in bch.index:
        nearest = bch.index[bch.index <= subject_end_date].max()
        if pd.isna(nearest):
            nearest = bch.index.min()
        bch.loc[subject_end_date] = bch.loc[nearest]

    columns = model.params_.index.values
    beta = model.params_.values
    times = bch.index.values
    delta_H0 = np.diff(np.insert(bch.values.flatten(), 0, 0))

    starts, stops = subject_df["start"].to_numpy(), subject_df["stop"].to_numpy()
    X = subject_df[columns].to_numpy(dtype=float)
    H_i, results = 0.0, [(0, 1.0)]
    for t_k, dH0_k in zip(times, delta_H0):
        rows = np.where((starts <= t_k) & (stops >= t_k))[0]
        if len(rows) == 0:
            break
        H_i += np.exp(X[rows[0]] @ beta) * dH0_k
        results.append((t_k, np.exp(-H_i)))
    return pd.DataFrame(results, columns=["time", "survival_probability"])


def fit_and_predict(tdp_train, idp_train, tdp_test, idp_test, cutting_points, l2_pen, l1_pen):
    """Fit the piece-wise Cox model on the training part, predict the test curves."""
    model, scaler = fitting_model(_shift_days(tdp_train), idp_train, AGG_FUNCTIONS, cutting_points,
                                  l2_pen, l1_pen, tdp_effect=True, normalized=True)
    test_cp, _ = format_data(_shift_days(tdp_test), idp_test, AGG_FUNCTIONS, cutting_points,
                             tdp_effect=True, scaler=scaler, normalized=True)
    curves = {iso: compute_survival_probabilities(model, test_cp[test_cp["iso_code"] == iso])
              for iso in idp_test["iso_code"]}
    return curves, model


def brier_scores(idp: DataFrame, curves: Dict[str, DataFrame]) -> pd.Series:
    """Per-country Brier score at the end of follow-up (as in the notebook)."""
    status = idp.set_index("iso_code")["status"]
    return pd.Series({iso: (1 - c["survival_probability"].iloc[-1] - status[iso]) ** 2
                      for iso, c in curves.items()})


def c_index(idp: DataFrame, curves: Dict[str, DataFrame]) -> float:
    """C-index exactly as in the notebook (pairs ordered by duration, events first)."""
    df = idp[idp["iso_code"].isin(curves)].sort_values(by="status", ascending=False)
    df = df.sort_values(by="duration").reset_index(drop=True)

    def surv_at(iso, t):
        c = curves[iso]
        c = c[c["time"] <= t]
        return c["survival_probability"].iloc[-1] if len(c) else 1.0

    concordant, pairs = 0.0, 0
    for i in range(len(df)):
        if df.loc[i, "status"] == 0:
            continue
        t = df.loc[i, "duration"]
        s_i = surv_at(df.loc[i, "iso_code"], t)
        for j in range(i + 1, len(df)):
            pairs += 1
            s_j = surv_at(df.loc[j, "iso_code"], t)
            concordant += 1.0 if s_i < s_j else (0.5 if s_i == s_j else 0.0)
    return concordant / pairs if pairs else float("nan")


# ---------------------------------------------------------------------------
# Next-k-day event probability alerts (notebook Section 4.2)
# ---------------------------------------------------------------------------
def _risk_scores(curve: DataFrame, duration: int, k: int):
    """Monitoring days and P(T < t + k | T >= t) at those days (same grid as the notebook)."""
    t = np.arange(0, duration, max(k, 30))
    times = curve["time"].to_numpy(dtype=float)
    surv = curve["survival_probability"].to_numpy(dtype=float)
    s_t = np.interp(t, times, surv)
    s_tk = np.interp(t + k, times, surv)
    return t, 1 - s_tk / s_t


def alert_table(idp: DataFrame, curves: Dict[str, DataFrame],
                k_grid: Sequence[int] = K_GRID,
                threshold_grid: Sequence[float] = THRESHOLD_GRID) -> DataFrame:
    """TPR, FPR and average lead time (ALT) for every (k, threshold) pair."""
    rows = idp[idp["iso_code"].isin(curves)]
    n_event = int((rows["status"] == 1).sum())
    n_censor = int((rows["status"] == 0).sum())
    out = []
    for k in k_grid:
        scores = {r.iso_code: _risk_scores(curves[r.iso_code], r.duration, k)
                  for r in rows.itertuples()}
        for thr in threshold_grid:
            tp, fp, leads = 0, 0, []
            for r in rows.itertuples():
                t, p = scores[r.iso_code]
                hit = np.flatnonzero(p > thr)
                if len(hit) == 0:
                    continue
                if r.status == 1:
                    tp += 1
                    leads.append(r.duration - t[hit[0]] - k)
                else:
                    fp += 1
            out.append({"k": k, "threshold": thr,
                        "TPR": tp / n_event if n_event else np.nan,
                        "FPR": fp / n_censor if n_censor else np.nan,
                        "ALT": float(np.mean(leads)) if leads else np.nan,
                        "n_event": n_event, "n_censor": n_censor})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Cross-validation drivers
# ---------------------------------------------------------------------------
def _save(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _imputed_fit_predict(stage1, idp, train_iso, test_iso, cutting_points, l2_pen, l1_pen,
                         n_jobs, random_state=42, timing: Optional[dict] = None):
    t0 = time.perf_counter()
    tdp_train, tdp_test = impute_fold(stage1, train_iso, test_iso, random_state=random_state,
                                      n_jobs=n_jobs)
    t1 = time.perf_counter()
    idp_train = idp[idp["iso_code"].isin(train_iso)]
    idp_test = idp[idp["iso_code"].isin(test_iso)]
    curves, _ = fit_and_predict(tdp_train, idp_train, tdp_test, idp_test,
                                cutting_points, l2_pen, l1_pen)
    t2 = time.perf_counter()
    if timing is not None:
        timing.update({"time_missforest_s": t1 - t0, "time_cox_fit_predict_s": t2 - t1,
                       "time_total_s": t2 - t0})
    return curves


def run_loocv(stage1: DataFrame, idp: DataFrame, cutting_points: List[int], l2_pen: float,
              l1_pen: float, out_dir: str, n_jobs: int = -1, log=print) -> Dict[str, DataFrame]:
    """Leave-one-country-out with in-fold MissForest. Returns the held-out survival curves."""
    os.makedirs(out_dir, exist_ok=True)
    isos = idp["iso_code"].tolist()
    curves = {}
    for n, iso in enumerate(isos, 1):
        path = os.path.join(out_dir, f"{iso}.pkl")
        if os.path.exists(path):
            curves[iso] = _load(path)
            continue
        train = [x for x in isos if x != iso]
        timing = {}
        c = _imputed_fit_predict(stage1, idp, train, [iso], cutting_points, l2_pen, l1_pen, n_jobs,
                                 timing=timing)
        _save(c[iso], path)
        curves[iso] = c[iso]
        timing_path = os.path.join(out_dir, "..", "loocv_timing.csv")
        pd.DataFrame([{"fold": n, "iso_code": iso, "n_jobs": n_jobs, **timing}]).to_csv(
            timing_path, mode="a", index=False, header=not os.path.exists(timing_path))
        log(f"LOOCV {n}/{len(isos)} {iso} done in {timing['time_total_s']:.1f} s "
            f"(MissForest {timing['time_missforest_s']:.1f} s, "
            f"Cox {timing['time_cox_fit_predict_s']:.1f} s)")
    return curves
