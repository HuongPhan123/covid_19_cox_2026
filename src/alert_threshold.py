"""
Automatic choice of the monitoring window k and of the three alert thresholds.

Procedure (one alert level = one maximal false-alarm rate alpha):

1. S_i(t): survival curve of country i predicted by a Cox model that was not trained on i
   (the LOOCV curves of ``run_loocv``). S_i(t) is read as a step function, i.e. the value at
   the last time point <= t, so that no later point of the curve is used at day t.
2. Risk score R_i(t, k) = 1 - S_i(t) / S_i(t - k), with S_i(u) = 1 for u <= 0.
3. One score per country and k:  M_i(k) = max_t R_i(t, k), over
     - the whole follow-up (t = 0 .. T_i) for countries that never turn RED,
     - t = 0 .. T_i - L for RED countries (an alarm must come at least L days before RED).
   A RED country with T_i < L has no admissible day and can never be detected.
4. Threshold for each k and alpha: sort the M_i(k) of the n0 non-RED countries in increasing
   order and take the ceil((1 - alpha)(n0 + 1))-th value (+inf if that rank exceeds n0).
   An alarm is raised when M_i(k) > threshold.
5. Choice of k: for each k, TPR of every level = share of RED countries with M_i(k) > threshold;
   k maximises the mean TPR of the three levels; among the k within ``tol`` of the best mean,
   the smallest k is kept.
6. ``nested_cv``: steps 2-5 on the training countries of each outer fold, TPR / FPR / ALT on the
   held-out countries, country-level bootstrap confidence intervals on the pooled results.
7. ``select_rule`` on all countries gives the final k and thresholds.

ALT (average lead time) = mean over detected RED countries of T_i - (first admissible day t with
R_i(t, k) > threshold); by construction it is at least L days.
"""
import math
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.model_selection import StratifiedKFold

LEVELS = [("Advisory", 0.30), ("Watch", 0.15), ("Warning", 0.05)]
MIN_LEAD = 30                      # L, in days
K_RANGE = list(range(7, 151))      # every day from 7 to 150
TOL = 0.01                         # "almost equal" mean TPR (1 percentage point)


# ---------------------------------------------------------------------------
# Steps 1-3: risk scores
# ---------------------------------------------------------------------------
def survival_on_grid(curve: DataFrame, days: np.ndarray) -> np.ndarray:
    """S(t) on integer days as a step function (last curve point <= t); S(t) = 1 for t <= 0."""
    times = curve["time"].to_numpy(dtype=float)
    surv = curve["survival_probability"].to_numpy(dtype=float)
    idx = np.searchsorted(times, days, side="right") - 1
    out = np.where(idx >= 0, surv[np.clip(idx, 0, None)], 1.0)
    return np.where(days <= 0, 1.0, out)


def risk_path(curve: DataFrame, last_day: int, k: int) -> np.ndarray:
    """R(t, k) for t = 0 .. last_day. ``curve`` may also be an object with a ``risk(last, k)``
    method (e.g. ``src.landmark_risk.LandmarkRisk``, scores without look-ahead)."""
    if hasattr(curve, "risk"):
        return curve.risk(last_day, k)
    t = np.arange(0, last_day + 1)
    return 1.0 - survival_on_grid(curve, t) / survival_on_grid(curve, t - k)


def last_admissible_day(duration: int, status: int, min_lead: int = MIN_LEAD,
                        followup: Optional[float] = None) -> int:
    """Last day t at which an alarm can be raised.

    ``followup`` (optional) is the last day for which the survival curve is available, when the
    outcome label was observed beyond it: a country censored at the end of the study period
    that turned RED later has ``duration`` = its true RED day and ``followup`` = its censoring
    day, so alarms are only taken from its curve (up to the censoring day) and must still come
    at least L days before the true RED day.
    """
    last = int(duration - min_lead) if status == 1 else int(duration)
    if followup is not None and not pd.isna(followup):
        last = min(last, int(followup))
    return last


def score_matrix(idp: DataFrame, curves: Dict[str, DataFrame], k_values: Sequence[int] = K_RANGE,
                 min_lead: int = MIN_LEAD) -> DataFrame:
    """M_i(k): rows = countries (iso_code), columns = k. -inf when no admissible day."""
    rows = {}
    for r in idp.itertuples():
        last = last_admissible_day(r.duration, r.status, min_lead, getattr(r, "followup", None))
        if last < 0:
            rows[r.iso_code] = np.full(len(k_values), -np.inf)
            continue
        c = curves[r.iso_code]
        if hasattr(c, "risk_matrix"):
            rows[r.iso_code] = c.risk_matrix(last, k_values)
            continue
        t = np.arange(0, last + 1)
        s_t = survival_on_grid(c, t)
        rows[r.iso_code] = np.array([np.max(1.0 - s_t / survival_on_grid(c, t - k)) for k in k_values])
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(k_values))


# ---------------------------------------------------------------------------
# Steps 4-5: thresholds and k
# ---------------------------------------------------------------------------
def conformal_threshold(m_negative: np.ndarray, alpha: float) -> float:
    """ceil((1 - alpha)(n0 + 1))-th smallest score of the non-RED countries."""
    m = np.sort(np.asarray(m_negative, dtype=float))
    rank = math.ceil((1 - alpha) * (len(m) + 1) - 1e-12)
    return float(m[rank - 1]) if rank <= len(m) else float("inf")


def select_rule(scores: DataFrame, status: pd.Series, levels=LEVELS, tol: float = TOL) -> Dict:
    """Steps 4-5 on the countries in ``scores`` (index = iso_code)."""
    status = status.reindex(scores.index)
    pos, neg = scores[status == 1], scores[status == 0]
    table = []
    for k in scores.columns:
        row = {"k": int(k)}
        for name, alpha in levels:
            thr = conformal_threshold(neg[k].to_numpy(), alpha)
            row[f"T_{name}"] = thr
            row[f"TPR_{name}"] = float((pos[k] > thr).mean())
            row[f"FPR_{name}"] = float((neg[k] > thr).mean())
        row["mean_TPR"] = float(np.mean([row[f"TPR_{n}"] for n, _ in levels]))
        table.append(row)
    table = pd.DataFrame(table)
    best = table["mean_TPR"].max()
    chosen = table[table["mean_TPR"] >= best - tol - 1e-12].sort_values("k").iloc[0]
    return {"k": int(chosen["k"]),
            "thresholds": {n: float(chosen[f"T_{n}"]) for n, _ in levels},
            "train": {n: {"TPR": float(chosen[f"TPR_{n}"]), "FPR": float(chosen[f"FPR_{n}"])}
                      for n, _ in levels},
            "mean_TPR": float(chosen["mean_TPR"]), "best_mean_TPR": float(best),
            "table": table}


# ---------------------------------------------------------------------------
# Applying a rule: decisions and lead times
# ---------------------------------------------------------------------------
def apply_rule(idp: DataFrame, curves: Dict[str, DataFrame], scores: DataFrame, rule: Dict,
               min_lead: int = MIN_LEAD) -> DataFrame:
    """One row per country and level: alarm (bool) and, for detected RED countries, lead time."""
    k = rule["k"]
    out = []
    for r in idp.itertuples():
        m = scores.loc[r.iso_code, k]
        last = last_admissible_day(r.duration, r.status, min_lead, getattr(r, "followup", None))
        path = risk_path(curves[r.iso_code], last, k) if last >= 0 else np.array([])
        for name, thr in rule["thresholds"].items():
            alarm = bool(m > thr)
            lead = np.nan
            if alarm and r.status == 1:
                lead = float(r.duration - np.flatnonzero(path > thr)[0])
            out.append({"iso_code": r.iso_code, "status": int(r.status), "level": name,
                        "k": k, "threshold": thr, "alarm": alarm, "lead_time": lead})
    return pd.DataFrame(out)


def summarize(decisions: DataFrame) -> DataFrame:
    """TPR, FPR, ALT and counts per level."""
    rows = []
    for name, d in decisions.groupby("level", sort=False):
        p, n = d[d["status"] == 1], d[d["status"] == 0]
        rows.append({"level": name, "TPR": p["alarm"].mean(), "FPR": n["alarm"].mean(),
                     "ALT": p.loc[p["alarm"], "lead_time"].mean(),
                     "RED": len(p), "non_RED": len(n),
                     "detected": int(p["alarm"].sum()), "false_alarms": int(n["alarm"].sum())})
    return pd.DataFrame(rows)


def bootstrap_ci(decisions: DataFrame, n_boot: int = 2000, seed: int = 42,
                 level: float = 0.95) -> DataFrame:
    """Percentile CIs of TPR, FPR and ALT by resampling countries with replacement."""
    rng = np.random.default_rng(seed)
    isos = decisions["iso_code"].unique()
    wide = {name: d.set_index("iso_code").loc[isos] for name, d in decisions.groupby("level", sort=False)}
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for name, d in wide.items():
        status = d["status"].to_numpy()
        alarm = d["alarm"].to_numpy(dtype=float)
        lead = d["lead_time"].to_numpy(dtype=float)
        stats = []
        for _ in range(n_boot):
            i = rng.integers(0, len(isos), len(isos))
            s, a, l = status[i], alarm[i], lead[i]
            det = (s == 1) & (a == 1)
            stats.append((a[s == 1].mean() if (s == 1).any() else np.nan,
                          a[s == 0].mean() if (s == 0).any() else np.nan,
                          l[det].mean() if det.any() else np.nan))
        stats = np.array(stats)
        row = {"level": name}
        for j, m in enumerate(["TPR", "FPR", "ALT"]):
            row[f"{m}_low"], row[f"{m}_high"] = np.nanquantile(stats[:, j], [lo_q, hi_q])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 6: nested cross-validation
# ---------------------------------------------------------------------------
def nested_cv(idp: DataFrame, curves: Dict[str, DataFrame], scores: Optional[DataFrame] = None,
              n_splits: int = 5, random_state: int = 42, levels=LEVELS, tol: float = TOL,
              min_lead: int = MIN_LEAD):
    """Outer stratified k-fold: the rule is chosen on the training countries only (steps 2-5)
    and applied once to the held-out countries.

    Returns (per-fold rules, per-fold summaries, pooled out-of-fold decisions).
    """
    if scores is None:
        scores = score_matrix(idp, curves, min_lead=min_lead)
    status = idp.set_index("iso_code")["status"]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rules, summaries, decisions = [], [], []
    for f, (tr, te) in enumerate(skf.split(idp, idp["status"]), 1):
        idp_tr, idp_te = idp.iloc[tr], idp.iloc[te]
        t0 = time.perf_counter()
        rule = select_rule(scores.loc[idp_tr["iso_code"]], status, levels, tol)
        t1 = time.perf_counter()
        dec = apply_rule(idp_te, curves, scores, rule, min_lead).assign(fold=f)
        t2 = time.perf_counter()
        rules.append({"fold": f, **{k: v for k, v in rule.items() if k != "table"},
                      "n_train": len(idp_tr), "n_test": len(idp_te),
                      "time_select_s": t1 - t0, "time_apply_s": t2 - t1})
        summaries.append(summarize(dec).assign(fold=f, k=rule["k"],
                                               threshold=[rule["thresholds"][n] for n, _ in levels]))
        decisions.append(dec)
    return rules, pd.concat(summaries, ignore_index=True), pd.concat(decisions, ignore_index=True)


# ---------------------------------------------------------------------------
# One complete run (steps 1-7) for a given configuration, saved to disk
# ---------------------------------------------------------------------------
def run_experiment(idp: DataFrame, curves: Dict[str, DataFrame], levels=LEVELS,
                   min_lead: int = MIN_LEAD, out_dir: Optional[str] = None, name: str = "",
                   n_splits: int = 5, random_state: int = 42, tol: float = TOL,
                   n_boot: int = 2000) -> Dict:
    """Steps 1-7 for one configuration (FPR caps per level, minimal lead time L).

    Saves, if ``out_dir`` is given: config.csv, nested_cv_per_fold.csv, nested_cv_pooled.csv,
    nested_cv_decisions.csv, final_rule.csv, selection_table_all_countries.csv, timing.csv
    (wall-clock seconds per outer fold and per step).
    """
    import os
    idp = idp.assign(status=idp["status"].astype(int))
    clock = {"start": time.perf_counter()}
    scores = score_matrix(idp, curves, min_lead=min_lead)
    clock["scores"] = time.perf_counter()
    status = idp.set_index("iso_code")["status"]
    rules, per_fold, decisions = nested_cv(idp, curves, scores, n_splits, random_state, levels, tol,
                                           min_lead)
    clock["nested_cv"] = time.perf_counter()
    pooled = summarize(decisions).merge(bootstrap_ci(decisions, n_boot=n_boot), on="level")
    clock["bootstrap"] = time.perf_counter()
    final = select_rule(scores, status, levels, tol)
    clock["final"] = time.perf_counter()
    timing = pd.DataFrame(
        [{"experiment": name, "step": f"outer fold {r['fold']}", "n_train": r["n_train"],
          "n_test": r["n_test"], "time_select_s": r["time_select_s"],
          "time_apply_s": r["time_apply_s"], "time_s": r["time_select_s"] + r["time_apply_s"]}
         for r in rules]
        + [{"experiment": name, "step": "steps 2-3: scores M_i(k), all countries and k",
            "time_s": clock["scores"] - clock["start"]},
           {"experiment": name, "step": "step 6: nested CV, all outer folds",
            "time_s": clock["nested_cv"] - clock["scores"]},
           {"experiment": name, "step": f"step 6: bootstrap CIs ({n_boot} resamples)",
            "time_s": clock["bootstrap"] - clock["nested_cv"]},
           {"experiment": name, "step": "step 7: final rule, all countries",
            "time_s": clock["final"] - clock["bootstrap"]},
           {"experiment": name, "step": "total (steps 2-7)",
            "time_s": clock["final"] - clock["start"]}])
    final_df = pd.DataFrame([{"k": final["k"], "level": n, "alpha": a,
                              "threshold": final["thresholds"][n],
                              "TPR_selection": final["train"][n]["TPR"],
                              "FPR_selection": final["train"][n]["FPR"]} for n, a in levels])
    never = [r.iso_code for r in idp.itertuples() if r.status == 1 and last_admissible_day(
        r.duration, r.status, min_lead, getattr(r, "followup", None)) < 0]
    config = pd.DataFrame([{"experiment": name, "min_lead": min_lead, "n_splits": n_splits,
                            "random_state": random_state, "tol": tol, "n_boot": n_boot,
                            **{f"alpha_{n}": a for n, a in levels},
                            "never_detectable_RED": len(never),
                            "never_detectable_iso": " ".join(never),
                            "fold_k": " ".join(str(r["k"]) for r in rules)}])
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        config.to_csv(os.path.join(out_dir, "config.csv"), index=False)
        per_fold.to_csv(os.path.join(out_dir, "nested_cv_per_fold.csv"), index=False)
        pooled.to_csv(os.path.join(out_dir, "nested_cv_pooled.csv"), index=False)
        decisions.to_csv(os.path.join(out_dir, "nested_cv_decisions.csv"), index=False)
        final_df.to_csv(os.path.join(out_dir, "final_rule.csv"), index=False)
        final["table"].to_csv(os.path.join(out_dir, "selection_table_all_countries.csv"), index=False)
        timing.to_csv(os.path.join(out_dir, "timing.csv"), index=False)
    return {"timing": timing, "name": name, "config": config, "rules": rules, "per_fold": per_fold,
            "pooled": pooled, "decisions": decisions, "final": final, "final_df": final_df,
            "scores": scores}
