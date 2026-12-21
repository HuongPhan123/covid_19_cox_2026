"""
Alert levels defined by forecast horizons.

Level j has a horizon h_j and a maximal false-alarm rate alpha_j. Its score at day t is the
forward probability P_i(t, h_j) = P(RED in (t, t + h_j] | no RED at t) (see
``src.landmark_risk``), so the levels read as "elevated risk of RED within h_j days".
Everything else follows ``src.alert_threshold``: one score per country and level,
M_i(j) = max of P_i(t, h_j) over the admissible days, conformal threshold on the non-RED
countries, nested stratified CV and country bootstrap. There is no window k to choose.
"""
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.model_selection import StratifiedKFold

from .alert_threshold import conformal_threshold, last_admissible_day, summarize, bootstrap_ci

HORIZON_LEVELS = [("Advisory", 0.30, 90), ("Watch", 0.15, 60), ("Warning", 0.10, 30)]


def _paths(idp: DataFrame, risks: Dict, levels, min_lead: int) -> Dict:
    out = {}
    for r in idp.itertuples():
        last = last_admissible_day(r.duration, r.status, min_lead, getattr(r, "followup", None))
        out[r.iso_code] = {name: (risks[r.iso_code].forward(last, h) if last >= 0 else np.array([]))
                           for name, _, h in levels}
    return out


def _scores(paths: Dict, levels) -> DataFrame:
    return pd.DataFrame({iso: {name: (p[name].max() if len(p[name]) else -np.inf)
                               for name, _, _ in levels} for iso, p in paths.items()}).T


def select_thresholds(scores: DataFrame, status: pd.Series, levels) -> Dict[str, float]:
    neg = scores[status.reindex(scores.index) == 0]
    return {name: conformal_threshold(neg[name].to_numpy(), alpha) for name, alpha, _ in levels}


def apply_thresholds(idp: DataFrame, paths: Dict, scores: DataFrame, thr: Dict, levels) -> DataFrame:
    out = []
    for r in idp.itertuples():
        for name, _, h in levels:
            alarm = bool(scores.loc[r.iso_code, name] > thr[name])
            day = int(np.flatnonzero(paths[r.iso_code][name] > thr[name])[0]) if alarm else np.nan
            lead = float(r.duration - day) if alarm and r.status == 1 else np.nan
            out.append({"iso_code": r.iso_code, "status": int(r.status), "level": name, "h": h,
                        "threshold": thr[name], "alarm": alarm, "alarm_day": day,
                        "lead_time": lead})
    return pd.DataFrame(out)


def run_horizon_experiment(idp: DataFrame, risks: Dict, levels=HORIZON_LEVELS, min_lead: int = 30,
                           out_dir: Optional[str] = None, name: str = "", n_splits: int = 5,
                           random_state: int = 42, n_boot: int = 2000) -> Dict:
    idp = idp.assign(status=idp["status"].astype(int)).reset_index(drop=True)
    status = idp.set_index("iso_code")["status"]
    paths = _paths(idp, risks, levels, min_lead)
    scores = _scores(paths, levels)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    per_fold, decisions = [], []
    for f, (tr, te) in enumerate(skf.split(idp, idp["status"]), 1):
        thr = select_thresholds(scores.loc[idp.iloc[tr]["iso_code"]], status, levels)
        dec = apply_thresholds(idp.iloc[te], paths, scores, thr, levels).assign(fold=f)
        per_fold.append(summarize(dec).assign(fold=f, threshold=[thr[n] for n, _, _ in levels]))
        decisions.append(dec)
    per_fold = pd.concat(per_fold, ignore_index=True)
    decisions = pd.concat(decisions, ignore_index=True)
    pooled = summarize(decisions).merge(bootstrap_ci(decisions, n_boot=n_boot), on="level")
    final_thr = select_thresholds(scores, status, levels)
    final_dec = apply_thresholds(idp, paths, scores, final_thr, levels)
    final_df = pd.DataFrame([{"level": n, "alpha": a, "h": h, "threshold": final_thr[n]}
                             for n, a, h in levels])
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        per_fold.to_csv(os.path.join(out_dir, "nested_cv_per_fold.csv"), index=False)
        pooled.to_csv(os.path.join(out_dir, "nested_cv_pooled.csv"), index=False)
        decisions.to_csv(os.path.join(out_dir, "nested_cv_decisions.csv"), index=False)
        final_df.to_csv(os.path.join(out_dir, "final_rule.csv"), index=False)
        final_dec.to_csv(os.path.join(out_dir, "final_rule_all_countries.csv"), index=False)
    return {"name": name, "per_fold": per_fold, "pooled": pooled, "decisions": decisions,
            "final_df": final_df, "final_decisions": final_dec, "paths": paths}
