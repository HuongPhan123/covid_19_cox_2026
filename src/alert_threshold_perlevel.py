"""
Variant of ``src.alert_threshold`` in which every alert level has its own monitoring window.

Level l (maximal false-alarm rate alpha_l) uses the score R(t, k_l). For each k the threshold
T_l(k) is the conformal order statistic of the non-RED scores M_i(k), exactly as in the shared
rule, but k_l is chosen for level l alone:

    k_l = min{ k in K : TPR_l(k) >= max_k' TPR_l(k') - tol }

instead of maximising the mean TPR of the three levels with one common k. Nested CV, bootstrap
and the final rule are as in ``src.alert_threshold.run_experiment``.
"""
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.model_selection import StratifiedKFold

from .alert_threshold import (TOL, conformal_threshold, score_matrix, risk_path,
                              last_admissible_day, summarize, bootstrap_ci)


def select_rule_per_level(scores: DataFrame, status: pd.Series, levels, tol: float = TOL) -> Dict:
    status = status.reindex(scores.index)
    pos, neg = scores[status == 1], scores[status == 0]
    table, rule = [], {"k": {}, "thresholds": {}, "train": {}}
    for k in scores.columns:
        row = {"k": int(k)}
        for name, alpha in levels:
            thr = conformal_threshold(neg[k].to_numpy(), alpha)
            row[f"T_{name}"] = thr
            row[f"TPR_{name}"] = float((pos[k] > thr).mean())
            row[f"FPR_{name}"] = float((neg[k] > thr).mean())
        table.append(row)
    table = pd.DataFrame(table)
    for name, _ in levels:
        best = table[f"TPR_{name}"].max()
        ch = table[table[f"TPR_{name}"] >= best - tol - 1e-12].sort_values("k").iloc[0]
        rule["k"][name] = int(ch["k"])
        rule["thresholds"][name] = float(ch[f"T_{name}"])
        rule["train"][name] = {"TPR": float(ch[f"TPR_{name}"]), "FPR": float(ch[f"FPR_{name}"])}
    rule["table"] = table
    return rule


def apply_rule_per_level(idp: DataFrame, curves: Dict, scores: DataFrame, rule: Dict,
                         min_lead: int) -> DataFrame:
    out = []
    for r in idp.itertuples():
        last = last_admissible_day(r.duration, r.status, min_lead, getattr(r, "followup", None))
        for name, thr in rule["thresholds"].items():
            k = rule["k"][name]
            alarm = bool(scores.loc[r.iso_code, k] > thr)
            day = np.nan
            if alarm:
                day = int(np.flatnonzero(risk_path(curves[r.iso_code], last, k) > thr)[0])
            lead = float(r.duration - day) if alarm and r.status == 1 else np.nan
            out.append({"iso_code": r.iso_code, "status": int(r.status), "level": name, "k": k,
                        "threshold": thr, "alarm": alarm, "alarm_day": day, "lead_time": lead})
    return pd.DataFrame(out)


def run_experiment_per_level(idp: DataFrame, curves: Dict, levels, min_lead: int,
                             out_dir: Optional[str] = None, name: str = "", n_splits: int = 5,
                             random_state: int = 42, tol: float = TOL, n_boot: int = 2000) -> Dict:
    idp = idp.assign(status=idp["status"].astype(int)).reset_index(drop=True)
    scores = score_matrix(idp, curves, min_lead=min_lead)
    status = idp.set_index("iso_code")["status"]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    per_fold, decisions, fold_k = [], [], []
    for f, (tr, te) in enumerate(skf.split(idp, idp["status"]), 1):
        rule = select_rule_per_level(scores.loc[idp.iloc[tr]["iso_code"]], status, levels, tol)
        dec = apply_rule_per_level(idp.iloc[te], curves, scores, rule, min_lead).assign(fold=f)
        per_fold.append(summarize(dec).assign(fold=f, k=[rule["k"][n] for n, _ in levels],
                                              threshold=[rule["thresholds"][n] for n, _ in levels]))
        decisions.append(dec)
        fold_k.append("/".join(str(rule["k"][n]) for n, _ in levels))
    per_fold = pd.concat(per_fold, ignore_index=True)
    decisions = pd.concat(decisions, ignore_index=True)
    pooled = summarize(decisions).merge(bootstrap_ci(decisions, n_boot=n_boot), on="level")
    final = select_rule_per_level(scores, status, levels, tol)
    final_dec = apply_rule_per_level(idp, curves, scores, final, min_lead)
    final_df = pd.DataFrame([{"level": n, "alpha": a, "k": final["k"][n],
                              "threshold": final["thresholds"][n],
                              "TPR_selection": final["train"][n]["TPR"],
                              "FPR_selection": final["train"][n]["FPR"]} for n, a in levels])
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        per_fold.to_csv(os.path.join(out_dir, "nested_cv_per_fold.csv"), index=False)
        pooled.to_csv(os.path.join(out_dir, "nested_cv_pooled.csv"), index=False)
        decisions.to_csv(os.path.join(out_dir, "nested_cv_decisions.csv"), index=False)
        final_df.to_csv(os.path.join(out_dir, "final_rule.csv"), index=False)
        final_dec.to_csv(os.path.join(out_dir, "final_rule_all_countries.csv"), index=False)
        final["table"].to_csv(os.path.join(out_dir, "selection_table_all_countries.csv"),
                              index=False)
    return {"name": name, "pooled": pooled, "per_fold": per_fold, "decisions": decisions,
            "final": final, "final_df": final_df, "final_decisions": final_dec,
            "fold_k": " ".join(fold_k), "scores": scores}
