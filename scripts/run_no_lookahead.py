"""
Early-warning evaluation without look-ahead, for the paper's score and for horizon-based levels.

Variants (each with L = 30 and L = 15 days, FPR caps 30 / 15 / 10 %, labels observed to
31/12/2022 as in results/early_warning/threshold_selection_label_dec2022):

  backward_lookahead    R(t, k), full-stage covariate summaries (the paper; reproduces it)
  backward_nolookahead  R(t, k), covariates known at day t only
  horizon_lookahead     P(RED within 90 / 60 / 30 days), full-stage summaries
  horizon_nolookahead   P(RED within 90 / 60 / 30 days), covariates known at day t only

Needs the fold models of scripts/run_loocv_models.py.

    python scripts/run_no_lookahead.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
warnings.filterwarnings("ignore")

from src.alert_threshold import run_experiment, last_admissible_day, risk_path  # noqa: E402
from src.horizon_alert import run_horizon_experiment, HORIZON_LEVELS  # noqa: E402
from src.landmark_risk import LandmarkRisk  # noqa: E402

EW = os.path.join(ROOT, "results", "early_warning")
MODELS = os.path.join(EW, "loocv_models")
OUT = os.path.join(EW, "no_lookahead")
LEVELS = [("Advisory", 0.30), ("Watch", 0.15), ("Warning", 0.10)]
NAMES = [n for n, _ in LEVELS]


def backward_final_days(idp, risks, res, L):
    k, thr = res["final"]["k"], res["final"]["thresholds"]
    out = []
    for r in idp.itertuples():
        last = last_admissible_day(r.duration, r.status, L, r.followup)
        path = risk_path(risks[r.iso_code], last, k) if last >= 0 else np.array([])
        for n in NAMES:
            hit = np.flatnonzero(path > thr[n])
            day = int(hit[0]) if len(hit) else np.nan
            out.append({"iso_code": r.iso_code, "status": int(r.status), "level": n, "k": k,
                        "threshold": thr[n], "alarm": len(hit) > 0, "alarm_day": day,
                        "lead_time": float(r.duration - day) if len(hit) and r.status == 1
                        else np.nan})
    return pd.DataFrame(out)


def spacing(final_dec, idp, paths_fn):
    """Gaps between first alarm days and persistence of the Advisory alarm (RED countries)."""
    d = final_dec[final_dec["status"] == 1].pivot(index="iso_code", columns="level",
                                                   values="alarm_day")[NAMES]
    lead = final_dec[final_dec["status"] == 1].pivot(index="iso_code", columns="level",
                                                      values="lead_time")[NAMES]
    row = {f"n_{n}": int(d[n].notna().sum()) for n in NAMES}
    row.update({f"median_lead_{n}": lead[n].median() for n in NAMES})
    full = d.dropna()
    row["n_all_three"] = len(full)
    for a, b in (("Advisory", "Watch"), ("Watch", "Warning"), ("Advisory", "Warning")):
        g = (full[b] - full[a])
        row[f"{a}->{b} median"] = g.median()
        row[f"{a}->{b} Q1"], row[f"{a}->{b} Q3"] = g.quantile(0.25), g.quantile(0.75)
        row[f"{a}->{b} same day %"] = 100 * (g == 0).mean()
        row[f"{a}->{b} <=7 d %"] = 100 * (g <= 7).mean()
        row[f"{a}->{b} <=30 d %"] = 100 * (g <= 30).mean()
        row[f"{a}->{b} negative %"] = 100 * (g < 0).mean()
    pers = []
    for iso, day in d["Advisory"].dropna().items():
        p = paths_fn(iso)
        thr = final_dec.query("iso_code == @iso and level == 'Advisory'")["threshold"].iloc[0]
        tail = p[int(day):]
        pers.append((tail > thr).mean())
    row["Advisory persistence median %"] = 100 * np.median(pers)
    row["Advisory persistence >80% of days %"] = 100 * np.mean(np.array(pers) > 0.8)
    return row


def main():
    idp = pd.read_csv(os.path.join(EW, "threshold_selection_label_dec2022", "labels.csv"))
    have = {f[:-4] for f in os.listdir(MODELS) if f.endswith(".pkl")}
    if len(have) < len(idp):
        print(f"only {len(have)} of {len(idp)} fold models available: partial run")
        idp = idp[idp["iso_code"].isin(have)].reset_index(drop=True)
    folds = {iso: pd.read_pickle(os.path.join(MODELS, f"{iso}.pkl")) for iso in idp["iso_code"]}
    risks = {"lookahead": {i: LandmarkRisk(f, lookahead=True) for i, f in folds.items()},
             "nolookahead": {i: LandmarkRisk(f, lookahead=False) for i, f in folds.items()}}
    os.makedirs(OUT, exist_ok=True)
    perf, space = [], []
    for L in (30, 15):
        for mode in ("lookahead", "nolookahead"):
            R = risks[mode]
            # backward score of the paper, k chosen by the rule
            name = f"backward_{mode}_L{L}"
            res = run_experiment(idp, R, LEVELS, L, out_dir=os.path.join(OUT, name), name=name)
            fin = backward_final_days(idp, R, res, L)
            fin.to_csv(os.path.join(OUT, name, "final_rule_all_countries.csv"), index=False)
            k = res["final"]["k"]
            for p in res["pooled"].itertuples():
                perf.append({"variant": f"backward_{mode}", "L": L, "level": p.level,
                             "k_or_h": k, "threshold": res["final"]["thresholds"][p.level],
                             **{c: getattr(p, c) for c in ("TPR", "TPR_low", "TPR_high", "FPR",
                                                           "FPR_low", "FPR_high", "ALT",
                                                           "ALT_low", "ALT_high")},
                             "fold_k": res["config"]["fold_k"].iloc[0]})
            rows = idp.set_index("iso_code")
            space.append({"variant": f"backward_{mode}", "L": L, "k": k, **spacing(
                fin, idp, lambda iso: risk_path(R[iso], last_admissible_day(
                    rows.loc[iso, "duration"], rows.loc[iso, "status"], L,
                    rows.loc[iso, "followup"]), k))})
            # horizon-based levels
            name = f"horizon_{mode}_L{L}"
            hres = run_horizon_experiment(idp, R, HORIZON_LEVELS, L,
                                          out_dir=os.path.join(OUT, name), name=name)
            thr = hres["final_df"].set_index("level")["threshold"]
            for p in hres["pooled"].itertuples():
                perf.append({"variant": f"horizon_{mode}", "L": L, "level": p.level,
                             "k_or_h": dict((n, h) for n, _, h in HORIZON_LEVELS)[p.level],
                             "threshold": thr[p.level],
                             **{c: getattr(p, c) for c in ("TPR", "TPR_low", "TPR_high", "FPR",
                                                           "FPR_low", "FPR_high", "ALT",
                                                           "ALT_low", "ALT_high")},
                             "fold_k": ""})
            space.append({"variant": f"horizon_{mode}", "L": L, "k": "90/60/30", **spacing(
                hres["final_decisions"], idp, lambda iso: hres["paths"][iso]["Advisory"])})
            print(name, "done", flush=True)
    perf = pd.DataFrame(perf)
    space = pd.DataFrame(space)
    perf.to_csv(os.path.join(OUT, "comparison_performance.csv"), index=False)
    space.to_csv(os.path.join(OUT, "comparison_spacing.csv"), index=False)
    pd.set_option("display.width", 250)
    print(perf.round(3).to_string(index=False))
    print(space.round(1).T.to_string())


if __name__ == "__main__":
    main()
