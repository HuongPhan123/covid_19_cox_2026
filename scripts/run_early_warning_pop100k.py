"""
Early warning system on the 194 countries of the main analysis (pop100k), from the fold models
of scripts/run_loocv_pop100k.py. Outcome labels observed until 31/12/2022 (as in the paper).

Settings (false-alarm caps 30 / 15 / 10 %, minimum lead time L = 30 and L = 15 days):
  1  shared_k     R(t, k), one window k for the three levels (the rule of the paper)
  2  perlevel_k   R(t, k_l), one window per level
  3  horizon      P(RED within 90 / 60 / 30 days) for Advisory / Watch / Warning
Settings 1 and 2 use the survival curves of the paper (stage summaries over the whole stage,
"lookahead"); every setting is also run with covariates known at day t only ("nolookahead").

    python scripts/run_early_warning_pop100k.py
Outputs in results/early_warning_pop100k/<setting>_<mode>_L<L>/ and comparison_performance.csv.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "scripts"))
warnings.filterwarnings("ignore")

from src.imputation import load_stage1, time_independent_table  # noqa: E402
from src.alert_threshold import run_experiment, last_admissible_day, risk_path  # noqa: E402
from src.alert_threshold_perlevel import run_experiment_per_level  # noqa: E402
from src.horizon_alert import run_horizon_experiment, HORIZON_LEVELS  # noqa: E402
from src.landmark_risk import LandmarkRisk  # noqa: E402
from run_loocv_pop100k import prepare_idp_fixed, MIN_POP, END_DATE  # noqa: E402

LABEL_END = "2022-12-31"
OUT = os.path.join(ROOT, "results", "early_warning_pop100k")
MODELS = os.path.join(OUT, "loocv_models")
LEVELS = [("Advisory", 0.30), ("Watch", 0.15), ("Warning", 0.10)]
NAMES = [n for n, _ in LEVELS]
METRICS = ("TPR", "TPR_low", "TPR_high", "FPR", "FPR_low", "FPR_high", "ALT", "ALT_low", "ALT_high",
           "detected", "RED", "false_alarms", "non_RED")


def idp_for(end):
    s = load_stage1(os.path.join(ROOT, "data", "owid.csv"), end, corrections=True)
    pop = s.groupby("iso_code")["population"].first()
    s = s[~s["iso_code"].isin(pop[pop < MIN_POP].index)]
    return prepare_idp_fixed(time_independent_table(s))


def labels():
    idp, ext = idp_for(END_DATE), idp_for(LABEL_END)
    ext = ext.set_index("iso_code").loc[idp["iso_code"], ["duration", "status"]]
    out = idp[["iso_code"]].copy()
    out["followup"] = idp["duration"].to_numpy()
    out["status"] = ext["status"].to_numpy().astype(int)
    out["duration"] = ext["duration"].to_numpy()
    out["relabelled"] = (idp["status"].to_numpy() == 0) & (out["status"].to_numpy() == 1)
    return out


def final_days_shared(idp, risks, res, L):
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


def spacing(final_dec):
    d = final_dec[final_dec["status"] == 1].pivot(index="iso_code", columns="level",
                                                   values="alarm_day")[NAMES]
    full = d.dropna()
    row = {"n_all_three": len(full)}
    for a, b in (("Advisory", "Watch"), ("Watch", "Warning"), ("Advisory", "Warning")):
        g = full[b] - full[a]
        row[f"{a}->{b} median"] = g.median()
        row[f"{a}->{b} same day %"] = 100 * (g == 0).mean()
        row[f"{a}->{b} negative %"] = 100 * (g < 0).mean()
    return row


def main():
    global OUT
    idp = labels()
    idp.to_csv(os.path.join(OUT, "labels.csv"), index=False)
    print("countries", len(idp), "RED", int(idp.status.sum()), "relabelled",
          idp.loc[idp.relabelled, "iso_code"].tolist())
    have = {f[:-4] for f in os.listdir(MODELS) if f.endswith(".pkl")}
    if len(have) < len(idp):                      # partial run (test): separate output folder
        print(f"only {len(have)} of {len(idp)} fold models: partial run")
        idp = idp[idp["iso_code"].isin(have)].reset_index(drop=True)
        OUT = os.path.join(OUT, "_partial_test")
        os.makedirs(OUT, exist_ok=True)
    folds = {i: pd.read_pickle(os.path.join(MODELS, f"{i}.pkl")) for i in idp["iso_code"]}
    cut = json.load(open(os.path.join(ROOT, "results", "main_analysis", "pop100k",
                                      "result.json")))["cutting_points"][0]
    risks = {m: {i: LandmarkRisk(f, cut=cut, lookahead=(m == "lookahead")) for i, f in folds.items()}
             for m in ("lookahead", "nolookahead")}
    # check: look-ahead scores reproduce the saved survival curves
    diff = max(np.abs(risks["lookahead"][i].survival_full(f["curve"]["time"].to_numpy().astype(int))
                      - f["curve"]["survival_probability"].to_numpy()).max() for i, f in folds.items())
    print("max |S_lookahead - saved curve| =", diff)
    perf, space = [], []
    for L in (30, 15):
        for mode in ("lookahead", "nolookahead"):
            R = risks[mode]
            name = f"1_shared_k_{mode}_L{L}"
            res = run_experiment(idp, R, LEVELS, L, out_dir=os.path.join(OUT, name), name=name)
            fin = final_days_shared(idp, R, res, L)
            fin.to_csv(os.path.join(OUT, name, "final_rule_all_countries.csv"), index=False)
            for p in res["pooled"].itertuples():
                perf.append({"setting": "1 shared k", "mode": mode, "L": L, "level": p.level,
                             "k_or_h": res["final"]["k"],
                             "threshold": res["final"]["thresholds"][p.level],
                             **{c: getattr(p, c) for c in METRICS},
                             "fold_k": res["config"]["fold_k"].iloc[0],
                             "never_detectable": res["config"]["never_detectable_iso"].iloc[0]})
            space.append({"setting": "1 shared k", "mode": mode, "L": L, **spacing(fin)})

            name = f"2_perlevel_k_{mode}_L{L}"
            res = run_experiment_per_level(idp, R, LEVELS, L, out_dir=os.path.join(OUT, name),
                                           name=name)
            for p in res["pooled"].itertuples():
                perf.append({"setting": "2 per-level k", "mode": mode, "L": L, "level": p.level,
                             "k_or_h": res["final"]["k"][p.level],
                             "threshold": res["final"]["thresholds"][p.level],
                             **{c: getattr(p, c) for c in METRICS}, "fold_k": res["fold_k"]})
            space.append({"setting": "2 per-level k", "mode": mode, "L": L,
                          **spacing(res["final_decisions"])})

            name = f"3_horizon_{mode}_L{L}"
            res = run_horizon_experiment(idp, R, HORIZON_LEVELS, L, out_dir=os.path.join(OUT, name),
                                         name=name)
            thr = res["final_df"].set_index("level")["threshold"]
            hh = {n: h for n, _, h in HORIZON_LEVELS}
            for p in res["pooled"].itertuples():
                perf.append({"setting": "3 horizon", "mode": mode, "L": L, "level": p.level,
                             "k_or_h": hh[p.level], "threshold": thr[p.level],
                             **{c: getattr(p, c) for c in METRICS}, "fold_k": ""})
            space.append({"setting": "3 horizon", "mode": mode, "L": L,
                          **spacing(res["final_decisions"])})
            print(L, mode, "done", flush=True)
    perf, space = pd.DataFrame(perf), pd.DataFrame(space)
    perf.to_csv(os.path.join(OUT, "comparison_performance.csv"), index=False)
    space.to_csv(os.path.join(OUT, "comparison_spacing.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["setting", "mode", "L", "level", "k_or_h", "threshold", "TPR", "FPR", "ALT", "fold_k"]
    print(perf[cols].round(3).to_string(index=False))
    print(space.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
