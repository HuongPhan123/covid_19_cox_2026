"""
Figures, tables and numbers of the early warning section of manuscript/manuscript_22_12_25.tex
(194 countries with at least 100,000 inhabitants).

Inputs: results/early_warning_pop100k/ (scripts/run_loocv_pop100k.py and
scripts/run_early_warning_pop100k.py). Outputs carry the suffix _pop100k, so the figures and
tables of the previous data set are kept.

    python scripts/manuscript_assets_ews_pop100k.py [results_dir] [output_dir]
"""
import glob, json, os, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.early_warning import c_index, brier_scores  # noqa: E402
from src.alert_threshold import last_admissible_day  # noqa: E402
from src.landmark_risk import LandmarkRisk  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "early_warning_pop100k")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "manuscript")
OUT_FIG, OUT_TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
os.makedirs(OUT_FIG, exist_ok=True); os.makedirs(OUT_TAB, exist_ok=True)
MODELS = os.path.join(ROOT, "results", "early_warning_pop100k", "loocv_models")
LEVELS = ["Advisory", "Watch", "Warning"]
ALPHA = {"Advisory": 30, "Watch": 15, "Warning": 10}
HOR = {"Advisory": 90, "Watch": 60, "Warning": 30}
COL = {"Advisory": "blue", "Watch": "gold", "Warning": "green"}
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def save(fig, name):
    fig.savefig(os.path.join(OUT_FIG, name), dpi=250, bbox_inches="tight"); plt.close(fig)


lab = pd.read_csv(os.path.join(RES, "labels.csv"))
folds = {os.path.basename(f)[:-4]: pd.read_pickle(f) for f in glob.glob(os.path.join(MODELS, "*.pkl"))}
lab = lab[lab["iso_code"].isin(folds)].reset_index(drop=True)
curves = {i: folds[i]["curve"] for i in lab["iso_code"]}
num = {"n": len(lab), "n_red_dec": int(lab.status.sum()), "n_nonred_dec": int((1 - lab.status).sum()),
       "relabelled": lab.loc[lab.relabelled, "iso_code"].tolist()}

# ------------------------------------------------ LOOCV C-index / Brier (labels of 30/06/2022)
jun = pd.DataFrame({"iso_code": lab["iso_code"], "duration": lab["followup"],
                    "status": (lab["status"].astype(bool) & ~lab["relabelled"]).astype(int)})
b = brier_scores(jun, curves)
num.update({"c_index": c_index(jun, curves), "brier": float(b.mean()),
            "n_red_jun": int(jun.status.sum())})

# ------------------------------------------------ computation time
tt = pd.Series({i: f["time_total"] for i, f in folds.items()})
ti = pd.Series({i: f["time_imputation"] for i, f in folds.items()})
num.update({"time_mean": tt.mean(), "time_sd": tt.std(), "time_min": tt.min(), "time_max": tt.max(),
            "time_sum_h": tt.sum() / 3600, "imp_mean": ti.mean(), "imp_share": ti.sum() / tt.sum(),
            "cox_mean": (tt - ti).mean()})
sel_t = {}
for L in (30, 15):
    t = pd.read_csv(os.path.join(RES, f"1_shared_k_lookahead_L{L}", "timing.csv"))
    sel_t[L] = (t.loc[t.step.str.startswith("outer"), "time_s"].mean(), t["time_s"].sum())
num["select_time"] = sel_t

# ------------------------------------------------ Figure: LOOCV curves
idx = jun.set_index("iso_code")
fig, ax = plt.subplots(figsize=(9, 6))
for ev, col in ((0, "green"), (1, "orange")):
    for iso, c in curves.items():
        if idx.loc[iso, "status"] == ev:
            ax.plot(c["time"], c["survival_probability"], color=col, lw=0.9, alpha=0.8)
for iso, c in curves.items():
    dur, ev = int(idx.loc[iso, "duration"]), idx.loc[iso, "status"] == 1
    s_end = c.loc[c["time"] <= dur, "survival_probability"].iloc[-1]
    ax.plot(dur, s_end, "x" if ev else "o", color="red" if ev else "blue", ms=5 if ev else 4)
ax.plot([], [], "x", color="red", label="Event"); ax.plot([], [], "o", color="blue", label="Censored")
ax.plot([], [], color="orange", label="Survival curve of event object")
ax.plot([], [], color="green", label="Survival curve of censor object")
ax.set_xlabel("Time (days)"); ax.set_ylabel("Survival probability"); ax.set_ylim(0, 1.05)
ax.set_xlim(0, 950); ax.grid(alpha=0.4); ax.legend(loc="lower left")
save(fig, "fig7_curves_pop100k.png")

# ------------------------------------------------ Figure: TPR against k (setting 1, look-ahead)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, L in zip(axes, (30, 15)):
    d = os.path.join(RES, f"1_shared_k_lookahead_L{L}")
    t = pd.read_csv(os.path.join(d, "selection_table_all_countries.csv"))
    k = int(pd.read_csv(os.path.join(d, "final_rule.csv"))["k"].iloc[0])
    for lvl, col in zip(LEVELS, ["#9cc3f0", "#5a9be6", BLUE]):
        ax.plot(t["k"], t[f"TPR_{lvl}"], color=col, lw=2, label=f"{lvl} (FPR cap {ALPHA[lvl]}%)")
    ax.plot(t["k"], t["mean_TPR"], color=INK, lw=1.2, ls="--", label="Mean of the three levels")
    ax.axvline(k, color=MUTED, ls=":", lw=1); ax.text(k + 2, 0.03, f"chosen k = {k}", color=MUTED, fontsize=9)
    ax.set_title(f"Minimum lead time L = {L} days", loc="left", fontsize=11)
    ax.set_xlabel("Window k (days)"); ax.set_ylim(0, 1); ax.grid(color="#eeeeee")
axes[0].set_ylabel(f"TPR, all {len(lab)} countries")
axes[1].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
save(fig, "fig_tpr_vs_k_pop100k.png")


# ------------------------------------------------ Figure: nested-CV performance, settings compared
def pooled(setting, mode, L):
    return pd.read_csv(os.path.join(RES, f"{setting}_{mode}_L{L}", "nested_cv_pooled.csv")).set_index("level")


CFG = [("1_shared_k", "lookahead", "1 shared k", BLUE), ("2_perlevel_k", "lookahead", "2 per-level k", "#9b59b6"),
       ("3_horizon", "lookahead", "3 horizon", "#f47230"), ("1_shared_k", "nolookahead", "1 shared k, no look-ahead", "#7fb0ea"),
       ("3_horizon", "nolookahead", "3 horizon, no look-ahead", "#f7b08a")]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
for r, L in enumerate((30, 15)):
    for j, (s, m, lab_, col) in enumerate(CFG):
        p = pooled(s, m, L)
        for ax, met in zip(axes[r], ["TPR", "FPR"]):
            for i, lvl in enumerate(LEVELS):
                yy = i + (j - 2) * 0.15
                ax.errorbar(p.loc[lvl, met] * 100, yy,
                            xerr=[[100 * (p.loc[lvl, met] - p.loc[lvl, f"{met}_low"])],
                                  [100 * (p.loc[lvl, f"{met}_high"] - p.loc[lvl, met])]],
                            fmt="o", color=col, ms=4, capsize=2, lw=1,
                            label=lab_ if (i == 0 and met == "TPR" and r == 0) else None)
    for ax, met in zip(axes[r], ["TPR", "FPR"]):
        ax.set_yticks(range(3)); ax.set_yticklabels(LEVELS, color=INK); ax.set_xlim(0, 100)
        ax.grid(axis="x", color="#eeeeee"); ax.set_title(f"{met}, L = {L} days", loc="left", fontsize=10)
    for i, cap in enumerate([30, 15, 10]):
        axes[r, 1].plot([cap, cap], [i - 0.4, i + 0.4], color=MUTED, ls=":", lw=1)
axes[0, 0].invert_yaxis()
for ax in axes[1]:
    ax.set_xlabel("% of held-out countries")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
fig.subplots_adjust(hspace=0.4)
save(fig, "fig_nested_cv_performance_pop100k.png")

# ------------------------------------------------ tables
def cell(p, lvl, m, pct=True, nd=1):
    f = 100 if pct else 1
    v, lo, hi = p.loc[lvl, m] * f, p.loc[lvl, f"{m}_low"] * f, p.loc[lvl, f"{m}_high"] * f
    if pct:
        return f"{v:.1f} ({lo:.1f}--{hi:.1f})"
    return f"{v:.0f} ({lo:.0f}--{hi:.0f})"


rows = []
for L in (30, 15):
    p = pooled("1_shared_k", "lookahead", L)
    for n, lvl in enumerate(LEVELS):
        first = f"\\multirow{{3}}{{*}}{{$L = {L}$ days}}" if n == 0 else ""
        rows.append(f"{first} & {lvl} ({ALPHA[lvl]}\\%) & {cell(p, lvl, 'TPR')} & {cell(p, lvl, 'FPR')} & "
                    f"{cell(p, lvl, 'ALT', pct=False)}\\\\")
    rows.append("\\midrule")
open(os.path.join(OUT_TAB, "tab_ews_pop100k.tex"), "w").write("\n".join(rows[:-1]) + "\n")

NAME = {"1_shared_k": "1. Shared window $k$", "2_perlevel_k": "2. Window $k_\\ell$ per level",
        "3_horizon": "3. Horizon $h_\\ell$"}
rows = []
for L in (30, 15):
    for m, mname in (("lookahead", "full-stage covariates"), ("nolookahead", "covariates known at $t$")):
        for s in ("1_shared_k", "2_perlevel_k", "3_horizon"):
            p = pooled(s, m, L)
            d = os.path.join(RES, f"{s}_{m}_L{L}")
            fr = pd.read_csv(os.path.join(d, "final_rule.csv")).set_index("level")
            if s == "3_horizon":
                win = "90 / 60 / 30"
            elif s == "1_shared_k":
                win = str(int(fr["k"].iloc[0]))
            else:
                win = " / ".join(str(int(fr.loc[l, "k"])) for l in LEVELS)
            tpr = " / ".join(f"{100 * p.loc[l, 'TPR']:.1f}" for l in LEVELS)
            fpr = " / ".join(f"{100 * p.loc[l, 'FPR']:.1f}" for l in LEVELS)
            alt = " / ".join(f"{p.loc[l, 'ALT']:.0f}" for l in LEVELS)
            rows.append(f"{L} & {NAME[s]} & {mname} & {win} & {tpr} & {fpr} & {alt}\\\\")
        rows.append("\\midrule" if m == "lookahead" else "\\midrule\\midrule")
open(os.path.join(OUT_TAB, "tab_ews_settings_pop100k.tex"), "w").write("\n".join(rows[:-1]) + "\n")

rows = []
pf = {L: pd.read_csv(os.path.join(RES, f"1_shared_k_lookahead_L{L}", "nested_cv_per_fold.csv")) for L in (30, 15)}
for f in range(1, 6):
    cells = [str(f)]
    for L in (30, 15):
        w = pf[L][(pf[L].fold == f) & (pf[L].level == "Warning")].iloc[0]
        cells += [str(int(w.k)), f"{100 * w.TPR:.1f} / {100 * w.FPR:.1f}"]
    rows.append(" & ".join(cells) + "\\\\")
open(os.path.join(OUT_TAB, "tab_folds_pop100k.tex"), "w").write("\n".join(rows) + "\n")
num["fold_sizes"] = pf[30][pf[30].level == "Warning"][["RED", "non_RED"]].to_dict("records")

# ------------------------------------------------ numbers used in the text
for L in (30, 15):
    for s in ("1_shared_k", "2_perlevel_k", "3_horizon"):
        for m in ("lookahead", "nolookahead"):
            d = os.path.join(RES, f"{s}_{m}_L{L}")
            num[f"{s}_{m}_L{L}"] = {"pooled": pooled(s, m, L).round(4).reset_index().to_dict("records"),
                                   "final": pd.read_csv(os.path.join(d, "final_rule.csv")).to_dict("records")}
            fin = pd.read_csv(os.path.join(d, "final_rule_all_countries.csv"))
            rl = fin[fin.iso_code.isin(num["relabelled"])]
            num[f"{s}_{m}_L{L}"]["relabelled"] = rl[["iso_code", "level", "alarm", "lead_time"]].to_dict("records")
cfg = pd.read_csv(os.path.join(RES, "1_shared_k_lookahead_L30", "config.csv")).iloc[0]
num["never_detectable_L30"] = cfg["never_detectable_iso"]
num["never_detectable_L15"] = pd.read_csv(os.path.join(RES, "1_shared_k_lookahead_L15", "config.csv")).iloc[0]["never_detectable_iso"]
early = lab[(lab.status == 1) & (lab.duration < 30)][["iso_code", "duration"]]
num["red_within_30"] = early.to_dict("records")

# ------------------------------------------------ Figure: example country, settings 1 and 3
EX = os.environ.get("EWS_EXAMPLE", "JPN")
f = folds[EX]; r1 = lab.set_index("iso_code").loc[EX]
dur, last = int(r1.duration), last_admissible_day(int(r1.duration), 1, 30, int(r1.followup))
risk = LandmarkRisk(f, cut=int(np.ravel(f["cut"])[0]), lookahead=True)
rule1 = pd.read_csv(os.path.join(RES, "1_shared_k_lookahead_L30", "final_rule.csv"))
K = int(rule1["k"].iloc[0]); thr1 = dict(zip(rule1["level"], rule1["threshold"]))
rule3 = pd.read_csv(os.path.join(RES, "3_horizon_lookahead_L30", "final_rule.csv"))
thr3 = dict(zip(rule3["level"], rule3["threshold"]))
t = np.arange(0, dur + 1)
s = risk.survival_full(t)
ex = []
fig, axes = plt.subplots(3, 1, figsize=(7.5, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
axes[0].plot(t, s, color="orange", label=f"Survival curve of {EX}")
r = risk.risk(last, K)
axes[1].plot(np.arange(last + 1), r, color="grey", lw=1.2)
for lvl in LEVELS:
    axes[1].axhline(thr1[lvl], color=COL[lvl], ls="--", lw=0.9)
    hit = np.flatnonzero(r > thr1[lvl])
    if len(hit):
        d0 = int(hit[0]); ex.append(("1 shared k", lvl, d0, dur - d0))
        axes[0].plot(d0, s[d0], "o", color=COL[lvl], ms=8, mec="k", mew=0.4, label=f"{lvl} (setting 1) day {d0}")
        axes[1].plot(d0, r[d0], "o", color=COL[lvl], ms=6, mec="k", mew=0.4)
    else:
        ex.append(("1 shared k", lvl, None, None))
for lvl in LEVELS:
    p = risk.forward(last, HOR[lvl])
    axes[2].plot(np.arange(last + 1), p, color=COL[lvl], lw=1.2, label=f"P(t, {HOR[lvl]})")
    axes[2].axhline(thr3[lvl], color=COL[lvl], ls="--", lw=0.9)
    hit = np.flatnonzero(p > thr3[lvl])
    if len(hit):
        d0 = int(hit[0]); ex.append(("3 horizon", lvl, d0, dur - d0))
        axes[0].plot(d0, s[d0], "s", color=COL[lvl], ms=7, mec="k", mew=0.4, label=f"{lvl} (setting 3) day {d0}")
        axes[2].plot(d0, p[d0], "s", color=COL[lvl], ms=6, mec="k", mew=0.4)
    else:
        ex.append(("3 horizon", lvl, None, None))
axes[0].plot(dur, s[dur], "x", color="red", ms=10, mew=2, label=f"Event (day {dur})")
for ax in axes[1:]:
    ax.axvline(last, color="k", lw=0.6, ls=":"); ax.grid(alpha=0.4)
axes[0].grid(alpha=0.4); axes[0].legend(loc="lower left", fontsize=7.5); axes[0].set_ylabel("Survival probability")
axes[1].set_ylabel(f"R(t, {K})"); axes[2].set_ylabel("P(t, h)"); axes[2].legend(loc="upper left", fontsize=7.5)
axes[2].set_xlabel("Time (days)")
save(fig, "fig9_examples_pop100k.png")
num["example"] = {"iso": EX, "duration": dur, "alerts": ex}

json.dump(num, open(os.path.join(OUT_TAB, "ews_numbers_pop100k.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in num.items() if not k.startswith(("1_", "2_", "3_"))}, indent=1, default=float))
