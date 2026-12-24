"""
Figures, tables and numbers of the early warning section of manuscript/manuscript_22_12_25.tex
when the alert levels are defined by prediction horizons (Advisory 90, Watch 60, Warning 30 days;
setting 3 of scripts/run_early_warning_pop100k.py) and the predictions use only the covariates
known at the day of the warning ("nolookahead"). 194 countries with at least 100,000 inhabitants.

    python scripts/manuscript_assets_ews_horizon_t_pop100k.py
Outputs carry the suffix _horizon_t_pop100k; earlier figures and tables (full-stage covariates,
scripts/manuscript_assets_ews_horizon_pop100k.py) are kept.
"""
import glob, json, os, sys, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.alert_threshold import last_admissible_day  # noqa: E402
from src.horizon_alert import run_horizon_experiment, HORIZON_LEVELS  # noqa: E402
from src.landmark_risk import LandmarkRisk  # noqa: E402

RES = os.path.join(ROOT, "results", "early_warning_pop100k")
MODELS = os.path.join(RES, "loocv_models")
OUT_FIG, OUT_TAB = os.path.join(ROOT, "manuscript", "figures"), os.path.join(ROOT, "manuscript", "tables")
LEVELS = ["Advisory", "Watch", "Warning"]
ALPHA = {"Advisory": 30, "Watch": 15, "Warning": 10}
HOR = {n: h for n, _, h in HORIZON_LEVELS}
COL = {"Advisory": "blue", "Watch": "gold", "Warning": "green"}
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
MODE, SUF = "nolookahead", "_horizon_t_pop100k"


def save(fig, name):
    fig.savefig(os.path.join(OUT_FIG, name), dpi=250, bbox_inches="tight"); plt.close(fig)


def pooled(mode, L):
    return pd.read_csv(os.path.join(RES, f"3_horizon_{mode}_L{L}", "nested_cv_pooled.csv")).set_index("level")


lab = pd.read_csv(os.path.join(RES, "labels.csv"))
folds = {i: pd.read_pickle(os.path.join(MODELS, f"{i}.pkl")) for i in lab["iso_code"]}
cut = int(np.ravel(next(iter(folds.values()))["cut"])[0])
risks = {MODE: {i: LandmarkRisk(f, cut=cut, lookahead=False) for i, f in folds.items()}}
num = {}

# ------------------------------------------------ timing of the selection (re-run, outputs to scratch)
tmp = os.path.join(RES, "_timing_horizon_t")
for L in (30, 15):
    t0 = time.perf_counter()
    run_horizon_experiment(lab, risks[MODE], HORIZON_LEVELS, L, out_dir=tmp, name=f"timing_L{L}")
    num[f"select_time_L{L}"] = time.perf_counter() - t0

# ------------------------------------------------ scores M_i per level (covariates known at t, L = 30)
rows = []
for r in lab.itertuples():
    last = last_admissible_day(r.duration, r.status, 30, r.followup)
    for n in LEVELS:
        m = risks[MODE][r.iso_code].forward(last, HOR[n]).max() if last >= 0 else np.nan
        rows.append({"iso_code": r.iso_code, "status": r.status, "level": n, "M": m})
sc = pd.DataFrame(rows)
sc.to_csv(os.path.join(RES, f"3_horizon_{MODE}_L30", "scores_all_countries.csv"), index=False)
thr = pd.read_csv(os.path.join(RES, f"3_horizon_{MODE}_L30", "final_rule.csv")).set_index("level")["threshold"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
bins = np.linspace(0, 1, 26)
for ax, n in zip(axes, LEVELS):
    d = sc[sc.level == n].dropna()
    ax.hist(d.loc[d.status == 1, "M"], bins=bins, color="#f47230", alpha=0.65, label="RED (131; Kiribati has no admissible day)")
    ax.hist(d.loc[d.status == 0, "M"], bins=bins, color=BLUE, alpha=0.65, label="non-RED (62)")
    ax.axvline(thr[n], color=INK, ls="--", lw=1)
    ax.text(thr[n] + 0.02, ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] > 1 else 1, f"T = {thr[n]:.3f}", fontsize=8.5)
    ax.set_title(f"{n}: max P(t, {HOR[n]})", loc="left", fontsize=10)
    ax.set_xlabel("Highest score over the admissible days"); ax.grid(axis="y", color="#eeeeee")
axes[0].set_ylabel("Number of countries")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
save(fig, f"fig_scores{SUF}.png")

# ------------------------------------------------ nested-CV performance
CFG = [(MODE, 30, "L = 30 days", BLUE), (MODE, 15, "L = 15 days", "#f47230")]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for j, (m, L, lab_, col) in enumerate(CFG):
    p = pooled(m, L)
    for ax, met in zip(axes, ["TPR", "FPR"]):
        for i, lvl in enumerate(LEVELS):
            yy = i + (j - 0.5) * 0.22
            ax.errorbar(p.loc[lvl, met] * 100, yy,
                        xerr=[[100 * (p.loc[lvl, met] - p.loc[lvl, f"{met}_low"])],
                              [100 * (p.loc[lvl, f"{met}_high"] - p.loc[lvl, met])]],
                        fmt="o", color=col, ms=5, capsize=2, lw=1.2, label=lab_ if (i == 0 and met == "TPR") else None)
for ax, met in zip(axes, ["TPR", "FPR"]):
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{l}\n(h = {HOR[l]} days)" for l in LEVELS], color=INK)
    ax.set_xlabel(f"{met} on held-out countries (%)"); ax.grid(axis="x", color="#eeeeee"); ax.set_xlim(0, 100)
axes[0].invert_yaxis()
for i, cap in enumerate([30, 15, 10]):
    axes[1].plot([cap, cap], [i - 0.4, i + 0.4], color=MUTED, ls=":", lw=1)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
save(fig, f"fig_nested_cv{SUF}.png")


# ------------------------------------------------ tables
def cell(p, lvl, m, pct=True):
    f = 100 if pct else 1
    v, lo, hi = p.loc[lvl, m] * f, p.loc[lvl, f"{m}_low"] * f, p.loc[lvl, f"{m}_high"] * f
    return f"{v:.1f} ({lo:.1f}--{hi:.1f})" if pct else f"{v:.0f} ({lo:.0f}--{hi:.0f})"


rows = []
for m in (MODE,):
    for L in (30, 15):
        p = pooled(m, L)
        for n, lvl in enumerate(LEVELS):
            c2 = f"\\multirow{{3}}{{*}}{{$L = {L}$ days}}" if n == 0 else ""
            rows.append(f"{c2} & {lvl} ({HOR[lvl]} days, {ALPHA[lvl]}\\%) & {cell(p, lvl, 'TPR')} & "
                        f"{cell(p, lvl, 'FPR')} & {cell(p, lvl, 'ALT', pct=False)}\\\\")
        rows.append("\\midrule")
open(os.path.join(OUT_TAB, f"tab_ews{SUF}.tex"), "w").write("\n".join(rows[:-1]) + "\n")

pf = pd.read_csv(os.path.join(RES, f"3_horizon_{MODE}_L30", "nested_cv_per_fold.csv"))
rows = []
for f in range(1, 6):
    d = pf[pf.fold == f].set_index("level")
    rows.append(" & ".join([str(f), f"{int(d.RED.iloc[0])} / {int(d.non_RED.iloc[0])}"]
                           + [f"{d.loc[l, 'threshold']:.3f}" for l in LEVELS]
                           + [f"{100 * d.loc[l, 'TPR']:.1f} / {100 * d.loc[l, 'FPR']:.1f}" for l in LEVELS]) + "\\\\")
open(os.path.join(OUT_TAB, f"tab_folds{SUF}.tex"), "w").write("\n".join(rows) + "\n")

# ------------------------------------------------ numbers
for m in (MODE,):
    for L in (30, 15):
        d = os.path.join(RES, f"3_horizon_{m}_L{L}")
        fin = pd.read_csv(os.path.join(d, "final_rule_all_countries.csv"))
        num[f"{m}_L{L}"] = {"pooled": pooled(m, L).round(4).reset_index().to_dict("records"),
                            "final": pd.read_csv(os.path.join(d, "final_rule.csv")).to_dict("records"),
                            "relabelled": fin[fin.iso_code.isin(["CHN", "FSM", "GTM"])][
                                ["iso_code", "level", "alarm", "lead_time"]].to_dict("records")}
sp = pd.read_csv(os.path.join(RES, "comparison_spacing.csv"))
num["spacing"] = sp[(sp.setting == "3 horizon") & (sp["mode"] == MODE)].round(2).to_dict("records")

# ------------------------------------------------ Japan example
EX = "JPN"
r1 = lab.set_index("iso_code").loc[EX]
dur = int(r1.duration); last = last_admissible_day(dur, 1, 30, int(r1.followup))
risk = risks[MODE][EX]
t = np.arange(0, dur + 1)
sfull = risk.survival_full(t)
ex = []
fig, axes = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
axes[0].plot(t, sfull, color="grey", lw=1, ls="--", label="Curve with the covariates known at the end of follow-up")
for lvl in LEVELS:
    p = risk.forward(last, HOR[lvl])
    axes[1].plot(np.arange(last + 1), p, color=COL[lvl], lw=1.2, label=f"P(t, {HOR[lvl]})")
    axes[1].axhline(thr[lvl], color=COL[lvl], ls="--", lw=0.9)
    hit = np.flatnonzero(p > thr[lvl])
    if len(hit):
        d0 = int(hit[0]); ex.append((lvl, d0, dur - d0))
        u = np.arange(0, min(d0 + HOR[lvl], dur) + 1)
        su = np.exp(-risk._H(np.full_like(u, d0), u))          # curve predicted on day d0
        axes[0].plot(u, su, color=COL[lvl], lw=1.3, label=f"Curve predicted on day {d0} ({lvl})")
        axes[0].plot(d0, su[d0], "o", color=COL[lvl], ms=8, mec="k", mew=0.5)
        axes[0].plot(u[-1], su[-1], "|", color=COL[lvl], ms=12, mew=1.5)
        axes[1].plot(d0, p[d0], "o", color=COL[lvl], ms=6, mec="k", mew=0.4)
axes[0].plot(dur, sfull[dur], "x", color="red", ms=10, mew=2, label=f"Event (day {dur})")
axes[1].axvline(last, color="k", lw=0.6, ls=":")
for ax in axes:
    ax.grid(alpha=0.4)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2)
axes[0].set_ylabel("Survival probability")
axes[1].set_ylabel("P(t, h)"); axes[1].legend(loc="upper left", fontsize=8); axes[1].set_xlabel("Time (days)")
save(fig, f"fig9_examples{SUF}.png")
num["example"] = {"iso": EX, "duration": dur, "alerts": ex}

json.dump(num, open(os.path.join(OUT_TAB, f"ews_numbers{SUF}.json"), "w"), indent=1, default=float)
print(json.dumps({k: num[k] for k in ("select_time_L30", "select_time_L15", "spacing", "example")}, indent=1, default=float))
