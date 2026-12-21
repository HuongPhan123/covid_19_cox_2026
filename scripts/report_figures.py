"""Figures for the summary report (figures/report/)."""
import glob, os, pickle, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT); warnings.filterwarnings("ignore")
from src.imputation import load_stage1, time_independent_table
from src.early_warning import prepare_idp

OUT = os.path.join(ROOT, "figures", "report"); os.makedirs(OUT, exist_ok=True)
BLUE, GREY, ORANGE, GREEN, INK, MUTED = "#257de0", "#8a8a8a", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#aaaaaa", "axes.titlelocation": "left", "axes.titlesize": 11,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
# outcome label observed until 31/12/2022 (scripts/run_threshold_relabel.py)
TS = os.path.join(ROOT, "results", "early_warning", "threshold_selection_label_dec2022")

MANUSCRIPT_FIGS = os.path.join(ROOT, "manuscript", "figures")

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    if name in ("fig_tpr_vs_k.png", "fig_nested_cv_performance.png"):
        # manuscript copy: the caption carries the message, so no headline title
        os.makedirs(MANUSCRIPT_FIGS, exist_ok=True)
        if fig._suptitle is not None:
            fig._suptitle.set_visible(False)
        fig.savefig(os.path.join(MANUSCRIPT_FIGS, name), dpi=250, bbox_inches="tight")
    plt.close(fig)

# ---- Fig: hazard ratios, original code vs re-analysis
hr = pd.read_csv(os.path.join(ROOT, "figures", "hazard_ratio_comparison.csv"))
labels = {"people_fully_vaccinated_per_hundred::strata_1": "Fully vaccinated, stage 1",
          "people_fully_vaccinated_per_hundred::strata_2": "Fully vaccinated, stage 2",
          "total_tests_per_thousand::strata_1": "Tests per 1,000, stage 1",
          "total_tests_per_thousand::strata_2": "Tests per 1,000, stage 2",
          "stringency_index::strata_1": "Stringency, stage 1", "stringency_index::strata_2": "Stringency, stage 2",
          "start_date": "Date of first case", "median_age": "Median age", "population": "Population",
          "continent_Africa": "Africa", "continent_Asia": "Asia", "continent_Europe": "Europe",
          "continent_North America": "North America", "continent_South America": "South America",
          "group_Authoritarian": "Authoritarian regime", "group_Full democracy": "Full democracy",
          "group_Hybrid regime": "Hybrid regime", "classification_HIGH-INCOME": "High income",
          "classification_LOW-INCOME": "Low income", "classification_LOWER-MIDDLE INCOME": "Lower-middle income"}
def parse(s):
    if pd.isna(s) or not str(s).strip(): return np.nan, np.nan
    v, p = str(s).split(" (p=")
    return float(v), float(p.rstrip(")"))
rows = []
for _, r in hr.iterrows():
    if r["covariate"] not in labels: continue
    a, pa = parse(r.iloc[1]); b, pb = parse(r.iloc[2])
    rows.append((labels[r["covariate"]], a, pa, b, pb))
rows = rows[::-1]
fig, ax = plt.subplots(figsize=(7.5, 7))
y = np.arange(len(rows))
for i, (lab, a, pa, b, pb) in enumerate(rows):
    ax.plot([a], [i + 0.15], "o", ms=6, mfc=GREY if pa < 0.05 else "white", mec=GREY)
    ax.plot([b], [i - 0.15], "o", ms=6, mfc=BLUE if pb < 0.05 else "white", mec=BLUE)
ax.axvline(1, color="#bbbbbb", lw=1)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(plt.NullLocator()); ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], color=INK)
ax.set_xlabel("Hazard ratio per 1 SD (log scale)")
ax.set_title("Vaccination becomes strongly protective in stage 1 (HR 0.26) after the re-analysis")
ax.plot([], [], "o", mfc=GREY, mec=GREY, label="Original code, 01/2020–06/2024, cuts [240, 1030]")
ax.plot([], [], "o", mfc=BLUE, mec=BLUE, label="Re-analysis, to 30/06/2022, cut [561]")
ax.plot([], [], "o", mfc="white", mec=MUTED, label="Open marker: p ≥ 0.05")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
ax.grid(axis="x", color="#eeeeee")
save(fig, "fig_hazard_ratios.png")

# ---- LOOCV curves
stage1 = load_stage1(os.path.join(ROOT, "data", "owid.csv"), "2022-06-30")
idp = prepare_idp(time_independent_table(stage1)).set_index("iso_code")
curves = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb"))
          for f in glob.glob(os.path.join(ROOT, "results", "early_warning", "loocv", "*.pkl"))}
fig, ax = plt.subplots(figsize=(8, 4.8))
for iso, c in curves.items():
    ev = idp.loc[iso, "status"] == 1
    ax.plot(c["time"], c["survival_probability"], color=ORANGE if ev else BLUE, alpha=0.35, lw=0.8)
for iso, c in curves.items():
    ev = idp.loc[iso, "status"] == 1
    ax.plot(idp.loc[iso, "duration"], c["survival_probability"].iloc[-1], "x" if ev else "o",
            color="#c0392b" if ev else "#1a4f8f", ms=4, mfc="none" if not ev else None)
ax.plot([], [], color=ORANGE, label="Country that reached RED (162)  ×  = RED date")
ax.plot([], [], color=BLUE, label="Censored country (68)  ○  = end of follow-up")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
ax.set_ylim(0, 1.02); ax.set_xlabel("Days since first reported case"); ax.set_ylabel("Predicted P(not yet RED)")
ax.set_title("LOOCV survival curves with MissForest refitted in every fold: C-index 0.813")
ax.grid(color="#eeeeee")
save(fig, "fig_loocv_survival_curves.png")

# ---- TPR vs k for the two retained configurations
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (name, L) in zip(axes, [("exp1_warning10_L30", 30), ("exp2_warning10_L15", 15)]):
    t = pd.read_csv(os.path.join(TS, name, "selection_table_all_countries.csv"))
    fr = pd.read_csv(os.path.join(TS, name, "final_rule.csv"))
    for lvl, col, a in [("Advisory", "#9cc3f0", "30%"), ("Watch", "#5a9be6", "15%"), ("Warning", BLUE, "10%")]:
        ax.plot(t["k"], t[f"TPR_{lvl}"], color=col, lw=2, label=f"{lvl} (FPR cap {a})")
    ax.plot(t["k"], t["mean_TPR"], color=INK, lw=1.2, ls="--", label="Mean of the three levels")
    k = int(fr["k"].iloc[0]); ax.axvline(k, color=MUTED, ls=":", lw=1)
    ax.text(k + 2, 0.03, f"chosen k = {k}", color=MUTED, fontsize=9)
    ax.set_title(f"Minimal lead time L = {L} days"); ax.set_xlabel("Window k (days)"); ax.set_ylim(0, 1)
    ax.grid(color="#eeeeee")
axes[0].set_ylabel("TPR, all 230 countries"); axes[1].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
fig.suptitle("TPR against the window k; chosen k for each configuration",
             x=0.01, ha="left", fontsize=11)
save(fig, "fig_tpr_vs_k.png")

# ---- Nested-CV performance with bootstrap CIs
cfg = [("exp1_warning10_L30", "Warning 10%, L = 30"), ("exp2_warning10_L15", "Warning 10%, L = 15"),
       ("reference_warning05_L30", "Warning 5%, L = 30 (reference)")]
cols = [BLUE, "#7fb0ea", GREY]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
levels = ["Advisory", "Watch", "Warning"]
for j, ((name, lab), col) in enumerate(zip(cfg, cols)):
    p = pd.read_csv(os.path.join(TS, name, "nested_cv_pooled.csv")).set_index("level")
    for ax, m in zip(axes, ["TPR", "FPR"]):
        for i, lvl in enumerate(levels):
            yy = i + (j - 1) * 0.22
            ax.errorbar(p.loc[lvl, m] * 100, yy, xerr=[[100 * (p.loc[lvl, m] - p.loc[lvl, f"{m}_low"])],
                        [100 * (p.loc[lvl, f"{m}_high"] - p.loc[lvl, m])]], fmt="o", color=col, ms=5,
                        capsize=2, lw=1.2, label=lab if i == 0 and m == "TPR" else None)
for ax, m in zip(axes, ["TPR", "FPR"]):
    ax.set_yticks(range(3)); ax.set_yticklabels(levels, color=INK); ax.invert_yaxis()
    ax.set_xlabel(f"{m} on held-out countries (%)"); ax.grid(axis="x", color="#eeeeee"); ax.set_xlim(0, 70)
for i, cap in enumerate([30, 15, 10]):
    axes[1].plot([cap, cap], [i - 0.35, i + 0.35], color=MUTED, ls=":", lw=1)
axes[1].text(31, -0.38, "FPR cap", color=MUTED, fontsize=8)
axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(1.05, -0.18), ncol=3)
fig.suptitle("Nested 5-fold CV on held-out countries (outcome observed until 31/12/2022)",
             x=0.01, ha="left", fontsize=11)
save(fig, "fig_nested_cv_performance.png")
print(sorted(os.listdir(OUT)))
