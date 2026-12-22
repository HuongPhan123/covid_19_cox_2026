"""Population of the study countries and the RED outcome: is a minimum population needed?

    python scripts/population_check_plot.py
      -> reports/population_check/population_check.png, population_cutoffs.csv
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
warnings.filterwarnings("ignore")
from src.imputation import load_stage1, time_independent_table  # noqa: E402

OUT = os.path.join(ROOT, "reports", "population_check")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C_RED, C_NON = "#257de0", "#f47230"          # validated categorical slots (RED / non-RED)
CUTS = [10_000, 50_000, 100_000]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#aaaaaa", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})

t = time_independent_table(load_stage1(os.path.join(ROOT, "data", "owid.csv"), "2022-06-30"))
lab = pd.read_csv(os.path.join(ROOT, "results", "early_warning",
                               "threshold_selection_label_dec2022", "labels.csv"))
d = t[["iso_code", "location", "population"]].merge(lab, on="iso_code")
d["logp"] = np.log10(d["population"])
red, non = d[d["status"] == 1], d[d["status"] == 0]

fig, ax = plt.subplots(3, 1, figsize=(8.5, 9.2), sharex=True,
                       gridspec_kw={"height_ratios": [1.0, 2.0, 1.3], "hspace": 0.28})
rng = np.random.default_rng(1)

# (a) population of every country, by outcome
for y, g, c, name in ((1, red, C_RED, "RED"), (0, non, C_NON, "non-RED")):
    ax[0].scatter(g["logp"], y + rng.uniform(-0.25, 0.25, len(g)), s=12, color=c, alpha=0.8,
                  edgecolor="none")
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels([f"non-RED (n={len(non)})", f"RED (n={len(red)})"])
ax[0].tick_params(axis="y", colors=INK)
ax[0].set_ylim(-0.6, 1.6)
ax[0].set_title("(a) Population of the 230 countries and territories", loc="left", fontsize=9.5,
                color=INK)

# (b) days from first case to RED (RED countries)
ax[1].scatter(red["logp"], red["duration"], s=14, color=C_RED, alpha=0.75, edgecolor="none")
early = red[red["duration"] < 60]
ax[1].scatter(early["logp"], early["duration"], s=36, facecolor="none", edgecolor=INK, lw=0.9)
OFF = {"NIU": (0, 14), "COK": (-22, 26), "SMR": (-12, 44), "AND": (4, 26), "KIR": (8, 12),
       "EST": (6, 10)}
for r in early.itertuples():
    name = r.location + (" (label to be corrected)" if r.iso_code == "EST" else "")
    ax[1].annotate(name, (r.logp, r.duration), xytext=OFF.get(r.iso_code, (5, 6)),
                   textcoords="offset points", fontsize=7, color=INK,
                   arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.5})
for r in d[d["iso_code"].isin(["BWA", "FRO"])].itertuples():
    ax[1].annotate(f"{r.location} (label to be corrected)", (r.logp, r.duration),
                   xytext=(6, 8), textcoords="offset points", fontsize=7, color=MUTED)
ax[1].set_ylabel("days from first case to RED")
ax[1].axhline(30, color=MUTED, ls=":", lw=0.9)
ax[1].text(8.95, 34, "30 days", color=MUTED, fontsize=7, ha="right")
ax[1].set_title("(b) Time to RED (RED countries; circled: RED within 60 days)", loc="left",
                fontsize=9.5, color=INK)

# (c) share of RED countries by population band
edges = [2, 4, np.log10(5e4), 5, 6, 7, 8, 9.2]
labels = ["<10k", "10k–50k", "50k–100k", "100k–1M", "1M–10M", "10M–100M", ">100M"]
for lo, hi, name in zip(edges[:-1], edges[1:], labels):
    g = d[(d["logp"] >= lo) & (d["logp"] < hi)]
    share = g["status"].mean()
    ax[2].bar((lo + hi) / 2, share, width=(hi - lo) * 0.85, color=C_RED, alpha=0.85)
    ax[2].text((lo + hi) / 2, share + 0.03, f"{100 * share:.0f}%\nn={len(g)}", ha="center",
               fontsize=7.2, color=INK)
ax[2].set_ylim(0, 1.25); ax[2].set_yticks([0, 0.5, 1]); ax[2].set_yticklabels(["0%", "50%", "100%"])
ax[2].set_ylabel("share RED")
ax[2].set_title("(c) Share of countries that reached RED, by population", loc="left",
                fontsize=9.5, color=INK)

for a in ax:
    for c in CUTS:
        a.axvline(np.log10(c), color=MUTED, ls="--", lw=0.8)
    a.grid(axis="x", color=GRID, lw=0.6); a.set_axisbelow(True)
minnon = non["population"].min()
ax[0].axvline(np.log10(minnon), color=C_NON, ls=":", lw=1)
ax[0].text(np.log10(minnon) - 0.05, -0.5, f"smallest non-RED country: {minnon / 1e3:.0f}k",
           ha="right", fontsize=7, color=C_NON)
ticks = [3, 4, 5, 6, 7, 8, 9]
ax[2].set_xticks(ticks)
ax[2].set_xticklabels(["1k", "10k", "100k", "1M", "10M", "100M", "1B"])
ax[2].set_xlabel("population (log scale)")
ax[2].set_xlim(2.7, 9.3)
fig.suptitle("Population and the RED outcome (RED = 7-day mean ≥ 250 new cases per million)",
             x=0.01, y=0.99, ha="left", fontsize=10.5, color=INK)
fig.text(0.01, 0.948, "Dashed lines: population 10k / 50k / 100k, where RED needs about 18 / 88 / 175 "
         "new cases in a week", ha="left", fontsize=8, color=MUTED)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "population_check.png"), dpi=200, bbox_inches="tight")

rows = []
for c in [10_000, 30_000, 50_000, 100_000, 300_000, 1_000_000]:
    ex = d[d["population"] < c]
    rows.append({"cutoff": c, "weekly_cases_at_RED_threshold": round(250 * 7 * c / 1e6),
                 "excluded": len(ex), "excluded_RED": int(ex["status"].sum()),
                 "excluded_nonRED": int((ex["status"] == 0).sum()),
                 "remaining": len(d) - len(ex), "remaining_RED": int(red.shape[0] - ex["status"].sum()),
                 "excluded_RED_within_60d": " ".join(ex[(ex.status == 1) & (ex.duration < 60)].iso_code)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "population_cutoffs.csv"), index=False)
d.sort_values("population")[["iso_code", "location", "population", "status", "duration"]].to_csv(
    os.path.join(OUT, "population_by_country.csv"), index=False)
print(pd.DataFrame(rows).to_string(index=False))
