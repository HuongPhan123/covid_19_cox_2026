"""Charts of the lead time from each alert level to RED (run scripts/alert_lead_times.py first).

reports/alert_lead_times/lead_times_by_country.png  - one row per warned RED country (L = 30)
reports/alert_lead_times/lead_times_distribution.png - distribution per level, L = 30 and 15
reports/alert_lead_times/lead_times_charts.pdf      - both charts
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "early_warning")
OUT = os.path.join(ROOT, "reports", "alert_lead_times")
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LEVELS = ["Advisory", "Watch", "Warning"]
COL = {"Advisory": "#84b9f3", "Watch": "#257de0", "Warning": "#0f4a96"}   # ordinal blue ramp
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#aaaaaa", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})

def load(L):
    return pd.read_csv(os.path.join(RES, f"alert_lead_times_L{L}.csv"))

# ------------------------------------------------------------------ chart 1: by country
t = load(30)
n_all = len(t)
w = t[t["Advisory_lead_days"].notna()].sort_values("Advisory_lead_days").reset_index(drop=True)
fig1, ax = plt.subplots(figsize=(8.2, 0.13 * len(w) + 1.6))
y = np.arange(len(w))
leads = w[[f"{l}_lead_days" for l in LEVELS]]
ax.hlines(y, leads.min(axis=1), leads.max(axis=1), color="#c8c8c8", lw=1.2, zorder=1)
for lvl in LEVELS:                                   # Warning drawn last, on top
    ax.scatter(w[f"{lvl}_lead_days"], y, s=26, color=COL[lvl], edgecolor="white", linewidth=0.8,
               zorder=3, label=lvl)
ax.set_yticks(y)
ax.set_yticklabels([f"{c}*" if r else c for c, r in zip(w["country"], w["RED_after_study_end"])],
                   fontsize=6.3)
ax.set_ylim(-0.8, len(w) - 0.2)
ax.axvline(30, color=MUTED, ls=":", lw=1)
ax.text(32, len(w) - 1, "minimum lead\ntime 30 days", color=MUTED, fontsize=7, va="top")
ax.set_xlim(0, max(540, leads.max().max() + 15))
ax.set_xticks(range(0, 541, 60))
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("Lead time: days from the alert to the RED transition")
ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
ax.legend(frameon=False, loc="lower right", fontsize=8.5, title="Alert level", title_fontsize=8.5,
          handletextpad=0.3, borderaxespad=1.5)
ax.set_title(f"Lead time of each alert level for the {len(w)} of {n_all} RED countries that were warned "
             f"(L = 30 days)\nsorted by Advisory lead time; * reached RED after 30/06/2022; "
             f"{n_all - len(w)} RED countries received no alert; levels reached on the same day overlap",
             loc="left", fontsize=9.5, color=INK, pad=28)
fig1.tight_layout()
fig1.savefig(os.path.join(OUT, "lead_times_by_country.png"), dpi=200, bbox_inches="tight")

# ------------------------------------------------------------------ chart 2: distribution
fig2, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True, sharex=True,
                          gridspec_kw={"wspace": 0.35})
rng = np.random.default_rng(1)
for ax, L in zip(axes, (30, 15)):
    d = load(L); n = len(d)
    for i, lvl in enumerate(LEVELS):
        v = d[f"{lvl}_lead_days"].dropna().to_numpy(float)
        yi = len(LEVELS) - 1 - i
        ax.scatter(v, yi + rng.uniform(-0.18, 0.18, len(v)), s=12, color=COL[lvl], alpha=0.75,
                   edgecolor="white", linewidth=0.4, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(plt.Rectangle((q1, yi - 0.28), q3 - q1, 0.56, fill=False, ec=INK, lw=1, zorder=3))
        ax.plot([med, med], [yi - 0.28, yi + 0.28], color=INK, lw=2, zorder=4)
        ax.text(1.02, yi, f"median {med:.0f} d\n{len(v)}/{n} warned", va="center", ha="left",
                fontsize=7.5, color=MUTED, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.axvline(L, color=MUTED, ls=":", lw=1)
    ax.set_title(f"Minimum lead time L = {L} days", loc="left", fontsize=9.5, color=INK)
    ax.set_xlim(0, 550); ax.set_xticks(range(0, 541, 90))
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("Days from the alert to the RED transition")
axes[0].set_yticks(range(3)); axes[0].set_yticklabels(LEVELS[::-1])
fig2.suptitle("Lead time of the three alert levels (dots: countries; box: quartiles; bar: median)",
              x=0.01, y=1.06, ha="left", fontsize=10, color=INK)
fig2.savefig(os.path.join(OUT, "lead_times_distribution.png"), dpi=200, bbox_inches="tight")

with PdfPages(os.path.join(OUT, "lead_times_charts.pdf")) as pdf:
    pdf.savefig(fig2, bbox_inches="tight"); pdf.savefig(fig1, bbox_inches="tight")
print("done")
