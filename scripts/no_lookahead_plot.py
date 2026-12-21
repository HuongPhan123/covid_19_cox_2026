"""Spacing of the alert levels in the four variants of scripts/run_no_lookahead.py (L = 30).

    python scripts/no_lookahead_plot.py   ->  reports/no_lookahead/alert_spacing_L30.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "early_warning", "no_lookahead")
OUT = os.path.join(ROOT, "reports", "no_lookahead")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"Advisory": "#84b9f3", "Watch": "#257de0", "Warning": "#0f4a96"}
LEVELS = list(COL)
VARIANTS = [("backward_lookahead", "Paper: R(t, k), full-stage covariates"),
            ("backward_nolookahead", "R(t, k), covariates known at day t"),
            ("horizon_lookahead", "Horizons 90/60/30 d, full-stage covariates"),
            ("horizon_nolookahead", "Horizons 90/60/30 d, covariates known at day t")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#aaaaaa", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
rng = np.random.default_rng(0)
for ax, (a, b) in zip(axes, (("Advisory", "Watch"), ("Watch", "Warning"))):
    for i, (v, label) in enumerate(VARIANTS):
        d = pd.read_csv(os.path.join(RES, f"{v}_L30", "final_rule_all_countries.csv"))
        d = d[d["status"] == 1].pivot(index="iso_code", columns="level", values="alarm_day")
        d = d[LEVELS].dropna()                       # countries with all three alerts
        g = (d[b] - d[a]).to_numpy()
        y = len(VARIANTS) - 1 - i
        ax.boxplot(g, positions=[y], orientation="horizontal", widths=0.5, showfliers=False,
                   medianprops={"color": INK, "lw": 1.5}, boxprops={"color": MUTED},
                   whiskerprops={"color": MUTED}, capprops={"color": MUTED})
        ax.scatter(g, y + rng.uniform(-0.18, 0.18, len(g)), s=9, color=COL[b], alpha=0.75,
                   edgecolor="none", zorder=3)
        ax.text(1.01, y, f"median {np.median(g):.0f} d\nsame day {100 * np.mean(g == 0):.0f}%",
                transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=MUTED)
    ax.set_title(f"{a} → {b}", loc="left", fontsize=9.5, color=INK)
    ax.set_xlabel("days between the first alerts of the two levels")
    ax.set_xlim(-10, 250)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
axes[0].set_yticks(range(len(VARIANTS)))
axes[0].set_yticklabels([lab for _, lab in VARIANTS][::-1])
fig.suptitle("Spacing between alert levels, L = 30 days (RED countries that reached all three levels)",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout(w_pad=7)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "alert_spacing_L30.png"), dpi=200, bbox_inches="tight")
