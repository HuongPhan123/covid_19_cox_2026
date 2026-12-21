"""
Figures and LaTeX tables of the updated manuscript (manuscript/manuscript_updated_21_12_26.tex).

Inputs (all produced by the other scripts / notebooks of this repository):
  data/*.csv, results/early_warning/loocv/*.pkl, results/early_warning/threshold_selection/*,
  results/early_warning/timing/*.csv
The world map needs the Natural Earth 1:50m countries GeoJSON
(https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson),
passed as the first argument.

    python scripts/manuscript_assets.py /path/to/ne_50m_admin_0_countries.geojson
"""
import glob, json, os, pickle, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.imputation import load_stage1, time_independent_table
from src.early_warning import prepare_idp
from src.study_period import truncate_study_period
from src import alert_threshold as A

END = "2022-06-30"
OUT_FIG = os.path.join(ROOT, "manuscript", "figures")
OUT_TAB = os.path.join(ROOT, "manuscript", "tables")
os.makedirs(OUT_FIG, exist_ok=True); os.makedirs(OUT_TAB, exist_ok=True)
TS = os.path.join(ROOT, "results", "early_warning", "threshold_selection_label_dec2022")


def save(fig, name):
    fig.savefig(os.path.join(OUT_FIG, name), dpi=250, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- data
idp_imp = pd.read_csv(os.path.join(ROOT, "data", "time-independent-variables-MissForest.csv"))
tdp_imp = pd.read_csv(os.path.join(ROOT, "data", "time-dependent-variables-MissForest.csv"))
tdp_s, idp_s = truncate_study_period(tdp_imp, idp_imp, END)
idp_s = idp_s.copy(); idp_s["duration"] = idp_s["duration"] - 1        # days since first case (as in Table 11)

stage1 = load_stage1(os.path.join(ROOT, "data", "owid.csv"), END)
idp_ew = prepare_idp(time_independent_table(stage1)).set_index("iso_code")
curves = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb"))
          for f in glob.glob(os.path.join(ROOT, "results", "early_warning", "loocv", "*.pkl"))}

# ---------------------------------------------------------------- Figure 2: map
EXTRA = {"BES": (-68.25, 12.18), "GIB": (-5.35, 36.14), "GLP": (-61.55, 16.25), "GUF": (-53.1, 3.9),
         "MTQ": (-61.0, 14.64), "MYT": (45.15, -12.83), "OWID_KOS": (20.9, 42.6), "REU": (55.53, -21.12),
         "TKL": (-171.85, -9.2)}
if len(sys.argv) > 1:
    geo = json.load(open(sys.argv[1]))
    coords, patches = dict(EXTRA), []
    for f in geo["features"]:
        p = f["properties"]
        for k in ("ISO_A3", "ADM0_A3", "ISO_A3_EH", "SU_A3", "GU_A3", "BRK_A3"):
            v = p.get(k)
            if v and v != "-99" and v not in coords:
                coords[v] = (p["LABEL_X"], p["LABEL_Y"])
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            patches.append(Polygon(np.asarray(poly[0]), closed=True))
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.add_collection(PatchCollection(patches, facecolor="#e5ecf6", edgecolor="#9aa7b8", linewidth=0.3))
    d = idp_s.assign(lon=idp_s["iso_code"].map(lambda c: coords[c][0]), lat=idp_s["iso_code"].map(lambda c: coords[c][1]))
    size = 6 + 120 * d["duration"] / d["duration"].max()
    cen, ev = d[~d["status"]], d[d["status"]]
    ax.scatter(cen["lon"], cen["lat"], s=size[cen.index], c="#636efa", alpha=0.6, edgecolors="none", label="Censored")
    ax.scatter(ev["lon"], ev["lat"], s=size[ev.index], c="#ef553b", marker="x", linewidths=1.0, label="Event")
    ax.set_xlim(-180, 180); ax.set_ylim(-60, 85); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.legend(title="Event Status", loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    save(fig, "fig2_map.png")

# ---------------------------------------------------------------- Figure 7: LOOCV curves (original style)
fig, ax = plt.subplots(figsize=(9, 6))
for iso, c in curves.items():
    if idp_ew.loc[iso, "status"] == 0:
        ax.plot(c["time"], c["survival_probability"], color="green", lw=0.9, alpha=0.8)
for iso, c in curves.items():
    if idp_ew.loc[iso, "status"] == 1:
        ax.plot(c["time"], c["survival_probability"], color="orange", lw=0.9, alpha=0.8)
for iso, c in curves.items():
    dur, ev = idp_ew.loc[iso, "duration"], idp_ew.loc[iso, "status"] == 1
    s_end = A.survival_on_grid(c, np.array([int(dur)]))[0]
    ax.plot(dur, s_end, "x" if ev else "o", color="red" if ev else "blue", ms=5 if ev else 4)
ax.plot([], [], "x", color="red", label="Event"); ax.plot([], [], "o", color="blue", label="Censored")
ax.plot([], [], color="orange", label="Survival curve of event object")
ax.plot([], [], color="green", label="Survival curve of censor object")
ax.set_xlabel("Time (days)"); ax.set_ylabel("Survival probability"); ax.set_ylim(0, 1.05); ax.set_xlim(0, 950)
ax.grid(alpha=0.4); ax.legend(loc="lower left")
save(fig, "fig7_curves.png")

# ---------------------------------------------------------------- Figure 9: examples
rule = pd.read_csv(os.path.join(TS, "exp1_warning10_L30", "final_rule.csv"))
K = int(rule["k"].iloc[0]); thr = dict(zip(rule["level"], rule["threshold"]))
COL = {"Advisory": "blue", "Watch": "gold", "Warning": "green"}
examples = []
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
for j, (iso, name) in enumerate([("ATG", "Antigua and Barbuda"), ("DEU", "Germany")]):
    c, dur = curves[iso], int(idp_ew.loc[iso, "duration"])
    t = np.arange(0, dur + 1); s = A.survival_on_grid(c, t); r = A.risk_path(c, dur, K)
    last = A.last_admissible_day(dur, 1, 30)
    ax, axr = axes[0, j], axes[1, j]
    ax.plot(t, s, color="orange", label=f"Survival curve of {iso}")
    axr.plot(t, r, color="grey", lw=1.2, label=f"Risk score R(t, {K})")
    for lvl in ("Advisory", "Watch", "Warning"):
        axr.axhline(thr[lvl], color=COL[lvl], ls="--", lw=0.9)
        hit = np.flatnonzero(r[: last + 1] > thr[lvl])
        if len(hit):
            d0 = int(hit[0]); examples.append((name, lvl, d0, dur - d0))
            ax.plot(d0, s[d0], "o", color=COL[lvl], ms=8, mec="k", mew=0.4, label=f"{lvl} day {d0}")
            axr.plot(d0, r[d0], "o", color=COL[lvl], ms=6, mec="k", mew=0.4)
        else:
            examples.append((name, lvl, None, None))
    ax.plot(dur, s[dur], "x", color="red", ms=10, mew=2, label=f"Event (day {dur})")
    axr.axvline(last, color="k", lw=0.6, ls=":")
    ax.set_title(name); ax.grid(alpha=0.4); ax.legend(loc="lower left", fontsize=8)
    axr.set_xlabel("Time (days)"); axr.grid(alpha=0.4)
    if j == 0:
        ax.set_ylabel("Survival probability"); axr.set_ylabel(f"R(t, {K})")
save(fig, "fig9_examples.png")
pd.DataFrame(examples, columns=["country", "level", "alert_day", "lead_time"]).to_csv(
    os.path.join(OUT_TAB, "fig9_examples.csv"), index=False)

# ---------------------------------------------------------------- Table 11 (supplementary): data summary
def ci(x):
    x = pd.Series(x).dropna(); m = x.mean(); h = 1.96 * x.std() / np.sqrt(len(x))
    return f"{m:.2f}", f"({m - h:.2f} -- {m + h:.2f})"

owid = pd.read_csv(os.path.join(ROOT, "data", "owid.csv"), usecols=["iso_code", "population_density"])
dens = owid.groupby("iso_code")["population_density"].first()
I = idp_s.assign(population_density=idp_s["iso_code"].map(dens))
no, yes = I[~I["status"]], I[I["status"]]
rows = []
for col, lab in [("group", None), ("classification", None)]:
    order = (["Authoritarian", "Hybrid regime", "Flawed democracy", "Full democracy"] if col == "group" else
             ["LOW-INCOME", "LOWER-MIDDLE INCOME", "UPPER-MIDDLE-INCOME", "HIGH-INCOME"])
    names = (order if col == "group" else ["Low income", "Lower-middle income", "Upper-middle income", "High income"])
    for o, n in zip(order, names):
        rows.append((n, str((no[col] == o).sum()), str((yes[col] == o).sum()), str((I[col] == o).sum()), None))
q = I["duration"].max() / 4
bounds = [0, q, 2 * q, 3 * q, np.inf]
for p in range(4):
    lo, hi = bounds[p], bounds[p + 1]
    at_risk = I[I["duration"] >= lo]
    ev = at_risk[(at_risk["status"]) & (at_risk["duration"] < hi)]
    lab = (f"Period {p+1} ($<$ {q:.0f} days)" if p == 0 else
           f"Period {p+1} ($>$ {3*q:.0f} days)" if p == 3 else f"Period {p+1} ({lo:.0f}--{hi:.0f} days)")
    rows.append((lab, str(len(at_risk) - len(ev)), str(len(ev)), str(len(at_risk)), None))
for col, lab in [("median_age", "Median age"), ("population_density", "Population density"), ("duration", "Duration")]:
    a, b, c3 = ci(no[col]), ci(yes[col]), ci(I[col])
    rows.append((lab, a[0], b[0], c3[0], (a[1], b[1], c3[1])))
T = tdp_s.assign(final=tdp_s["iso_code"].map(I.set_index("iso_code")["status"]))
T["P"] = np.minimum(((T["days"] - 1) // q).astype(int) + 1, 4)
for col, lab in [("stringency_index", "Stringency index"), ("total_tests_per_thousand", "Total tests"),
                 ("people_fully_vaccinated_per_hundred", "People vaccinated")]:
    for p in range(1, 5):
        g = T[T["P"] == p]
        a = ci(g[~g["final"]][col]); b = ci(g[g["final"]][col]) if g["final"].any() else ("--", "")
        c3 = ci(g[col])
        rows.append((f"{lab}: period {p}", a[0], b[0], c3[0], (a[1], b[1], c3[1])))
with open(os.path.join(OUT_TAB, "table11.tex"), "w") as fh:
    fh.write(f"% generated by scripts/manuscript_assets.py; quarter of study time = {q:.1f} days\n")
    for lab, a, b, c3, sub in rows:
        fh.write(f"{lab} & {a} & {b} & {c3} \\\\\n")
        if sub:
            fh.write(f" & {sub[0]} & {sub[1]} & {sub[2]} \\\\\n")
with open(os.path.join(OUT_TAB, "table11_header.tex"), "w") as fh:
    fh.write(f"No ({len(no)}) & Yes ({len(yes)}) & ALL ({len(I)})")
print("Table 11 quarter =", q, "| countries", len(I), "events", len(yes))
print("examples", examples)
