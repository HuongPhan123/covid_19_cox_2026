"""
Figures and tables of manuscript/manuscript_22_12_25.tex that depend on the data set of the main
analysis (results/main_analysis/pop100k: corrected labels, countries with at least 100,000
inhabitants). New file names; the files of the previous version are kept.

    python scripts/manuscript_assets_pop100k.py /path/to/ne_50m_admin_0_countries.geojson
"""
import json
import os
import shutil
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "main_analysis", "pop100k")
FIG = os.path.join(ROOT, "manuscript", "figures")
TAB = os.path.join(ROOT, "manuscript", "tables")
SUFFIX = "_pop100k"

idp = pd.read_csv(os.path.join(RES, "time-independent-variables.csv"))
tdp = pd.read_csv(os.path.join(RES, "time-dependent-variables-MissForest.csv"))
idp["status"] = idp["status"].astype(bool)
idp["duration"] = idp["duration"] - 1                  # days since the first case (as in Table 11)

# ------------------------------------------------------------------ map
EXTRA = {"BES": (-68.25, 12.18), "GIB": (-5.35, 36.14), "GLP": (-61.55, 16.25), "GUF": (-53.1, 3.9),
         "MTQ": (-61.0, 14.64), "MYT": (45.15, -12.83), "OWID_KOS": (20.9, 42.6), "REU": (55.53, -21.12),
         "TKL": (-171.85, -9.2)}
geo = json.load(open(sys.argv[1]))
coords, patches = dict(EXTRA), []
for f in geo["features"]:
    p = f["properties"]
    for k in ("ISO_A3", "ADM0_A3", "ISO_A3_EH", "SU_A3", "GU_A3", "BRK_A3"):
        v = p.get(k)
        if v and v != "-99" and v not in coords:
            coords[v] = (p["LABEL_X"], p["LABEL_Y"])
    g = f["geometry"]
    for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
        patches.append(Polygon(np.asarray(poly[0]), closed=True))
fig, ax = plt.subplots(figsize=(11, 5.6))
ax.add_collection(PatchCollection(patches, facecolor="#e5ecf6", edgecolor="#9aa7b8", linewidth=0.3))
d = idp.assign(lon=idp["iso_code"].map(lambda c: coords[c][0]),
               lat=idp["iso_code"].map(lambda c: coords[c][1]))
size = 6 + 120 * d["duration"] / d["duration"].max()
cen, ev = d[~d["status"]], d[d["status"]]
ax.scatter(cen["lon"], cen["lat"], s=size[cen.index], c="#636efa", alpha=0.6, edgecolors="none",
           label="Censored")
ax.scatter(ev["lon"], ev["lat"], s=size[ev.index], c="#ef553b", marker="x", linewidths=1.0,
           label="Event")
ax.set_xlim(-180, 180); ax.set_ylim(-60, 85); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(title="Event Status", loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
fig.savefig(os.path.join(FIG, f"fig2_map{SUFFIX}.png"), dpi=250, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Table 11
def ci(x):
    x = pd.Series(x).dropna(); m = x.mean(); h = 1.96 * x.std() / np.sqrt(len(x))
    return f"{m:.2f}", f"({m - h:.2f} -- {m + h:.2f})"


owid = pd.read_csv(os.path.join(ROOT, "data", "owid.csv"), usecols=["iso_code", "population_density"])
dens = owid.groupby("iso_code")["population_density"].first()
I = idp.assign(population_density=idp["iso_code"].map(dens))
no, yes = I[~I["status"]], I[I["status"]]
rows = []
for col in ("group", "classification"):
    order = (["Authoritarian", "Hybrid regime", "Flawed democracy", "Full democracy"] if col == "group" else
             ["LOW-INCOME", "LOWER-MIDDLE INCOME", "UPPER-MIDDLE-INCOME", "HIGH-INCOME"])
    names = (order if col == "group" else
             ["Low income", "Lower-middle income", "Upper-middle income", "High income"])
    for o, n in zip(order, names):
        rows.append((n, str((no[col] == o).sum()), str((yes[col] == o).sum()), str((I[col] == o).sum()), None))
q = I["duration"].max() / 4
bounds = [0, q, 2 * q, 3 * q, np.inf]
for p in range(4):
    lo, hi = bounds[p], bounds[p + 1]
    at_risk = I[I["duration"] >= lo]
    evp = at_risk[(at_risk["status"]) & (at_risk["duration"] < hi)]
    lab = (f"Period {p+1} ($<$ {q:.0f} days)" if p == 0 else
           f"Period {p+1} ($>$ {3*q:.0f} days)" if p == 3 else f"Period {p+1} ({lo:.0f}--{hi:.0f} days)")
    rows.append((lab, str(len(at_risk) - len(evp)), str(len(evp)), str(len(at_risk)), None))
for col, lab in [("median_age", "Median age"), ("population_density", "Population density"),
                 ("duration", "Duration")]:
    a, b, c3 = ci(no[col]), ci(yes[col]), ci(I[col])
    rows.append((lab, a[0], b[0], c3[0], (a[1], b[1], c3[1])))
T = tdp.assign(final=tdp["iso_code"].map(I.set_index("iso_code")["status"]))
T["P"] = np.minimum(((T["days"] - 1) // q).astype(int) + 1, 4)
for col, lab in [("stringency_index", "Stringency index"), ("total_tests_per_thousand", "Total tests"),
                 ("people_fully_vaccinated_per_hundred", "People vaccinated")]:
    for p in range(1, 5):
        g = T[T["P"] == p]
        a = ci(g[~g["final"]][col]); b = ci(g[g["final"]][col]) if g["final"].any() else ("--", "")
        c3 = ci(g[col])
        rows.append((f"{lab}: period {p}", a[0], b[0], c3[0], (a[1], b[1], c3[1])))
with open(os.path.join(TAB, f"table11{SUFFIX}.tex"), "w") as fh:
    fh.write(f"% generated by scripts/manuscript_assets_pop100k.py; quarter of study time = {q:.1f} days\n")
    for lab, a, b, c3, sub in rows:
        fh.write(f"{lab} & {a} & {b} & {c3} \\\\\n" if not sub else
                 f"{lab} & {a} {sub[0]} & {b} {sub[1]} & {c3} {sub[2]} \\\\\n")
with open(os.path.join(TAB, f"table11_header{SUFFIX}.tex"), "w") as fh:
    fh.write(f"No ({len(no)}) & Yes ({len(yes)}) & ALL ({len(I)})")

# ------------------------------------------------------------------ figures copied under new names
shutil.copy(os.path.join(RES, "study_period_diagnostics.png"),
            os.path.join(FIG, f"study_period_diagnostics{SUFFIX}.png"))
shutil.copy(os.path.join(ROOT, "reports", "population_check", "population_check.png"),
            os.path.join(FIG, "population_check.png"))
print("Table 11 quarter", q, "countries", len(I), "events", len(yes))
print(open(os.path.join(TAB, f"table11{SUFFIX}.tex")).read())
