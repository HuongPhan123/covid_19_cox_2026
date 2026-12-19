"""
Computation-time report of the early-warning analysis.

Part 1 (survival curves, LOOCV with in-fold MissForest): wall-clock time per fold read from
results/early_warning/loocv.log (time between consecutive "done" lines), and the split
MissForest / Cox of a sample of folds re-timed in results/early_warning/timing/
part1_breakdown_sample.csv.
Part 2 (automatic alert thresholds): both retained configurations are re-run with timing.

    python scripts/timing_report.py

Writes results/early_warning/timing/*.csv and timing_report.md.
"""
import glob
import os
import pickle
import platform
import re
import sys
import warnings
from datetime import datetime, timedelta

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
warnings.filterwarnings("ignore")

from src.imputation import load_stage1, time_independent_table  # noqa: E402
from src.early_warning import prepare_idp  # noqa: E402
from src.alert_threshold import run_experiment  # noqa: E402

EW = os.path.join(ROOT, "results", "early_warning")
OUT = os.path.join(EW, "timing")
EXPERIMENTS = [
    ("exp1_warning10_L30", [("Advisory", 0.30), ("Watch", 0.15), ("Warning", 0.10)], 30),
    ("exp2_warning10_L15", [("Advisory", 0.30), ("Watch", 0.15), ("Warning", 0.10)], 15),
]
# Folds 1-8 ran with 2 cores while another job used the 2 other cores; the run was then
# restarted with 4 cores and nothing else running (folds 9-230).
CONTENDED_FOLDS = range(1, 9)


def parse_loocv_log(path):
    rows, prev = [], None
    for line in open(path):
        m = re.match(r"(\d\d:\d\d:\d\d) (.*)", line.strip())
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%H:%M:%S")
        if prev is not None and t < prev:          # run crossed midnight
            t += timedelta(days=1)
        msg = m.group(2)
        d = re.match(r"LOOCV (\d+)/\d+ (\w+) done", msg)
        if msg.startswith("loocv:"):
            prev = t                                # (re)start: next fold timed from here
        elif d:
            rows.append({"fold": int(d.group(1)), "iso_code": d.group(2),
                         "time_s": (t - prev).total_seconds(),
                         "setting": "2 cores, shared with another job" if int(d.group(1)) in CONTENDED_FOLDS
                         else "4 cores, alone"})
            prev = t
    return pd.DataFrame(rows)


def describe(s):
    return {"folds": len(s), "mean_s": s.mean(), "sd_s": s.std(), "median_s": s.median(),
            "min_s": s.min(), "max_s": s.max(), "total_s": s.sum()}


def fmt(sec):
    sec = float(sec)
    if sec >= 3600:
        return f"{sec / 3600:.2f} h"
    if sec >= 60:
        return f"{sec / 60:.1f} min"
    return f"{sec:.2f} s" if sec >= 1 else f"{sec * 1000:.0f} ms"


def main():
    os.makedirs(OUT, exist_ok=True)
    # ---------------- Part 1
    p1 = parse_loocv_log(os.path.join(EW, "loocv.log"))
    p1.to_csv(os.path.join(OUT, "part1_loocv_per_fold.csv"), index=False)
    alone = p1[p1["setting"] == "4 cores, alone"]["time_s"]
    p1_summary = pd.DataFrame([
        {"part": "1", "subset": "all 230 folds (as run)", **describe(p1["time_s"])},
        {"part": "1", "subset": "folds 9-230 (4 cores, alone)", **describe(alone)},
        {"part": "1", "subset": "folds 1-8 (2 cores, shared)",
         **describe(p1[p1["setting"] != "4 cores, alone"]["time_s"])},
    ])
    sample = pd.read_csv(os.path.join(OUT, "part1_breakdown_sample.csv"))

    # ---------------- Part 2
    stage1 = load_stage1(os.path.join(ROOT, "data", "owid.csv"), "2022-06-30")
    idp = prepare_idp(time_independent_table(stage1))
    curves = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb"))
              for f in glob.glob(os.path.join(EW, "loocv", "*.pkl"))}
    p2 = []
    for name, levels, L in EXPERIMENTS:
        res = run_experiment(idp, curves, levels, L,
                             out_dir=os.path.join(EW, "threshold_selection", name), name=name)
        p2.append(res["timing"])
    p2 = pd.concat(p2, ignore_index=True)
    p2.to_csv(os.path.join(OUT, "part2_threshold_selection.csv"), index=False)

    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
               platform.machine()) if os.path.exists("/proc/cpuinfo") else platform.machine()
    mem = next((int(l.split()[1]) / 1024 ** 2 for l in open("/proc/meminfo") if l.startswith("MemTotal")),
               float("nan")) if os.path.exists("/proc/meminfo") else float("nan")
    import sklearn, lifelines
    env = (f"{os.cpu_count()} vCPU ({cpu}), {mem:.0f} GB RAM, Python {platform.python_version()}, "
           f"scikit-learn {sklearn.__version__}, lifelines {lifelines.__version__}; "
           f"MissForest: 100 trees, n_jobs = all cores")
    p1_summary.to_csv(os.path.join(OUT, "part1_summary.csv"), index=False)

    # ---------------- Markdown report
    L = ["# Computation time of the early-warning analysis", "",
         f"Machine: {env}, cloud container. Wall-clock times.", "",
         "## Part 1 – Survival curves (LOOCV, MissForest refitted in every fold)", "",
         "| Folds | n | Mean ± SD per fold | Median | Min – max | Total |",
         "|---|---|---|---|---|---|"]
    for _, r in p1_summary.iterrows():
        L.append(f"| {r['subset']} | {r['folds']} | {r['mean_s']:.1f} ± {r['sd_s']:.1f} s | "
                 f"{r['median_s']:.1f} s | {r['min_s']:.0f} – {r['max_s']:.0f} s | {fmt(r['total_s'])} |")
    est = alone.mean() * 230
    L += ["", f"Estimated total if all 230 folds ran with 4 cores alone: {fmt(est)}.", "",
          "Split of the time of one fold (5 folds re-timed, 4 cores alone):", "",
          "| Country | MissForest (fit on 229 countries + impute held-out) | Cox fit + prediction | Total | Same curve as the main run |",
          "|---|---|---|---|---|"]
    for _, r in sample.iterrows():
        L.append(f"| {r['iso_code']} | {r['time_missforest_s']:.1f} s | {r['time_cox_fit_predict_s']:.2f} s | "
                 f"{r['time_total_s']:.1f} s | {'yes' if r['identical_to_cached_curve'] else 'no'} |")
    share = sample["time_missforest_s"].sum() / sample["time_total_s"].sum()
    L += [f"| **Mean** | {sample['time_missforest_s'].mean():.1f} s ({share:.0%}) | "
          f"{sample['time_cox_fit_predict_s'].mean():.2f} s | {sample['time_total_s'].mean():.1f} s | |", "",
          "Per-fold times of all 230 folds: `part1_loocv_per_fold.csv`.", "",
          "## Part 2 – Automatic alert thresholds (uses the Part 1 curves)", ""]
    for name, _, Lmin in EXPERIMENTS:
        d = p2[p2["experiment"] == name]
        folds = d[d["step"].str.startswith("outer fold")]
        L += [f"### {name} (Warning FPR cap 10%, L = {Lmin} days)", "",
              "| Step | Train / test countries | Select rule (steps 2-5 on train) | Apply to test | Total |",
              "|---|---|---|---|---|"]
        for _, r in folds.iterrows():
            L.append(f"| {r['step']} | {int(r['n_train'])} / {int(r['n_test'])} | {fmt(r['time_select_s'])} | "
                     f"{fmt(r['time_apply_s'])} | {fmt(r['time_s'])} |")
        for _, r in d[~d["step"].str.startswith("outer fold")].iterrows():
            L.append(f"| {r['step']} | | | | {fmt(r['time_s'])} |")
        L.append("")
    tot2 = {n: p2[(p2["experiment"] == n) & (p2["step"] == "total (steps 2-7)")]["time_s"].iloc[0]
            for n, _, _ in EXPERIMENTS}
    L += ["## Whole prediction pipeline", "",
          "| Part | Time |", "|---|---|",
          f"| Part 1 – LOOCV survival curves, as run | {fmt(p1['time_s'].sum())} |",
          f"| Part 1 – estimated with 4 cores for all folds | {fmt(est)} |"]
    for n, t in tot2.items():
        L.append(f"| Part 2 – {n} | {fmt(t)} |")
    L.append(f"| **Total (as run, Part 1 + both Part 2 experiments)** | **{fmt(p1['time_s'].sum() + sum(tot2.values()))}** |")
    open(os.path.join(OUT, "timing_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
