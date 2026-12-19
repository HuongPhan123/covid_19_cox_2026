# Computation time of the early-warning analysis

Machine: 4 vCPU (Intel(R) Xeon(R) Processor @ 2.10GHz), 16 GB RAM, Python 3.13.18, scikit-learn 1.10.0, lifelines 0.30.3; MissForest: 100 trees, n_jobs = all cores, cloud container. Wall-clock times.

## Part 1 – Survival curves (LOOCV, MissForest refitted in every fold)

| Folds | n | Mean ± SD per fold | Median | Min – max | Total |
|---|---|---|---|---|---|
| all 230 folds (as run) | 230 | 67.7 ± 17.9 s | 65.0 s | 31 – 152 s | 4.32 h |
| folds 9-230 (4 cores, alone) | 222 | 65.7 ± 14.1 s | 65.0 s | 31 – 111 s | 4.05 h |
| folds 1-8 (2 cores, shared) | 8 | 123.5 ± 23.1 s | 128.5 s | 85 – 152 s | 16.5 min |

Estimated total if all 230 folds ran with 4 cores alone: 4.19 h.

Split of the time of one fold (5 folds re-timed, 4 cores alone):

| Country | MissForest (fit on 229 countries + impute held-out) | Cox fit + prediction | Total | Same curve as the main run |
|---|---|---|---|---|
| BGR | 72.4 s | 1.65 s | 74.0 s | yes |
| ISL | 86.6 s | 1.39 s | 88.0 s | yes |
| ISR | 72.3 s | 1.44 s | 73.7 s | yes |
| NCL | 56.8 s | 1.48 s | 58.3 s | yes |
| ROU | 56.9 s | 1.46 s | 58.4 s | yes |
| **Mean** | 69.0 s (98%) | 1.48 s | 70.5 s | |

Per-fold times of all 230 folds: `part1_loocv_per_fold.csv`.

## Part 2 – Automatic alert thresholds (uses the Part 1 curves)

### exp1_warning10_L30 (Warning FPR cap 10%, L = 30 days)

| Step | Train / test countries | Select rule (steps 2-5 on train) | Apply to test | Total |
|---|---|---|---|---|
| outer fold 1 | 184 / 46 | 89 ms | 9 ms | 98 ms |
| outer fold 2 | 184 / 46 | 88 ms | 7 ms | 95 ms |
| outer fold 3 | 184 / 46 | 77 ms | 6 ms | 83 ms |
| outer fold 4 | 184 / 46 | 74 ms | 7 ms | 81 ms |
| outer fold 5 | 184 / 46 | 83 ms | 8 ms | 91 ms |
| steps 2-3: scores M_i(k), all countries and k | | | | 1.06 s |
| step 6: nested CV, all outer folds | | | | 510 ms |
| step 6: bootstrap CIs (2000 resamples) | | | | 261 ms |
| step 7: final rule, all countries | | | | 58 ms |
| total (steps 2-7) | | | | 1.89 s |

### exp2_warning10_L15 (Warning FPR cap 10%, L = 15 days)

| Step | Train / test countries | Select rule (steps 2-5 on train) | Apply to test | Total |
|---|---|---|---|---|
| outer fold 1 | 184 / 46 | 60 ms | 8 ms | 68 ms |
| outer fold 2 | 184 / 46 | 61 ms | 5 ms | 66 ms |
| outer fold 3 | 184 / 46 | 70 ms | 5 ms | 75 ms |
| outer fold 4 | 184 / 46 | 62 ms | 7 ms | 69 ms |
| outer fold 5 | 184 / 46 | 61 ms | 6 ms | 67 ms |
| steps 2-3: scores M_i(k), all countries and k | | | | 1.08 s |
| step 6: nested CV, all outer folds | | | | 369 ms |
| step 6: bootstrap CIs (2000 resamples) | | | | 170 ms |
| step 7: final rule, all countries | | | | 54 ms |
| total (steps 2-7) | | | | 1.67 s |

## Whole prediction pipeline

| Part | Time |
|---|---|
| Part 1 – LOOCV survival curves, as run | 4.32 h |
| Part 1 – estimated with 4 cores for all folds | 4.19 h |
| Part 2 – exp1_warning10_L30 | 1.89 s |
| Part 2 – exp2_warning10_L15 | 1.67 s |
| **Total (as run, Part 1 + both Part 2 experiments)** | **4.32 h** |
