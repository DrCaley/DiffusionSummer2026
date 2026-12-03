# Experiment 01: VCNN-Residual on full-island windows, Ram Head held out

Status: **done** 2026-12-01 16:27 UTC (launched 06:52 UTC on a vast.ai RTX 3060; spec frozen
2026-11-30). Results at the bottom; summary in NOTES.md.

Build used: dataset id `afc0632e333a` (source md5 d3622bf03e5cc58cb4de955096c275a1);
data_std 0.163309 m/s; land 21,655 mask + 2,075 NaN cells, 55,888 ocean cells; hours
12,576 train / 1,680 val / 1,799 test / 2,137 excluded; 16,978 allowed windows, 11,266 in the
Ram Head fold; `verify` and `tests/test_window_dataset.py` (2,000 samples, 1,824 cases) passed.

## Question

Trained only on 94 x 44 windows cut from the full island, with Ram Head and a 1 km strip
around it never seen, can a V-CNN mean + residual diffusion model reconstruct the flow at Ram
Head from a robot path as well as it does at places it trained on?

## Data

| | |
|---|---|
| source | `Datasets/full_datasets/full_dataset.mat` (`us`, `vs`, `mask`, `h`, `lat_rho`, `lon_rho`, `ocean_time`) |
| grid | 242 x 329 at 50.6 m, 18,192 hourly frames, 2021-01-05 to 2023-02-02 |
| built by | `data/build_full_island_dataset.py` -> `Datasets/full_island/` |

**Field difference (recorded, not resolved):** at identical grid points and hours, this file's
`us/vs` differ from the paper's 5 m Ram Head file by 0.15 m/s RMS (correlation 0.4-0.9) with
different NaN masks; probably the surface layer or another run. Everything here, training and
testing, including the Ram Head window, comes from the full-island file, so the experiment is
internally consistent. Its numbers are **not comparable with paper 1**.

Build rules:
- **Land** = `mask == 0` or NaN in any frame. This adds 2,075 coastal cells that are NaN in
  every hour (1,238 in u, 1,508 in v, 671 in both). Land velocity is stored as 0.
- **Orientation**: stored `(hour, component, east-west 329, north-south 242)`; component 0 = u
  (east), 1 = v (north). This is the models' convention (H = east-west).
- **Normalisation**: velocity / `data_std`, mean not subtracted. `data_std` = standard deviation
  of pooled u and v over training hours and ocean cells outside all four test sites and their
  1 km strips (the paper's convention). Computed once by the builder, stored in `meta.json`,
  and read by every script; never a command-line default.
- **Time labels**: 14-day (336 h) blocks aligned to the Ram Head calendar (block 0 starts
  2021-01-13 01:00, full-file index 192), labelled train x5, val, test in a repeating pattern,
  continued before and after the Ram Head record. Hours within 48 h of a label change and the
  first 25 hours are excluded.

## Windows

All windows are 94 (east-west) x 44 (north-south) cells, axis-aligned.

- **Allowed** (rules from 2026-11-30): ocean fraction 60-95%, and a headland tip at least 5
  cells inside the window. A headland tip is a coastal land cell, on a landmass of at least 200
  cells and at least 10 cells from the domain edge, with at least 62% water within 12 cells
  (600 m); tips need at least 2 connected cells.
- **Test site** (this fold): Ram Head, corner `(x0, y0) = (173, 22)`. Training and validation
  windows may not overlap it or a 20-cell (1 km) strip around it.
- **Training samples**: uniform random training hour x uniform random allowed corner, drawn
  fresh every time. One epoch = 11,639 samples (the paper's training-set size).
- **Validation A** (512 fixed cases): val hours x allowed corners. V-CNN checkpoint selection
  and training diagnostics.
- **Validation B** (512 fixed cases): same distribution, disjoint draws. Fits the conformal
  factors only.
- **Test** (200 fixed hours, evenly spaced over test hours): Ram Head (unseen place, unseen
  hours), plus the same hours at north passage, east bays and west edge (seen places, unseen
  hours). Site difficulty differs, so the seen-vs-unseen contrast is indicative only; the
  clean measure needs the other folds.

## Observations

Biased random walk (straight bias 0.75), 120-200 steps uniform, starting at a random ocean
cell of the window. Every reading is the true field at the target hour (no timing, no
sensor noise). Validation and test cases fix the path length and seed.

## Models (trained in this order, same data and windows)

**1. V-CNN mean** (`baselines/vcnn.py`, `VoronoiCNN`, base_ch 32, depth 3, 1,927,618 params,
same architecture as paper 1). Input 5 channels: Voronoi u, Voronoi v, distance to nearest
observation / its window maximum, observed mask, ocean mask. Output u, v. Loss: MSE over ocean
cells. Adam, lr 1e-3 cosine-decayed to 1e-5, batch 32, 150 epochs; keep the epoch with the
lowest validation-A loss. Normalisation is the same std-only scale as the residual model
(paper 1's V-CNN z-scored each component with Ram Head means; dropped because a site-specific
mean does not transfer). The original V-CNN's training recipe was never recorded, so these
optimiser settings are new choices.

**2. Residual diffusion** (`common/model.py` `UNet`, base_ch 64, time_dim 256). Target:
residual R = truth - V-CNN mean. Input 8 channels: noised residual (2), observed u, observed
v, observed mask, ocean mask (4), V-CNN mean (2). Nothing else: no past fields, no x/y
position, no distance channels, no depth, no noise dial. Training as paper 1's CorrDiff:
v-prediction, cosine schedule T = 1000, Min-SNR gamma 5, AdamW lr 2e-4 constant, batch 16,
grad clip 1.0, EMA 0.999, 200 epochs (145,400 steps). The final EMA weights are evaluated (no
checkpoint selection).

## Inference and evaluation

- **VCNN-Residual**: 20 draws, 50 DDIM steps; mean = ensemble mean; sigma = per-cell,
  per-component ensemble std, scaled by a split-conformal factor fit on validation B for 90%
  coverage.
- **V-CNN alone**: deterministic (CRPS = MAE, no coverage).
- **GP**: the August adapter (`baselines/baseline_adapters.py`, Matern 2.5 + white noise per
  component, coordinates scaled to [0, 1] per axis), sigma calibrated the same way on
  validation B. Not the paper's GP.
- **Metrics** (m/s): **vector RMSE** `sqrt(mean over cells of du^2 + dv^2)` (headline, as in
  DDPMLibrary `benchmark/score.py`), per-component RMSE (= vector / sqrt 2, what
  `ddpm_library.metrics.rmse` returns), angle error (deg), Gaussian CRPS, 90% coverage before
  and after calibration, spread-skill ratio, all from `ddpm_library.metrics` except vector RMSE.
- **Subsets**: all test cases, and each site's most eddy-active third. Eddy activity = share
  of the window's inner ocean cells where the true Okubo-Weiss parameter is below -0.2 x its
  island-wide std at that hour (the eddy-map definition). Not the library detector: it
  thresholds against each window's own field, so it flags almost every window.
- **Paired tests** at Ram Head: VCNN-Residual vs V-CNN, and vs GP, on per-case vector RMSE and
  CRPS.

## Leakage checklist

- No test hour is used by any training, selection or calibration step.
- No training or validation window overlaps Ram Head or its 1 km strip.
- `data_std` excludes all test sites and test hours.
- The V-CNN is retrained here: the paper's V-CNN saw Ram Head.
- Validation A (selection) and B (calibration) are disjoint.
- Every method sees identical test cases, paths and hours.

## Seeds

Builder (case lists, path seeds): 20261130. Training: `torch.manual_seed(0)`; per-worker
sampling seeds derive from it. Draw seeds: the case index.

## Commands

See `run.sh` (written with the code). Changed 2026-12-01, after the run, for experiment 02:
step 1 also writes `fold_cases.json` when a build lacks it (the code now reads every fold's
validation cases from there; Ram Head's lists in it are the ones this run used), and the GP
workers run with one BLAS thread (about 250x faster). Re-scoring this run's checkpoints with
the new code (`results/exp02/ramhead`) reproduced VCNN-Residual and V-CNN exactly on all 800
cases and the GP within 2e-5 m/s per case.

## Results

Finished 2026-12-01 16:27 UTC. Wall time: V-CNN 34 min, residual 2 h 28 min, evaluation
6 h 32 min, of which the GP took about 6.1 h: each GP worker started 64 OpenBLAS threads on
the box's 7.7-core quota. With one thread per worker a case takes 0.4 s instead of about
100 s, and per-case GP errors agree within 2e-5 m/s (fixed for experiment 02).
Outputs in `results/exp01/` (summary.md, summary.json, per_case.csv, logs); checkpoints in
`Models/exp01/` (both gitignored; laptop copies md5-checked against the box).
`residual_ep200.pt` was not copied: same epoch-199 weights as `residual_last.pt`.

**Training.**
- V-CNN: best validation-A epoch 134 of 150, pooled vector RMSE 0.1139 m/s; train / val
  loss 0.215 / 0.243 (normalised MSE), flat from about epoch 130.
- VCNN-Residual: 200 epochs, no non-finite steps; loss 0.0352 at epoch 10, 0.0234 at 200.
  Diagnostic on 16 validation-A cases (mean of per-case vector RMSE): ensemble mean 0.0913
  m/s at epoch 10, 0.0809 at 200, vs 0.0933 for the V-CNN alone; off-path / on-path spread
  2.69 rising to 4.08. Still improving slowly at the end.
- Conformal factors (validation B, 512 cases): VCNN-Residual 1.292, GP 2.277.

**Test, 200 hours per site** (mean over cases; m/s except angle and coverage):

| site | method | vector RMSE | angle (deg) | CRPS | cov90 raw | cov90 cal | SSR |
|---|---|---|---|---|---|---|---|
| Ram Head (unseen) | VCNN-Residual | 0.0942 | 26.1 | 0.0357 | 0.773 | 0.854 | 1.12 |
| | V-CNN | 0.0979 | 26.9 | 0.0502 | - | - | - |
| | GP | 0.1246 | 29.7 | 0.0499 | 0.591 | 0.825 | 1.13 |
| north passage (seen) | VCNN-Residual | 0.0917 | 17.9 | 0.0318 | 0.838 | 0.916 | 1.19 |
| | V-CNN | 0.1119 | 22.5 | 0.0552 | - | - | - |
| | GP | 0.2430 | 38.6 | 0.0979 | 0.784 | 0.964 | 1.78 |
| east bays (seen) | VCNN-Residual | 0.0384 | 25.6 | 0.0138 | 0.873 | 0.939 | 1.39 |
| | V-CNN | 0.0409 | 28.2 | 0.0209 | - | - | - |
| | GP | 0.0507 | 30.2 | 0.0197 | 0.740 | 0.949 | 1.48 |
| west edge (seen) | VCNN-Residual | 0.1101 | 21.9 | 0.0405 | 0.788 | 0.870 | 1.10 |
| | V-CNN | 0.1161 | 23.8 | 0.0578 | - | - | - |
| | GP | 0.2149 | 36.6 | 0.0888 | 0.593 | 0.823 | 1.21 |

Most eddy-active third (67-68 cases per site; full table in `results/exp01/summary.md`). Ram
Head: VCNN-Residual 0.1169, V-CNN 0.1210, GP 0.1562 m/s; calibrated coverage 0.801 for both
VCNN-Residual and GP.

**Paired at Ram Head** (200 cases; 95% CI of the mean difference):
- vs V-CNN: vector RMSE -0.0037 m/s (-0.0049 to -0.0026), lower in 67.5% of cases; CRPS
  -0.0146 m/s, lower in 99.5%.
- vs GP: vector RMSE -0.0305 m/s (-0.0353 to -0.0257), lower in 86.5%; CRPS -0.0142 m/s,
  lower in 91%.
- Paired t and Wilcoxon p < 1e-8 for all four. Consecutive test hours are 9 h apart, so
  neighbouring cases share tidal state and the p-values are optimistic; the RMSE gain over
  the V-CNN stays significant even if only a quarter of the cases are independent (t about
  -3.1).

**Checks** (re-run from per_case.csv on 2026-12-01): 2,400 rows, 200 per site and method,
the same cases and hours for every method and site; all 24 summary groups and the paired
tests reproduce exactly; component RMSE = vector / sqrt 2 to 3e-8. No Ram Head ocean cell
lies in any training window; every ocean cell of the three seen sites lies in 743 to 2,440
training windows, and their corners are training corners.

**Context, added after the run** (not in the frozen spec): error relative to the site's
current, mean vector RMSE / mean RMS true speed over the window.

| site | mean RMS speed (m/s) | VCNN-Residual | V-CNN | GP |
|---|---|---|---|---|
| Ram Head | 0.186 | 0.51 | 0.53 | 0.67 |
| north passage | 0.353 | 0.26 | 0.32 | 0.69 |
| east bays | 0.077 | 0.50 | 0.53 | 0.66 |
| west edge | 0.284 | 0.39 | 0.41 | 0.76 |

**Verdict.**
1. At the unseen site VCNN-Residual is the best of the three on RMSE, angle, CRPS and
   calibrated coverage.
2. Its gain there is mostly probabilistic. The ensemble mean beats the V-CNN mean by 3.8% at
   Ram Head (18% at north passage, 6% east bays, 5% west edge), while its CRPS is 29% below
   the V-CNN's MAE.
3. Calibration fitted in the training region does not fully carry over: the 90% intervals
   cover 85.4% at Ram Head and 80.1% in its eddy-active third, against 87-94% at the seen
   sites (85.5% in west edge's eddy third). SSR is above 1 at the same time, so the total
   spread is large enough but sits in the wrong cells (heavy-tailed errors).
4. Relative to current speed, Ram Head's error (0.51) matches east bays (0.50, seen) and is
   above north passage (0.26) and west edge (0.39). One fold cannot separate "unseen" from
   "harder site"; the clean comparison is Ram Head's own error when it is seen, from the
   other folds.
5. The GP is worst at every site, by the most at the fast-flow sites (2.6x the residual
   model's RMSE at north passage); its raw sigma is 2.3x too narrow on validation B.
