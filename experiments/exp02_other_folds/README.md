# Experiment 02: the other three folds (north passage, east bays, west edge held out)

Status: **done** 2026-12-02 06:31 UTC (launched 2026-12-01 20:06 UTC on the same vast.ai
RTX 3060 as experiment 01; spec frozen at launch). Results at the bottom; summary in NOTES.md.

## Question

Experiment 01 held out Ram Head only, so it could not separate "unseen" from "harder site".
With all four folds, every test site is unseen in exactly one fold and seen in the other
three, on the same test cases. Per site: how much worse is the model where it never trained,
and does its calibration hold there?

## Same as experiment 01

Everything in `experiments/exp01_ramhead_fold/README.md` except the items under "What changes
per fold":
- the dataset build `afc0632e333a` (the same files on the box), data_std, window rules and
  time labels;
- the 800 test cases (200 hours x 4 sites, the same paths);
- both models, every training setting, epochs and seeds; inference (20 draws, 50 DDIM
  steps), metrics, the eddy subset, the conformal procedure and the GP adapter.

The Ram Head fold reuses experiment 01's trained models; they are not retrained. They are
re-scored with this experiment's evaluation code into `results/exp02/ramhead`, so all four
folds come from one code path (see "Checks before launch").

## What changes per fold

| fold (site held out) | site corner (x0, y0) | training corners |
|---|---|---|
| ramhead (experiment 01) | (173, 22) | 11,266 |
| north_passage | (113, 191) | 9,187 |
| east_bays | (188, 88) | 9,938 |
| west_edge | (0, 44) | 14,556 |

- **Held-out site**: training and validation windows avoid the fold's site and a 20-cell
  (1 km) strip around it. An epoch is still 11,639 samples, so every fold takes the same
  number of steps over a different number of corners.
- **Validation cases**: each fold has its own 512 validation-A and 512 validation-B cases,
  drawn by experiment 01's rule (val hours x the fold's corners) into
  `Datasets/full_island/fold_cases.json` (id `de6210f8f265`). Ram Head's lists are
  experiment 01's. Each other fold draws from its own random stream,
  `default_rng([20261130, i])`, so `cases.json` and the dataset id stay unchanged. The
  builder's checks re-draw both files from the seeds and test every rule.

## Code changes since experiment 01 (2026-12-01)

- Builder: writes `fold_cases.json`; `--fold_cases_only` adds it to an existing build; the
  case checks re-draw `cases.json` and `fold_cases.json` from the seeds.
- Loaders and trainers: validation cases come from the fold (`CaseWindows(..., fold=)`);
  checkpoints record `val_cases_id` next to `dataset_id`.
- Evaluation: paired tests at the fold's own site; GP workers run with one BLAS thread. At
  the default, each worker started 64 OpenBLAS threads on the 7.7-core box, which made the
  GP about 250x slower (6.1 h in experiment 01). Per-case GP errors agree with experiment
  01's within 2e-5 m/s (floating-point summation order); its conformal factor is unchanged.

## Outputs

`Models/exp02/<fold>/{vcnn,residual}` and `results/exp02/<fold>/` (as experiment 01) for
the three new folds; `results/exp02/ramhead/` (experiment 01's checkpoints re-scored);
`results/exp02/cross_fold.{md,json}`.

## Cross-fold analysis (fixed before the run)

`cross_fold.py`. For site s, method m and test case c at s: unseen(c) = the fold-s model's
error; seen(c) = the mean error of the other three folds' models. Reported per site and
pooled over all 800 cases:
- vector RMSE (headline) and CRPS: unseen, seen, gap = mean(unseen - seen) with a 95% t
  interval, relative gap = gap / seen, and the share of cases where unseen is worse;
- VCNN-Residual calibrated 90% coverage: unseen, seen, difference;
- the same for each site's most eddy-active third;
- the 4 x 4 table of every fold's model at every site (V-CNN, VCNN-Residual, GP).

Before any number it checks that every fold scored the same test cases on the same build,
and that the GP (which does not train) gave identical errors in every fold. No pass/fail
threshold: the gaps are the result. Consecutive test hours are 9 h apart, so the intervals
are optimistic.

## Leakage checklist (every fold)

- No test hour is used by any training, selection or calibration step.
- No training or validation window overlaps the fold's site or its 1 km strip (checked by
  the builder and by `tests/test_window_dataset.py` on every case).
- `data_std` excludes all four sites and all test hours; one value for every fold.
- Each fold trains its own V-CNN.
- Validation A (selection) and B (calibration) are disjoint within each fold.
- Every method and fold sees identical test cases, paths and hours.

## Compute

Per fold, on the same RTX 3060 as experiment 01: V-CNN about 34 min, residual about
2 h 28 min, evaluation about 30 min (sampling 26 min, GP about 2 min). Three folds one after
another: about 10.5 h.

## Seeds

As experiment 01: builder 20261130 (fold i's validation cases: [20261130, i]); training
`torch.manual_seed(0)` in every fold; draw seed = case index.

## Commands

`run.sh` runs the three folds one after another, then the analysis; `run.sh <fold>` runs one.

## Checks before launch

All on 2026-12-01; log `results/exp02/prelaunch_checks.log`.
- **Builder:** the refactored code re-draws experiment 01's `cases.json` exactly;
  `fold_cases.json` reproduces from the seeds; `meta.json` and `cases.json` are byte-identical
  after adding it, so the dataset id is still `afc0632e333a`.
- **Dataset rules on the real build, every fold:** 2,000 training draws and all 1,824 fixed
  cases (the fold's 1,024 validation cases and the 800 test cases) pass every rule
  (`tests/test_window_dataset.py`).
- **Experiment 01 re-scored with this code** (`results/exp02/ramhead`, 27 min instead of
  6.5 h): VCNN-Residual and V-CNN identical to experiment 01 on all 800 cases and every
  metric; both conformal factors identical; GP per-case errors within 2e-5 m/s (2 of 800
  cases differ by more than 1e-6 m/s); the summary table is unchanged.
- **Smoke run of all four folds** (2,600-hour build, local): training, evaluation and
  `cross_fold.py` run end to end; GP errors identical across folds.
- **Code that ran experiment 01** is archived in `results/exp01/code_as_run/`; every change
  since is listed above.

## Results

Finished 2026-12-02 06:31 UTC, 10 h 25 min in all. Each fold: dataset check under 30 s,
V-CNN 33-34 min, residual 2 h 28 min, evaluation 26.5 min. Outputs in `results/exp02/` (per
fold: summary.md, summary.json, per_case.csv, logs; `cross_fold.md`, `cross_fold.json`,
`run.log`; `build/`: the build's small files and `fold_cases.json` as used, without the 11.6 GB
`fields.npy`); checkpoints in `Models/exp02/<fold>/` (both
gitignored; laptop copies md5-checked against the box; `residual_ep200.pt` not copied, as in
experiment 01).

**Training.** Each fold has its own validation A, so validation numbers compare only within a
fold. No non-finite steps in any fold. Diagnostic: 16 validation-A cases, 8 draws x 50 steps.

| fold | V-CNN best epoch (of 150) | its val vector RMSE (m/s) | train / val loss there | residual loss, epoch 10 / 200 | diagnostic at 200: ensemble mean vs V-CNN (m/s) | conformal factor, VCNN-Residual / GP |
|---|---|---|---|---|---|---|
| Ram Head (experiment 01) | 134 | 0.1139 | 0.215 / 0.243 | 0.0352 / 0.0234 | 0.0809 vs 0.0933 | 1.292 / 2.277 |
| north passage | 125 | 0.0787 | 0.092 / 0.116 | 0.0211 / 0.0151 | 0.0834 vs 0.0835 | 1.219 / 2.261 |
| east bays | 143 | 0.1134 | 0.222 / 0.241 | 0.0352 / 0.0232 | 0.0854 vs 0.0918 | 1.255 / 2.331 |
| west edge | 133 | 0.1040 | 0.180 / 0.203 | 0.0317 / 0.0214 | 0.0899 vs 0.0976 | 1.250 / 2.134 |

**Every fold's VCNN-Residual at every site** (vector RMSE in m/s, mean over the 200 test hours;
bold = the site that fold never saw). The V-CNN table is in `cross_fold.md`. The GP does not
train and gives the same errors in every fold: 0.1246, 0.2430, 0.0507, 0.2149 m/s.

| site | Ram Head fold | north passage fold | east bays fold | west edge fold |
|---|---|---|---|---|
| Ram Head | **0.0942** | 0.0669 | 0.0707 | 0.0693 |
| north passage | 0.0917 | **0.2007** | 0.0906 | 0.0940 |
| east bays | 0.0384 | 0.0367 | **0.0461** | 0.0381 |
| west edge | 0.1101 | 0.1094 | 0.1104 | **0.1628** |

**Unseen minus seen**, VCNN-Residual, all 200 test hours per site. Seen = mean of the three
folds that trained there; gap = mean over cases of unseen - seen (m/s), 95% t interval.

| site | unseen | seen | gap (95% CI) | relative | unseen worse in | V-CNN relative gap | cal. 90% coverage, unseen / seen |
|---|---|---|---|---|---|---|---|
| Ram Head | 0.0942 | 0.0690 | +0.0252 (+0.0214 to +0.0290) | +36.5% | 85% | +35.2% | 0.854 / 0.901 |
| north passage | 0.2007 | 0.0921 | +0.1086 (+0.0994 to +0.1178) | +118.0% | 98% | +85.1% | 0.655 / 0.911 |
| east bays | 0.0461 | 0.0377 | +0.0083 (+0.0071 to +0.0096) | +22.1% | 86% | +24.4% | 0.942 / 0.927 |
| west edge | 0.1628 | 0.1100 | +0.0528 (+0.0430 to +0.0627) | +48.0% | 81% | +43.9% | 0.701 / 0.864 |
| all 800 cases | 0.1259 | 0.0772 | +0.0488 (+0.0444 to +0.0531) | +63.2% | 87% | +53.3% | 0.788 / 0.901 |

- CRPS gaps, same order: +41.4% Ram Head, +138.9% north passage, +27.4% east bays, +60.5%
  west edge, +74.7% pooled.
- Coverage differences (95% CI): Ram Head -0.046 (-0.060 to -0.032), north passage -0.256
  (-0.269 to -0.242), east bays +0.015 (+0.010 to +0.021), west edge -0.163 (-0.182 to
  -0.143), pooled -0.112 (-0.122 to -0.102).
- Most eddy-active third (67-68 cases per site): RMSE gap +45.9% Ram Head, +145.1% north
  passage, +26.9% east bays, +37.8% west edge; coverage unseen / seen 0.801 / 0.878,
  0.659 / 0.921, 0.931 / 0.912, 0.713 / 0.850.
- Spread at the unseen site (SSR, calibrated): Ram Head 1.12, north passage 0.52, east bays
  1.41, west edge 0.67.

**Paired at each fold's unseen site** (VCNN-Residual minus the other method, 200 cases; share
of cases where VCNN-Residual is lower):

| unseen site | vs V-CNN, vector RMSE | vs GP, vector RMSE | vs GP, CRPS | GP cal. 90% coverage |
|---|---|---|---|---|
| Ram Head | -0.0037, 67.5% | -0.0305, 86.5% | -0.0142, 91.0% | 0.825 |
| north passage | -0.0065, 77.0% | -0.0423, 72.5% | -0.0213, 81.5% | 0.963 |
| east bays | -0.0040, 80.0% | -0.0046, 57.0% | -0.0026, 72.0% | 0.952 |
| west edge | -0.0034, 67.0% | -0.0521, 82.0% | -0.0237, 83.0% | 0.809 |

Paired t p <= 1.3e-5 for all twelve. Consecutive test hours are 9 h apart, so all intervals
and p-values here are optimistic.

**Checks** (independent re-computation from the four per_case.csv files, 2026-12-02): the same
800 cases, hours and eddy shares in every fold; every fold's summary (24 groups x 7 metrics),
eddy cuts and paired tests reproduce exactly; the 4 x 4 x 3 matrix and all 50 gap records in
`cross_fold.json` reproduce (max difference 1e-17); GP per-case errors identical across folds;
every fold records dataset `afc0632e333a` and validation cases `de6210f8f265`. The three folds
that trained on a site agree there within 6% (Ram Head 0.0669-0.0707, north passage
0.0906-0.0940, east bays 0.0367-0.0384, west edge 0.1094-0.1104 m/s), so the runs are healthy
and the gaps are not fold-to-fold noise.

**Context, added after the run** (not in the frozen spec): mean vector RMSE / mean RMS true
speed over the window, speeds as in experiment 01.

| site | mean RMS speed (m/s) | VCNN-Residual, unseen / seen | V-CNN, unseen / seen | GP |
|---|---|---|---|---|
| Ram Head | 0.186 | 0.51 / 0.37 | 0.53 / 0.39 | 0.67 |
| north passage | 0.353 | 0.57 / 0.26 | 0.59 / 0.32 | 0.69 |
| east bays | 0.077 | 0.60 / 0.49 | 0.65 / 0.52 | 0.66 |
| west edge | 0.284 | 0.57 / 0.39 | 0.59 / 0.41 | 0.76 |

From the training logs: holding out north passage and its 1 km strip halves the V-CNN training
loss (0.092 against 0.18-0.22 in the other folds); holding out west edge lowers it second most.

**Verdict.**
1. Every site is worse unseen, in vector RMSE and CRPS, for both trained models: VCNN-Residual
   RMSE +22% (east bays) to +118% (north passage), +63% pooled over 800 cases, worse in 81-98%
   of cases at each site. The gap ranks with the site's current speed: north passage, west
   edge, Ram Head, east bays.
2. Calibration fitted on the training region fails at the two fastest unseen sites: the 90%
   intervals cover 0.655 at north passage and 0.701 at west edge (0.911 and 0.864 when seen),
   with the spread about half (SSR 0.52) and two-thirds (0.67) of the error. It holds at east
   bays (0.942) and is slightly low at Ram Head (0.854 vs 0.901).
3. At every unseen site VCNN-Residual still beats its own V-CNN and the GP in vector RMSE and
   CRPS, but where its calibration fails the GP's holds better (0.963 vs 0.655 at north
   passage, 0.809 vs 0.701 at west edge).
4. Experiment 01's open question: Ram Head seen scores 0.0690 m/s (0.37 of its speed, close to
   west edge's 0.39 when seen), so most of its 0.0942 was the cost of being unseen, not a
   harder site.
5. Relative to speed, unseen errors fall within 0.51-0.60 at all four sites, while seen ones
   range from 0.26 to 0.49. With the training-loss drop, this fits "the held-out site's flow
   is unlike the rest of the training data" (north passage and west edge are the two fastest
   sites); this experiment does not test it.

## Post hoc diagnostic: why north passage and west edge fail when unseen

Added 2026-12-02, after the results above, so it is not part of the frozen spec. The
questions, method and reading below were written before running it; the only change since is
where it ran (see "Where it ran"). Script `diagnose.py`; outputs in `results/exp02/diagnostic/`.

**Candidate explanation** (verdict item 5): the held-out site's flow is faster than what its
fold trained on, so the networks under-predict it, and the residual model's spread, learned on
slower flow, does not grow with the error. **Alternative:** the seen folds learned that place's
own flow patterns from its training hours, which speed coverage alone cannot give an unseen
model.

1. **Training coverage.** Every fold's training speeds: all training hours, each ocean cell
   weighted by how many of the fold's windows contain it (as the sampler draws them). Per
   site: the share of its test-hour ocean cells faster than the unseen fold's training p99 and
   p99.9, and than the seen folds'.
2. **Gap by speed.** VCNN-Residual: each site's 200 test hours split into thirds by RMS true
   speed; unseen and seen vector RMSE and calibrated coverage per third (`per_case.csv`).
3. **Under-prediction.** Every fold's V-CNN re-run on the 800 test cases (CPU; its per-case
   errors must match `per_case.csv`). Per case: predicted / true RMS speed, and the slope
   sum(pred · true) / sum(|true|²) over ocean cells (1 = right scale, below 1 = shrunk toward
   zero); unseen vs seen. The V-CNN stands in for VCNN-Residual's mean, which starts from it;
   re-sampling the residual model would need the GPU.
4. **Where the error sits.** V-CNN vector RMSE in the cells at or below the unseen fold's
   training p99 and in those above it, unseen vs seen, and the share of the unseen squared
   error above it. A band holding under 1% of a site's test cells is not reported.
5. **Spread.** VCNN-Residual calibrated spread per case (SSR x component RMSE, i.e. the RMS
   calibrated sigma) against its component RMSE, unseen vs seen.

**Reading.** The speed explanation predicts, at north passage and west edge and not at Ram
Head or east bays: many test cells beyond the unseen fold's p99 but few beyond the seen
folds' (1); a relative gap that grows with speed (2); a lower predicted / true speed and slope
unseen than seen (3); and an unseen / seen error ratio much larger above the threshold than at
or below it (4). A ratio at or below the threshold as large as above it points to the
alternative. Item 5 separates "the spread stays put while the error grows" from "the spread
shrinks".

### Diagnostic results (2026-12-02)

**Where it ran.** Planned for the laptop, with the hours it needs rebuilt from
`full_dataset.mat` (`fields.npy` lives only on the box; the rebuilt per-case speeds match the
box's within 5e-7 m/s). There the V-CNN missed `per_case.csv` by up to 0.0038 m/s and the
script stopped. Cause: where a cell is equally far from two path cells, the Voronoi input
takes whichever one scipy's cKDTree returns, and scipy 1.17.1 (laptop) and 1.18.1 (box) differ
at 4-30 cells per case; paths and the other channels are identical (NOTES.md, open issues).
So it ran on the box, where the evaluation ran, with the V-CNN on its GPU as in the
evaluation (not the planned CPU): 10 min, V-CNN per-case errors within 5.2e-5 m/s of
`per_case.csv` in every fold.

**1. Training coverage.** With no site held out, the training p99 speed is 0.783 m/s. Holding
out north passage and its strip drops it to 0.473 (p99.9 from 1.062 to 0.686); the other
folds sit at 0.80-0.85.

| site | test speed p50 / p90 / p99 (m/s) | unseen fold's training p99 (m/s) | test cells above it | above the seen folds' p99 (mean of 3) |
|---|---|---|---|---|
| Ram Head | 0.141 / 0.325 / 0.510 | 0.840 | 0.0% | 0.6% |
| north passage | 0.238 / 0.668 / 1.027 | 0.473 | 24.5% | 3.8% |
| east bays | 0.058 / 0.128 / 0.227 | 0.851 | 0.0% | 0.0% |
| west edge | 0.200 / 0.523 / 0.780 | 0.803 | 0.7% | 4.7% |

Above the training p99.9: north passage 9.0% unseen vs 0.4% seen; 0.0% at the other three
sites unseen. West edge's 4.7% seen comes from the north passage fold (13.5%; the other two
0.2-0.3%).

**2. Gap by speed third** (VCNN-Residual; slowest / middle / fastest third, 66-67 hours each):

| site | relative gap | cal. 90% coverage, unseen | cal. 90% coverage, seen |
|---|---|---|---|
| Ram Head | +14% / +37% / +51% | 0.936 / 0.846 / 0.780 | 0.923 / 0.902 / 0.877 |
| north passage | +67% / +114% / +169% | 0.706 / 0.648 / 0.611 | 0.918 / 0.904 / 0.912 |
| east bays | +11% / +22% / +31% | 0.968 / 0.933 / 0.925 | 0.947 / 0.921 / 0.913 |
| west edge | +13% / +39% / +82% | 0.797 / 0.707 / 0.598 | 0.890 / 0.862 / 0.840 |

**3-4. Under-prediction and where the error sits** (V-CNN, unseen / seen; error ratios are
unseen / seen vector RMSE pooled over cells, split at the unseen fold's training p99):

| site | predicted / true RMS speed | slope | error ratio at or below | error ratio above | unseen squared error above |
|---|---|---|---|---|---|
| Ram Head | 0.828 / 0.918 | 0.682 / 0.811 | 1.36 | no cells | 0.0% |
| north passage | 0.667 / 0.916 | 0.482 / 0.824 | 1.55 | 2.42 | 54.2% |
| east bays | 0.907 / 0.865 | 0.644 / 0.690 | 1.24 | no cells | 0.0% |
| west edge | 0.769 / 0.889 | 0.603 / 0.766 | 1.32 | not reported (0.7% of cells) | 7.2% |

North passage in m/s: 0.1723 vs 0.1113 at or below 0.473 m/s, 0.3288 vs 0.1361 above.

**5. Spread** (VCNN-Residual calibrated spread and component RMSE, m/s, unseen / seen):

| site | spread | error | spread ratio | error ratio | SSR unseen / seen |
|---|---|---|---|---|---|
| Ram Head | 0.0621 / 0.0507 | 0.0666 / 0.0488 | 1.22 | 1.37 | 1.12 / 1.21 |
| north passage | 0.0673 / 0.0706 | 0.1419 / 0.0651 | 0.95 | 2.18 | 0.52 / 1.17 |
| east bays | 0.0424 / 0.0326 | 0.0326 / 0.0267 | 1.30 | 1.22 | 1.41 / 1.31 |
| west edge | 0.0600 / 0.0639 | 0.1151 / 0.0778 | 0.94 | 1.48 | 0.67 / 1.07 |

**Checks** (independent code, 2026-12-02). On the laptop, every number in 1, 2 and 5 and the
aggregates in 3-4 were re-computed by other code paths (file orientation, loop-built window
coverage, numpy histograms, separate grouping): identical, max difference 3e-16. Its training
histograms, built from `full_dataset.mat`, equal the box's from `fields.npy` exactly, and its
per-case speeds match those behind the context table above within 5e-7 m/s. On the box, the
V-CNN predictions re-run with the diagnostic's batching and scored by separate arithmetic
reproduce speed ratio, slope and RMSE for all 3,200 fold-case pairs (max difference 4e-16).
At batch size 1 they differ by up to 2e-4: the GPU's TF32 convolutions depend on the batch
size, which is also why the check against `per_case.csv` (scored at batch size 1) shows up to
5.2e-5 m/s.

**Diagnostic verdict.**
1. North passage is mostly a speed-range problem. Holding it out with its 1 km strip removes
   the island's fastest flow, so a quarter of its test cells are faster than the fold's
   training p99. Those cells carry 54% of the unseen V-CNN's squared error, at 2.42 times the
   seen error, and the unseen V-CNN reproduces 67% of the true RMS speed (92% seen). Speed is
   not all of it: cells within range are still 1.55 times worse, the most of any site.
2. West edge is not a speed-range problem: 0.7% of its test cells exceed its fold's training
   p99. Its in-range error ratio (1.32) is close to Ram Head's (1.36), yet its unseen V-CNN
   still under-predicts speed (77% vs 89%). The candidate explanation fails here and this
   diagnostic does not find the cause.
3. At every site the unseen penalty grows with the hour's speed (Ram Head +14% to +51%, east
   bays +11% to +31%, slowest to fastest third), and the unseen V-CNN under-predicts speed at
   three of the four sites (not east bays). Shrinking fast flow toward zero is general to an
   unseen site; north passage adds flow beyond the training range.
4. Calibration fails where the spread does not respond. At north passage and west edge the
   calibrated spread is 0.95 and 0.94 times its seen value while the error is 2.18 and 1.48
   times; at Ram Head and east bays the spread grows with the error (1.22 and 1.30 times,
   errors 1.37 and 1.22 times). At both failing sites coverage falls with speed (0.706 to
   0.611, 0.797 to 0.598, slowest to fastest third).

Limits: items 3-4 use the V-CNN, VCNN-Residual's starting mean (its unseen gaps, +24% to
+85%, track VCNN-Residual's), not VCNN-Residual itself; thirds hold 66-67 hours and carry no
intervals; all of this is descriptive, chosen after seeing experiment 02's results.

### Follow-up: what makes west edge fail

Asked 2026-12-02 after the diagnostic above; questions and reading written before running.
Script `diagnose_west_edge.py` (on the box, for the V-CNN's Voronoi inputs); outputs in
`results/exp02/diagnostic/west_edge/`.

West edge's error gap (+48%) is nearer Ram Head's (+37%) than north passage's and its flow is
within its fold's training range, yet its calibration fails (0.701) and its unseen V-CNN
under-predicts speed (77% vs 89%). Candidates: (a) nothing specific: it is fast, and the
unseen penalty grows with speed at every site; (b) the ocean model's open western boundary,
which the window spans (x = 0) and the fold may not have trained on; (c) flow the seen folds
know from the place rather than from nearby observations, so the unseen error grows away from
the path; (d) flow directions rare in the fold's training data.

- **W1. Matched speed.** All four sites' cases in fixed bins of RMS true speed (0-0.1,
  0.1-0.2, 0.2-0.3, 0.3-0.45, above 0.45 m/s; a site's bin needs 20 cases). Per bin,
  VCNN-Residual: unseen and seen vector RMSE, relative gap (95% t interval), calibrated
  coverage unseen and seen and their difference (95% t interval), SSR unseen and seen.
- **W2. Where in the window.** Every fold's V-CNN on the 800 test cases, as in the diagnostic
  (its predictions must equal the diagnostic's): unseen / seen vector RMSE ratio, predicted /
  true RMS speed, and share of the unseen squared error, pooled over cells, by distance to
  the nearest domain edge (0-9, 10-19, 20-39, 40+ cells) and to the nearest path cell (0,
  1-4, 5-9, 10-19, 20+ cells). A band holding under 1% of a site's test cells is not
  reported. The predictions are saved for later per-cell work.
- **W3. Boundary in training.** Share of each fold's training exposure (ocean cells weighted
  by window coverage) within 0-9 and 10-19 cells of the western edge and of any edge, against
  the west edge window's own shares.
- **W4. Direction in training.** Kinetic-energy-weighted flow direction in 8 sectors: each
  fold's training (all training hours, weighted as in item 1) against each site's test hours;
  overlap = sum over sectors of the smaller share (1 = same distribution).

Reading. (a) holds if, in the 0.1-0.2 and 0.2-0.3 m/s bins it shares with Ram Head, west
edge's relative gap and coverage difference are not worse than Ram Head's beyond their 95%
intervals. (b) needs west edge's unseen / seen ratio clearly higher within 20 cells of the
edge than beyond 40, and little exposure near the western edge in its fold's training. (c)
needs the ratio to rise with distance from the path more steeply at west edge than at Ram
Head. (d) needs west edge's overlap with its unseen fold well below its overlap with the seen
folds and below the other sites' unseen overlaps.

### Follow-up results (2026-12-02)

Ran on the box in 2 min; its V-CNN predictions equal the diagnostic's exactly. Full tables in
`results/exp02/diagnostic/west_edge/west_edge.md`; predictions in `vcnn_pred.npy` (106 MB).

**W1. Matched speed** (VCNN-Residual; the bins west edge shares with other sites):

| speed (m/s) | site | n | relative gap (95% CI) | cal. coverage unseen / seen | coverage difference (95% CI) | SSR unseen / seen |
|---|---|---|---|---|---|---|
| 0.1-0.2 | Ram Head | 85 | +29% (+21 to +36) | 0.878 / 0.908 | -0.031 (-0.052 to -0.010) | 1.20 / 1.22 |
| 0.1-0.2 | east bays | 45 | +30% (+25 to +36) | 0.920 / 0.900 | +0.020 (+0.007 to +0.033) | 1.31 / 1.19 |
| 0.1-0.2 | west edge | 57 | +12% (+2 to +22) | 0.797 / 0.888 | -0.091 (-0.119 to -0.063) | 0.83 / 1.11 |
| 0.1-0.2 | north passage | 45 | +58% (+46 to +70) | 0.708 / 0.911 | -0.203 (-0.229 to -0.177) | 0.60 / 1.19 |
| 0.2-0.3 | Ram Head | 69 | +48% (+39 to +56) | 0.817 / 0.894 | -0.077 (-0.102 to -0.053) | 0.98 / 1.20 |
| 0.2-0.3 | west edge | 56 | +36% (+23 to +48) | 0.727 / 0.869 | -0.142 (-0.172 to -0.111) | 0.69 / 1.09 |
| 0.2-0.3 | north passage | 47 | +97% (+84 to +109) | 0.675 / 0.919 | -0.244 (-0.271 to -0.217) | 0.54 / 1.20 |

West edge's faster hours: +58% and coverage 0.625 / 0.837 at 0.3-0.45 m/s (60 cases), +132%
and 0.560 / 0.856 above 0.45 m/s (23 cases).

**W2. Where in the window** (V-CNN). West edge by distance to the domain edge, which there is
the ocean model's open western boundary:

| cells from the edge | share of cells | vector RMSE unseen / seen (m/s) | ratio | predicted / true RMS speed, unseen / seen | share of unseen squared error |
|---|---|---|---|---|---|
| 0-9 | 12.3% | 0.2950 / 0.2291 | 1.29 | 0.635 / 0.847 | 29.6% |
| 10-19 | 12.3% | 0.2698 / 0.2028 | 1.33 | 0.660 / 0.896 | 24.8% |
| 20-39 | 22.7% | 0.2040 / 0.1477 | 1.38 | 0.742 / 0.914 | 26.2% |
| 40+ | 52.7% | 0.1152 / 0.0823 | 1.40 | 0.965 / 0.901 | 19.4% |

By distance to the nearest path cell, unseen / seen ratio:

| site | 0 | 1-4 | 5-9 | 10-19 | 20+ cells |
|---|---|---|---|---|---|
| Ram Head | 1.10 | 1.17 | 1.32 | 1.39 | 1.36 |
| west edge | 1.18 | 1.26 | 1.45 | 1.58 | 1.31 |

Cells 20 or more from the path hold 49% of west edge's cells and 83% of its unseen squared
error; there the unseen V-CNN reaches 63% of the true RMS speed (81% seen). Ram Head: 51%,
78%, 80% / 86%.

**W3. Boundary in training.** Within 10 cells of the western edge lies 0.1% of the west edge
fold's training exposure and 0.2-0.4% of the folds that train on west edge (0.2% with no site
held out), against 12.3% of the west edge window (and 12.3% again at 10-19 cells, where the
folds have 0.3-1.0%). The fold keeps 33 of the 58 windows that touch the western edge.

**W4. Direction** (share of kinetic energy by the direction the water flows toward, %):

| set | E | NE | N | NW | W | SW | S | SE |
|---|---|---|---|---|---|---|---|---|
| training, every fold (range) | 3-11 | 2-4 | 2-3 | 8-22 | 50-65 | 5-15 | 1-2 | 2-3 |
| west edge, test hours | 1 | 1 | 1 | 52 | 23 | 1 | 5 | 16 |

Overlap with training: west edge 0.391 with its unseen fold and 0.455 (0.406-0.545) with the
seen folds; the other sites' unseen overlaps are 0.681-0.790.

**Checks** (independent code on the laptop, 105 checks, all pass). W1 with scipy's own t
interval: max difference 6e-17. W2 from the saved predictions, which reproduce the
diagnostic's per-case V-CNN errors exactly, with path distances from a k-d tree instead of a
distance transform: 7e-16. W3 with window coverage built by looping over corners, in the
file's orientation: exact. W4 from `full_dataset.mat` with numpy histograms: training shares
within 7e-15, test shares and overlaps within 3e-10 (test fields read in float64 rather than
through the dataset's float32 path).

**Follow-up verdict.**
1. West edge's error gap is what its speed predicts (candidate a, for the error). At matched
   speed it is no larger than Ram Head's (+12% vs +29% at 0.1-0.2 m/s, +36% vs +48% at
   0.2-0.3); its +48% overall comes from having more fast hours.
2. Its calibration fails beyond its speed (candidate a fails for calibration). At matched
   speed its coverage drop is about twice Ram Head's (-0.091 vs -0.031, -0.142 vs -0.077;
   intervals do not overlap), with unseen SSR 0.83 and 0.69 against 1.20 and 0.98. Even seen,
   its spread is the tightest relative to its error (SSR 1.11 and 1.09 vs 1.22 and 1.20) and
   its coverage the lowest of the four sites (0.864).
3. Not the boundary as such (b): the unseen / seen ratio is flat from the edge inward (1.29 to
   1.40). The band next to the open boundary is the hardest region for every model, though:
   within 10 cells of it the seen V-CNN's error is 0.229 m/s (0.082 beyond 40 cells), the
   unseen V-CNN reaches 64% of the true speed (85% seen), and no fold trains there much.
4. Not clearly the path distance (c): the ratio rises with distance at both sites, a little
   faster at west edge out to 19 cells (1.18 to 1.58 vs 1.10 to 1.39), but beyond 20 cells it
   is 1.31 vs 1.36.
5. Its flow direction is unusual for every fold (d, in part): 68% of its kinetic energy flows
   NW or SE, while every fold's training flows mostly W (50-65%). Its overlap with training is
   the lowest of the four sites for every fold (0.39-0.55; elsewhere 0.68-0.94), seen or not,
   so direction does not separate unseen from seen (0.391 vs 0.455).

So west edge fails when unseen because it is fast, like every site, and because its spread
is too small for its error at any speed, a little when seen and much more when unseen. Its
NW-SE flow and the open boundary make it hard for every model; neither explains the
unseen-seen gap. What sets the residual model's spread there is not tested: that needs its
per-cell spread, i.e. re-sampling VCNN-Residual on the GPU.

Limits: W2 uses the V-CNN, not VCNN-Residual; speed bins hold 45-85 cases per site and their
intervals are optimistic (test hours 9 h apart); W3 and W4 describe the data, not the models.

### Follow-up 2: where west edge loses coverage

Asked 2026-12-02 after the west edge follow-up; questions and reading written before running.
Script `diagnose_spread.py` (box GPU); outputs in `results/exp02/diagnostic/spread/`.

VCNN-Residual is re-sampled exactly as the evaluation sampled it (V-CNN mean one case at a
time, 20 draws x 50 DDIM steps, draw seed = case index, each fold's own conformal factor) for
the 200 test hours at west edge and at Ram Head, the control (a similar error gap, coverage
that holds better), under all four folds. Its per-case errors, coverage and SSR must
reproduce `per_case.csv`. Per ocean cell and component: the ensemble mean's error, the
calibrated sigma, and whether the 90% interval covers the truth. Grouped by:

- **P1.** distance to the nearest path cell (0, 1-4, 5-9, 10-19, 20+ cells);
- **P2.** distance to the nearest domain edge (0-9, 10-19, 20-39, 40+ cells);
- **P3.** true cell speed (0-0.1, 0.1-0.2, 0.2-0.4, above 0.4 m/s), with the ensemble mean's
  RMS speed beside the true one;
- **P4.** component (u east-west, v north-south).

Per group, unseen and seen (mean of the three folds that trained there): coverage, spread (RMS
calibrated sigma), RMS error, their ratio (SSR), and the group's share of the site's coverage
gap: its share of cells times (seen - unseen coverage), over the site's whole gap. A group
holding under 1% of a site's cells is not reported.

Reading. Where the coverage gap sits names the mechanism, and several can hold: 10 or more
cells from the path, with the unseen spread there no larger than the seen, means the model
does not widen its intervals where the flow runs on past the observations; the fastest cells
means the spread does not follow the speed the model under-predicts; the v component at west
edge but not at Ram Head means the north-south spread, learned on mostly east-west training
flow, is too small (W4); within 20 cells of the western edge means the boundary. West edge's
weak calibration even when seen is read from the same tables, against Ram Head's seen columns.

### Follow-up 2 results (2026-12-02)

Ran on the box in 31 min (scipy 1.18.1, numpy 2.5.5, torch 2.14.1); full tables in
`results/exp02/diagnostic/spread/spread.md`, ensembles in `ens.npy` (106 MB). Overall
calibrated coverage, unseen / seen: west edge 0.701 / 0.864, Ram Head 0.854 / 0.901. Every
cell below is unseen / seen; spread and error are component RMS in m/s; "gap" is the group's
share of the site's coverage gap.

**P1. Distance to the nearest path cell** (cells):

| site | group | cells | coverage | spread | error | SSR | gap |
|---|---|---|---|---|---|---|---|
| west edge | 0 | 3.9% | 0.915 / 0.954 | 0.0063 / 0.0068 | 0.0070 / 0.0056 | 0.90 / 1.22 | 1% |
| west edge | 1-4 | 13.9% | 0.859 / 0.932 | 0.0236 / 0.0238 | 0.0296 / 0.0216 | 0.80 / 1.10 | 6% |
| west edge | 5-9 | 12.4% | 0.806 / 0.920 | 0.0477 / 0.0464 | 0.0640 / 0.0430 | 0.75 / 1.08 | 9% |
| west edge | 10-19 | 20.3% | 0.735 / 0.896 | 0.0626 / 0.0607 | 0.0993 / 0.0631 | 0.63 / 0.96 | 20% |
| west edge | 20+ | 49.4% | 0.599 / 0.810 | 0.0726 / 0.0809 | 0.1738 / 0.1306 | 0.42 / 0.62 | 64% |
| Ram Head | 0 | 3.8% | 0.967 / 0.958 | 0.0046 / 0.0043 | 0.0033 / 0.0033 | 1.39 / 1.31 | -1% |
| Ram Head | 1-4 | 13.7% | 0.937 / 0.931 | 0.0187 / 0.0156 | 0.0172 / 0.0141 | 1.09 / 1.11 | -2% |
| Ram Head | 5-9 | 11.6% | 0.905 / 0.923 | 0.0403 / 0.0335 | 0.0422 / 0.0315 | 0.96 / 1.06 | 5% |
| Ram Head | 10-19 | 20.3% | 0.857 / 0.904 | 0.0553 / 0.0467 | 0.0669 / 0.0487 | 0.83 / 0.96 | 21% |
| Ram Head | 20+ | 50.6% | 0.811 / 0.881 | 0.0789 / 0.0635 | 0.0932 / 0.0677 | 0.85 / 0.94 | 77% |

**P2. Distance to the nearest domain edge** (cells; Ram Head's window starts 22 cells from one):

| site | group | cells | coverage | spread | error | SSR | gap |
|---|---|---|---|---|---|---|---|
| west edge | 0-9 | 12.3% | 0.556 / 0.805 | 0.0707 / 0.0920 | 0.2052 / 0.1550 | 0.34 / 0.59 | 19% |
| west edge | 10-19 | 12.3% | 0.551 / 0.806 | 0.0630 / 0.0789 | 0.1878 / 0.1417 | 0.34 / 0.56 | 19% |
| west edge | 20-39 | 22.7% | 0.609 / 0.850 | 0.0581 / 0.0705 | 0.1421 / 0.1038 | 0.41 / 0.68 | 34% |
| west edge | 40+ | 52.7% | 0.810 / 0.897 | 0.0600 / 0.0515 | 0.0810 / 0.0563 | 0.74 / 0.92 | 28% |
| Ram Head | 20-39 | 44.9% | 0.842 / 0.891 | 0.0669 / 0.0560 | 0.0842 / 0.0623 | 0.79 / 0.90 | 47% |
| Ram Head | 40+ | 55.1% | 0.864 / 0.909 | 0.0602 / 0.0474 | 0.0657 / 0.0467 | 0.92 / 1.02 | 53% |

**P3. True cell speed** (m/s; last column the RMS speed, true and the ensemble mean's):

| site | group | cells | coverage | spread | error | SSR | gap | RMS speed: true, mean |
|---|---|---|---|---|---|---|---|---|
| west edge | 0-0.1 | 26.4% | 0.868 / 0.917 | 0.0569 / 0.0538 | 0.0606 / 0.0523 | 0.94 / 1.03 | 8% | 0.060, 0.097 / 0.088 |
| west edge | 0.1-0.2 | 23.6% | 0.790 / 0.885 | 0.0609 / 0.0647 | 0.0795 / 0.0733 | 0.77 / 0.88 | 14% | 0.151, 0.162 / 0.165 |
| west edge | 0.2-0.4 | 29.9% | 0.671 / 0.850 | 0.0608 / 0.0678 | 0.1157 / 0.0915 | 0.53 / 0.74 | 33% | 0.296, 0.256 / 0.282 |
| west edge | above 0.4 | 20.1% | 0.422 / 0.791 | 0.0680 / 0.0773 | 0.2350 / 0.1584 | 0.29 / 0.49 | 46% | 0.563, 0.379 / 0.494 |
| Ram Head | 0-0.1 | 35.3% | 0.932 / 0.939 | 0.0617 / 0.0462 | 0.0521 / 0.0373 | 1.18 / 1.24 | 5% | 0.061, 0.092 / 0.075 |
| Ram Head | 0.1-0.2 | 32.1% | 0.872 / 0.905 | 0.0618 / 0.0511 | 0.0623 / 0.0485 | 0.99 / 1.05 | 23% | 0.150, 0.142 / 0.146 |
| Ram Head | 0.2-0.4 | 28.2% | 0.766 / 0.866 | 0.0644 / 0.0554 | 0.0919 / 0.0655 | 0.70 / 0.85 | 61% | 0.280, 0.230 / 0.250 |
| Ram Head | above 0.4 | 4.4% | 0.668 / 0.778 | 0.0773 / 0.0661 | 0.1487 / 0.1055 | 0.52 / 0.63 | 11% | 0.471, 0.359 / 0.386 |

**P4. Component:**

| site | group | coverage | spread | error | SSR | gap |
|---|---|---|---|---|---|---|
| west edge | u (east-west) | 0.725 / 0.869 | 0.0675 / 0.0697 | 0.1261 / 0.0951 | 0.54 / 0.73 | 44% |
| west edge | v (north-south) | 0.677 / 0.858 | 0.0545 / 0.0617 | 0.1386 / 0.1001 | 0.39 / 0.62 | 56% |
| Ram Head | u (east-west) | 0.876 / 0.904 | 0.0692 / 0.0575 | 0.0817 / 0.0605 | 0.85 / 0.95 | 30% |
| Ram Head | v (north-south) | 0.833 / 0.897 | 0.0567 / 0.0446 | 0.0666 / 0.0472 | 0.85 / 0.94 | 70% |

**Checks.** The re-sampling reproduced `per_case.csv` exactly: every per-case difference in
vector RMSE, CRPS, calibrated coverage and SSR is 0 in all four folds. On the laptop, from
`ens.npy` (md5-checked against the box) with independent code, 70 checks pass: per-case
metrics by my own formulas (scipy normal quantile, closed-form CRPS) match `per_case.csv`
within 4e-8 m/s for RMSE, 4e-9 m/s for CRPS, 1.4e-7 for SSR and 1.3e-4 for coverage (one
cell-component at the interval edge, float64 against the evaluation's float32), and all 66
group statistics, with k-d tree path distances and digitize/bincount grouping, within 2e-16.

**Follow-up 2 verdict** (against the reading written before the run):
1. **Away from the path: held.** 84% of west edge's coverage gap lies 10 or more cells from
   the path (70% of its cells). There its unseen spread is no larger than the seen, about equal
   at 10-19 cells (0.0626 vs 0.0607 m/s) and smaller beyond (0.0726 vs 0.0809), while its error
   is 1.57 and 1.33 times the seen. Ram Head's gap sits in the same cells (98%), but there the
   unseen spread is 1.18 and 1.24 times the seen, so its coverage holds better.
2. **Fastest cells: held.** Cells above 0.4 m/s are 20% of west edge's cells and carry 46% of
   its gap; cells above 0.2 m/s are 50% and carry 78%. From the slowest to the fastest bin the
   unseen spread rises from 0.0569 to 0.0680 m/s while the error rises from 0.0606 to 0.2350.
   In the fastest cells the unseen spread is below the seen (0.0680 vs 0.0773) and the
   ensemble mean's RMS speed is 0.379 m/s against a true 0.563 (0.494 seen).
3. **v component: did not hold.** v carries 56% of west edge's gap but 70% of Ram Head's. The
   unseen v spread is about 0.8 of the u spread at both sites (0.0545 vs 0.0675, 0.0567 vs
   0.0692 m/s); only at west edge is the v error the larger one (0.1386 vs 0.1261 m/s), so v's
   SSR there is 0.39 against u's 0.54, while at Ram Head both are 0.85.
4. **Boundary: did not hold as a boundary effect.** The 20 cells next to the western edge hold
   38% of the gap from 25% of the cells, but cells 20-39 from it are as over-represented (34%
   from 23%), and both bands are the fast part of the window (RMS true speed 0.42-0.43 and
   0.35 m/s, against 0.21 beyond 40 cells). What is specific to the place is the seen models'
   spread, which rises toward the edge (0.0515 to 0.0920 m/s); the unseen model's stays
   between 0.058 and 0.071.
5. **West edge's seen weakness** (0.864 against Ram Head's 0.901) is lost 20 or more cells
   from the path (0.810 vs 0.881) and in fast cells. At matched cell speed the two sites' seen
   coverage is within 0.022 (0.917, 0.885, 0.850, 0.791 against 0.939, 0.905, 0.866, 0.778),
   so most of it is west edge's larger share of fast cells (20% above 0.4 m/s against 4%).

So the unseen model's spread at west edge grows with distance from the path about as the seen
models' does (0.006 to 0.073 m/s), but hardly with flow speed or place. Its error grows much
faster where the fast flow runs on past the path and is under-predicted: 20 or more cells out,
the ensemble mean's RMS speed is 0.198 m/s against a true 0.312 (0.265 seen). The seen models
put more spread where they learned the flow is fast, toward the edge; an unseen model cannot.
Flow direction and the boundary are not separate causes.

Limits: two sites and the same 200 test hours (9 h apart); the groups overlap, since cells far
from the path, near the edge and fast are often the same cells, so the tables locate the gap
but do not separate causes; why the Ram Head fold's unseen spread is 1.07-1.34 times the seen
in every group is not tested.
