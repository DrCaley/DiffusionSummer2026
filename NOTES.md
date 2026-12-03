# Project notes

The single place for this project's history, results, decisions and open issues. Read it
before working on the project, and add to the timeline after every run (date, command, numbers
with units, verdict). README.md covers layout and how to run.

Last updated 2026-12-02.

## 1. Status (2026-12-02)

- **Goal:** reconstruct full 2D current fields (u, v) from the sparse observations an AUV
  collects along its path (about 2-4% of ocean cells), with calibrated uncertainty a planner
  can use to decide where to sample next.
- **Paper 1 (Ram Head)**: three physics-informed diffusion models (CorrDiff, Stream, DistAttn)
  against GP, SOM and V-CNN baselines, plus planning experiments. Submitted 2026-09-14, under
  review, decision expected 2027-01-31 (no rebuttal phase). The paper's own result tables
  stay out of this public repo until then.
- **Now:** generalize beyond the single 94 x 44 Ram Head crop to new locations, starting from
  the full-island dataset (section 3). Data blockers come first (section 6).
- **Latest result (Experiment 02, 2026-12-02):** each of the four test sites held out in
  turn. Unseen, VCNN-Residual's vector RMSE is 22-118% higher than when the site is in
  training (pooled 0.1259 vs 0.0772 m/s), most at the two fastest sites (north passage 0.2007
  vs 0.0921, west edge 0.1628 vs 0.1100), where calibrated 90% coverage falls to 0.655 and
  0.701. It still beats the V-CNN and the GP at every unseen site in RMSE and CRPS. A post hoc
  diagnostic traces north passage's failure mostly to flow faster than anything its fold
  trained on. West edge's error gap is what its speed predicts; its coverage is lost in fast
  flow far from the path, where the unseen spread grows with distance from the observations
  but hardly with flow speed. At both, the calibrated spread stays at its seen level while the
  error grows. Details in section 4, Phase 5, and
  `experiments/exp02_other_folds/README.md`.
- **Repos:**
  - this repo: data builders and training code (cleaned 2026-11-30, section 7);
  - [DDPMLibrary](https://github.com/DrCaley/DDPMLibrary): inference wrappers, shipped
    weights, the audited metric suite, and the paper-1 docs (`docs/PAPER_NUMBERS.md`,
    `docs/METHODS.md`, `docs/DATA_AND_STREAM.md`, ...), the source of truth for paper-1
    numbers; `main` = `cad0b0f`;
  - `belief_space_planning` (Seth McCammon, GitLab): MCTS planner, the GP and SOM
    baselines used in the paper, and the paper's experiment runs.
- **People:** Dr. Caley (PLU) and Seth McCammon (WHOI) lead and write the papers; the PLU
  students produce results. June-August contributors: Lin (baseline DDPM, losses, conditional
  DDPMs), Sam (noise schedules, VoronoiNet, stride; DistAttn with Lin), Joseph (noise variants,
  inference-method bench, time conditioning, RePaint models), Henry (div-free pipeline,
  Stream, CorrDiff, calibration, DDPMLibrary, audit).

## 2. Where things live

| what | where |
|---|---|
| raw data | `Datasets/full_datasets/{ramhead_dataset.mat, full_dataset.mat}` (gitignored) |
| training pickles | `Datasets/pickles/` (gitignored) |
| checkpoints | `Models/` (gitignored); shipped paper weights also in DDPMLibrary `src/ddpm_library/assets/` |
| local results from June-August | `_old_local/` (gitignored) |
| code deleted 2026-11-30 | git history at `96c4968` (tag `pre-cleanup-2026-11-30` if created) |
| RePaint training code | DDPMLibrary `research/repaint/` |
| GPU work | vast.ai box (ephemeral; anything only on it is lost when it dies, as on 2026-08-11) |
| experiments | `experiments/expNN_*/`: frozen spec (README.md), `run.sh`; outputs in `results/expNN/` and `Models/expNN/` (gitignored) |

## 3. Data

### Ram Head (paper 1)

| | |
|---|---|
| file | `ramhead_dataset.mat` (MATLAB v5), exported from `stjohn_hourly_5m_velocity_ramhead_v2.mat` |
| variable | hourly (u, v) at **5 m depth** from a ROMS run; the file names no model or DOI, so it is not citable until the provider supplies one |
| grid | 94 x 44 cells at 50.7 m (4.73 x 2.18 km), 18.2900-18.3096 N, 64.7248-64.6801 W; 3,787 ocean + 349 land cells |
| time | 17,040 frames, 2021-01-13 01:00 to 2022-12-24 00:00, exactly 1 h apart, no gaps; `ocean_time` is MATLAB datenum, time zone not recorded |
| order | stored (lon = 94, lat = 44, T); model tensors are `(N, 2, H = 94, W = 44)` with H = east-west |

Pickles, built by `data/build_chrono_dataset.py`:

| pickle | contents | used by |
|---|---|---|
| `data.pickle` | first split: three arrays (94, 44, 2, N) = 9,180 / 1,965 / 1,965 in ~21-frame time-scattered blocks, so ~80% of val/test targets had no real 13 h / 25 h prior | June RePaint models, `stream/train_magnitude.py` |
| `data_raw_chrono.pickle` | one continuous (17040, 2, 94, 44) array, splits as target-index lists, built with `--n_iter 0` | CorrDiff, SOM |
| `data_divfree_chrono.pickle` | same, Helmholtz-projected (20 POCS iterations): removes 99% of divergence, moves vorticity 1% | Stream |

Chronological split: 336 h (14-day) blocks, 51 of them, labelled train x5, val, test in a
repeating pattern; the first 25 frames and 48 frames at each block boundary are dropped
(adjacent hours correlate ~0.95, and 48 > 25 so no prior crosses a split). Result: train
11,639 / val 1,680 / test 1,680 targets, 2,041 frames dropped (12%); every split covers both
years and all tide phases. Normalisation is std only, **0.114603 m/s** on train ocean cells,
mean 0 not subtracted so directions survive. Priors are `fields[i-13]` and `fields[i-25]`;
the lags came from autocorrelation (adjacent frames 0.907, random pairs 0.267, lag 13 0.599,
lag 25 0.571; `data/lag_autocorrelation.py`).

Physics fact that shaped everything: these currents are **not divergence-free**. The
divergent part carries **14% of the energy**, so the best any divergence-free field can do is
the projection of the truth, **0.0613 m/s RMSE** on held-out frames (CorrDiff gets 0.0665,
Stream 0.1039). That is a hard ceiling for Stream, not a tuning result.

### Full island (current work)

| | |
|---|---|
| file | `full_dataset.mat` (HDF5 v7.3; `us`, `vs` (18192, 242, 329) float32, `h`, `mask`, `lat_rho`, `lon_rho`, `ocean_time`) |
| grid | 242 x 329 at 50.6 m (12.2 x 16.7 km), axis-aligned; axis 0 = latitude (ascending), axis 1 = longitude |
| time | 18,192 hourly frames, 2021-01-05 to 2023-02-02, no gaps |
| extra | bathymetry `h` 5-49 m; 55,888 valid ocean cells (~15x Ram Head); 11 non-overlapping Ram-Head-sized tiles with >= 60% ocean |
| Ram Head inside it | rows 22-65, cols 173-266 (lat/lon match to 1e-10 deg); Ram Head's first hour is index 192 |

Found 2026-11-30, to resolve before any training on it:

1. **It is not the same variable as the Ram Head file.** At identical grid points and hours,
   `us/vs` differs from the 5 m Ram Head data by 0.15 m/s RMS (correlation 0.4-0.9) and the
   NaN masks differ. Probably the surface layer or another run. Ask the provider. Until then,
   full-island numbers are not comparable with paper 1, and any Ram Head comparison needs the
   crop re-extracted from this file.
2. **The original builder had two bugs (never run; rewritten 2026-11-30).** (a) 2,075 cells
   inside `mask` are NaN in every hour (1,238 in u, 1,508 in v, 671 in both; static over time;
   all coast-adjacent) and were never zeroed, so the FFT projection would have turned every
   frame all-NaN. (b) It kept lat x lon order, but the models need H = east-west, so divergence
   and curl would have been taken along the wrong axes. The rewrite (`data/build_full_island_
   dataset.py`) treats all 2,075 cells as land, stores (hour, 2, 329, 242) as a memory-mapped
   `.npy`, aligns the 14-day blocks with the Ram Head calendar, and checks itself (`--verify`).
3. **Flow regimes differ.** North-channel and west-edge tiles have 18-20% of cells faster
   than Ram Head's 99th-percentile speed; the east bays average ~0.07 m/s.

## 4. History

### Phase 1: unconditional DDPM and RePaint (2026-06-02 to 06-22)

Units: June-July summary files never state a unit for RMSE (the data was described both as
"normalised" and as raw m/s), so compare these numbers only within this phase. Sampling was
unseeded: identical RePaint configurations gave 0.0752 to 0.1055.

- **06-02/04, Lin**: unconditional epsilon-DDPM (cosine, T = 1000, 14.9 M UNet) with RePaint
  inpainting (r = 10 resamplings); best val loss 0.00327 (epoch 155). A 150-step biased walk
  beat a random walk: 0.1146 +- 0.0217 vs 0.1865 +- 0.1847 (10 val samples). GP (Matern 2.5)
  0.2011 +- 0.0786, ~75% worse.
- **06-04, Sam**: VoronoiNet (Voronoi layer + UNet). Walk-trained on walk paths
  0.0488 +- 0.0125; scattered-trained ~0.018 on scattered sensors but ~0.089 on walk paths.
- **06-04/12, Lin**: auxiliary losses. Curl+div at weight 0.1 was unstable (val loss 0.006 ->
  113). Seven losses at weight 1.0, 50 samples x 10 seeds: wasserstein 0.078757, curl_div
  0.078773, stream_function 0.085514, eps only 0.087574, spectral 0.146051. curl_div
  recommended, spectral dropped, and 10-sample evaluations judged too noisy.
- **06-05/16, Sam**: noise schedules (100 epochs, r10): quadratic 0.1147 +- 0.0326 best,
  linear 0.2397 +- 0.1766 worst (Lin's re-evaluation: quadratic 0.07334, linear 0.13983).
  Cosine-offset sweep: cosine s = 0.10 at 300 epochs 0.0971 +- 0.0209 best; geometric fell
  to 0.4293.
- **06-11/15, Joseph**: colored-noise and "true divergence-free noise" DDPMs; no metrics
  written; files deleted on 06-16.
- **06-13/16, Lin**: FiLM-conditional DDPM: path conditioning 0.1023 +- 0.0327, Voronoi
  conditioning 0.1271; Voronoi-primed conditional DDPM with free sampling 0.1094 +- 0.0270
  vs eps + RePaint 0.1281.
- **06-16/18, Henry**: divergence-free noise + PPR 0.109 with mean |div| 0.002 vs RePaint on
  the same model 0.118-0.155; colored div-free noise 0.155 (abandoned); Okubo-Weiss eddy
  finder; angle/magnitude split with a GP speed regressor (speed RMSE 0.0372 / 0.0596).
- **06-22, Sam**: stride study (eps + 0.002 curl_div, 150 epochs): the linear schedule had
  the best val loss (0.00019, epoch 147); at strides 1/5/10/20/50 it scored
  0.1156/0.0799/0.0870/0.0712/0.0913. This "linear + 0.002 curl_div" model became the
  baseline for Joseph's bench and later the RePaint models.

### Phase 2: two parallel tracks (2026-06-23 to 07-20)

**Henry: conditional, divergence-free stream-function pipeline.**
- 06-23: chronological dataset (section 3) so every target has real 13 h and 25 h priors.
- A stream-function network (predict scalar psi, output its curl, so the field is
  divergence-free by construction) beat epsilon prediction on near-field angle error,
  8.4 deg vs 22.7 deg (5 samples).
- The conditional stream model collapsed in magnitude (best epoch 89, val 0.604);
  v-prediction put 53% of energy at high frequency vs 1.4% in the truth. Kept x0 prediction
  plus a magnitude network and a spread loss.
- 06-25/30: fixed the div-free noise operator; magnitude fusion with directional spread;
  heteroscedastic magnitude UNet; calibration probes.
- 07-01 (100 test frames): r_angle +0.713 +- 0.152, r_magnitude +0.713 +- 0.144, r_overall
  +0.589 +- 0.118, RMSE 77.8% +- 32.9 of truth speed. Fusion cut whole-ocean MSE from
  0.01406 to 0.00756 (m/s)^2; Helmholtz reprojection took RMSE from 79.4% to 71.7%.
- 07-02: classifier-free guidance, distance-to-path channel and a vorticity loss added;
  bathymetry alignment fixed; full-island builder written (never run). 07-09: DPM-Solver++
  fast sampler.

**Joseph: inference-method bench on the unconditional linear + curl_div model** (T = 1000,
stride 10).
- 07-01 (20 seeds): RePaint r10 0.0783, r1 0.1064, DPS 0.1007; with step size 0.04, DPS
  0.0499 and RePaint+DPS r1 0.0508, so "DPS at 0.04: best accuracy, fast". Noise types:
  red best at r10 (0.10250 vs white 0.12856) but worst at r1 (0.19970 vs 0.10750).
- 07-03/13: St. John time conditioning (RePaint r1): tidal zero-init 0.12385 < base 0.14272
  < calendar 0.14875 < tidal 0.15034; hour-of-day 0.29095. "The one unambiguous win is tidal
  zero-init", but the base model was trained without the curl_div term the others had.
- 07-08 (100 seeds): RePaint+DPS r1 0.0585, DPS 0.0610, r10 0.0905, r1 0.1159; DDIM+DPS
  0.0569. Averaging N RePaint draws: 0.1015 (N = 1) -> 0.0806 (N = 20).
- 07-13: FNO-DDPM 0.1041 vs UNet 0.0746 (DPS, 50 seeds); physics-informed model helps r1
  (0.1211 vs 0.1726) and hurts DPS (0.0887 vs 0.0694); latent DPS 0.068626 vs pixel
  0.052042; supervised autoencoder 0.060219.
- Committed 07-20: MCG 0.0478 beat DiffPIR 0.0705, PiGDM 0.1125, DDNM 0.1220, CoPaint 0.1704
  (20 seeds); MCG vs DPS tied over 300 runs (0.0610 vs 0.0611); step-size sweep: MCG 0.0437
  at 0.04; flow matching + MCG 0.0646; Palette 0.0814; real 68-cell trajectory DDIM+DPS
  0.0483; perceptual loss 0.1187 vs 0.1245 (20 seeds), a win that vanished at 100 seeds.
- 08-05/07: time-conditioned linear model with the 13 h / 25 h priors (DPS 0.0410, MCG
  0.0414), FNOHetero 0.0585 (0.0532 with MCG warm start), LDM 0.0683 at 100 seeds. The two
  linear models became DDPMLibrary's `RePaint` and `RePaintUncond`.

June-July experiment families:

| family | best result | outcome |
|---|---|---|
| RePaint on an unconditional DDPM | r10 0.0752 (20 seeds), 0.0905 (100) | superseded by guided sampling, then by trained conditioning |
| noise schedules | cosine s = 0.10, 0.0971 | linear + curl_div became the baseline (lowest at every stride) |
| structural losses | curl_div 0.078773 vs eps 0.087574 | kept as 0.002 x curl_div; spectral dropped |
| colored / red noise | red 0.10250 at r10, but 0.19970 at r1 | unsuccessful |
| perceptual loss | 20-seed win gone at 100 seeds (MCG 0.0889 vs 0.0869) | unsuccessful |
| latent diffusion | 0.0683 vs pixel 0.0520 | unsuccessful |
| autoencoder | one pass 0.0870 vs RePaint r10 0.1347 | diffusion's value is samples and uncertainty, not point RMSE |
| neural operator | FNO-DDPM 0.1041 vs UNet 0.0746; FNOHetero 0.0585 | unsuccessful |
| physics-informed | helps r1, hurts DPS | unsuccessful |
| time / tidal conditioning | tidal zero-init 0.12385 vs base 0.14272 | the 13 h / 25 h priors won instead |
| DPS / MCG guidance | MCG 0.0437 (10 seeds) | kept in the RePaint models (step 0.04) |
| other samplers | DPM-Solver++ + MCG 0.0666, Restart 0.0926 | none adopted |
| GP | 0.2011 | baseline |
| VoronoiNet | 0.0488 | its layer reused in Lin's conditional DDPM; not the paper's V-CNN |
| div-free noise + PPR + stream function | 0.109, near-field 8.4 deg | became Stream |

### Phase 3: conditional models and the CorrDiff selection (2026-07-13 to 08-15)

Units: "norm." = normalised energy score / CRPS; "%" = per-draw vector RMSE over truth RMS
speed; RMSE in m/s = ensemble mean, per component.

The selected model changed six times; each step supersedes the one before:
`coupled` (07-29) -> `coupled_ff` (07-30) -> `vcnn_centered` (07-30) -> **CorrDiff** (07-31)
-> hybrid, called "settled" (08-02/03) -> `corrdiff_dist` + split conformal (08-11)
-> `corrdiff_sigma` (08-15).

- **07-13/14**: Stream pipeline ported to DDPMLibrary, `full_field` option added. 16 frames vs
  raw truth: Stream 0.081 m/s / 37.1 deg, full_field 0.072 / 31.4, V-CNN 0.066 / 31.6.
- **07-29**: first selection harness (40 frames x 30 draws) picks `coupled` (Stream direction
  + magnitude fusion): r_overall +0.593, CRPS 0.263, energy 0.425 (norm.), cov@90 0.601.
- **07-30**: 200-frame `select_full`: `coupled_ff` best, energy 0.691; conformal took its
  cov@90 from 0.48 to 0.88. `vcnn_centered` (V-CNN mean + coupled_ff anomaly) beat it,
  energy 0.458 vs 0.626 (t = -5.1, n = 100).
- **07-31**: **CorrDiff** (V-CNN mean + a diffusion model of the residual, after Mardani et
  al.) tops the 200-frame selection: energy 0.380, RMSE 0.0458 m/s vs V-CNN 0.0565,
  r_overall 0.81, cov@90 0.58, eddy 0.19; vs vcnn_centered t = -11.9, wins 82% of frames.
  Split conformal: cov@90 0.66 -> 0.91, reliability MAE 0.164 -> 0.006. Honest claim: it
  matches the best deterministic baseline's accuracy and adds calibrated uncertainty; its
  point-accuracy edge over V-CNN alone is modest (~3%).
- **08-01**: CorrDiff v2 (three changes bundled) fails. Adding only the distance-to-observation
  channel (`corrdiff_dist`) is a small significant win: energy 0.349 -> 0.341 (t = -2.1),
  RMSE 0.0418 -> 0.0413 m/s, 100 frames. Lessons: trust >= 100-frame runs (a 3-frame smoke
  test and a 50-frame run both misjudged it); change one thing at a time.
- **08-02**: anchor-free "direct" diffusion: CorrDiff wins accuracy and the proper score over
  200 frames (RMSE 0.045 vs 0.049 m/s, energy 0.375 vs 0.403, t = 3.2); direct wins the
  uncertainty shape (r_overall 0.855 vs 0.816).
- **08-03**: code audit found no training-math bugs. Trainers were unseeded.
- **08-03 to 08-11**: kernel analog baseline, sensor-noise pilot then the sigma dial, v3,
  hybrid_v3, xattn, Mondrian conformal, sampler step sweep, a CRPS/reliability harness.
- **08-11**: decision **corrdiff_dist + split conformal** (q ~ 1.9); the hybrid (CorrDiff mean
  + direct anomalies) was dropped: same mean so same accuracy, two models, an uncited graft,
  and conformal erases its calibration edge. The main GPU box died and the noise5 / v3
  checkpoints were lost. Speed: 50-step DDIM 1.1 s per field, 16-step DPM-Solver++ ~0.35 s.
- **08-15**: metric suite closed; commit `79016d5` settles on **corrdiff_sigma** (trained on
  observation noise sigma ~ U(0, 0.10) of field std with the noise level as an input channel,
  a "sensor-error dial"; later recognised as Cascaded Diffusion's conditioning augmentation).
  corrdiff becomes the no-dial ablation.
- **08-23**: commit `c28a4df` adds `obs_timing=timed` (each reading taken when the robot
  reaches the cell, 0.628 cells per 30 s). DDPMLibrary adds DistAttn and the GP.
- **08-31**: commit `e78d631` adds a vorticity-loss CorrDiff; lambda = 1 vs 0 tied on every
  metric after 3,000 steps.

Decision table, 08-11 (60 frames x 20 draws, seed 0; CRPS, RMSE, width in m/s):

| method | CRPS | RMSE | angle (deg) | near-path % | raw ECE | width@90 |
|---|---|---|---|---|---|---|
| corrdiff | 0.0194 | 0.0360 | 22.6 | 16.1 | 0.165 | 0.1231 |
| hybrid | 0.0193 | 0.0360 | 22.6 | 17.1 | 0.120 | 0.1274 |
| direct | 0.0219 | 0.0409 | 24.5 | 18.1 | 0.147 | 0.1355 |
| V-CNN | 0.0337 | 0.0466 | 29.6 | 13.8 | - | - |
| coupled_ff | 0.0370 | 0.0599 | 36.7 | 48.8 | 0.257 | 0.2540 |
| kernel analog | 0.0426 | 0.0756 | 49.1 | 117.0 | 0.019 | 0.2416 |
| SOM | 0.0455 | 0.0608 | 38.4 | 39.1 | - | - |
| GP | 0.0565 | 0.0896 | 46.7 | 19.2 | 0.259 | 0.4630 |

120-frame headline: CRPS 0.0239 vs V-CNN 0.0386 m/s; RMSE 0.043 vs 0.053 m/s.

Canonical table, 08-15 (40 frames x 20 draws, seed 0; fair CRPS, RMSE, width in m/s):

| method | fCRPS | RMSE | angle | SSR | width90 |
|---|---|---|---|---|---|
| hybrid | 0.0190 | 0.0370 | 25.0 | 0.89 | 0.1249 |
| corrdiff | 0.0192 | 0.0370 | 25.0 | 0.76 | 0.1209 |
| corrdiff_sigma | 0.0193 | 0.0375 | 24.7 | 0.84 | 0.1222 |
| direct | 0.0202 | 0.0392 | 25.4 | 0.85 | 0.1311 |
| V-CNN | 0.0367 | 0.0500 | 32.9 | - | - |
| kernel analog | 0.0398 | 0.0747 | 49.5 | 1.25 | 0.2445 |
| coupled_ff | 0.0399 | 0.0666 | 43.1 | 0.49 | 0.2694 |
| SOM | 0.0434 | 0.0561 | 34.8 | - | - |
| GP | 0.0570 | 0.0930 | 54.2 | 0.43 | 0.4168 |

This table does not support the 08-15 note that corrdiff_sigma "strictly dominates"; that
claim matched a different run (the sigma row of the 08-13 structural table: SSR 0.94, ECE
0.089, width 0.1207). Why only the sigma row changed is not recorded.

Negative results in this phase:

| idea | result | why dropped |
|---|---|---|
| EDM v1 / v2 (07-29) | v1 angle 75 deg vs 32, divergence 0.333 vs 0.017; v2 energy 0.876 at 200 frames, near-path error = far-field | non-divergence-free noise; ignores the observations |
| CorrDiff v2 bundle (08-01) | RMSE 0.048 vs 0.037 m/s, near-path 38 vs 16%, cov@90 0.30 vs 0.64 (60 frames) | noise_max 0.3 over-corrected; three changes at once |
| prior-aware mean | better than V-CNN alone (val 0.067 vs 0.080) | the residual already does the correction |
| direct, anchor-free (08-02) | RMSE 0.045 vs 0.049 m/s, energy 0.375 vs 0.403 | less accurate; kept as an ablation |
| xattn | RMSE 0.0650 m/s, near-path 87%, energy +48% (120 frames) | decisive negative |
| v3 analog residual | CRPS 0.0269, RMSE 0.0488 m/s, near-path 50% | accuracy wrecked |
| hybrid_v3 | CRPS 0.0239, RMSE 0.0426, ECE 0.018, near-path 45% | draws violate the observations |
| kernel analog | CRPS 0.0467 vs 0.0239 (120 frames) | inaccurate; kept as a baseline |
| vorticity loss (08-31) | tied on every metric | no effect |

August metric definitions (code at `96c4968`, `Conditional DDPM/testing/`):
- CRPS per cell and component: (1/M) sum |x_i - y| - (1/2M^2) sum sum |x_i - x_j|; fair
  CRPS divides the spread term by 2M(M-1). Energy score = vector CRPS (July's ranking metric).
- RMSE: ensemble mean, per component, times data_std. Near-path %: per-draw vector RMSE on
  cells <= 3 from the path over truth RMS speed.
- cov@90 had two definitions (ensemble quantile interval, e.g. 0.58; Gaussian mu +- z sigma,
  e.g. 0.66 "before conformal"). Raw ECE: mean |empirical - nominal| coverage over levels
  0.1-0.9. Width@90 after conformal. SSR = sqrt(mean ensemble variance) / RMSE of the mean.
- r_overall / r_angle: correlation of the model's spread map with an empirical spread map
  from the 40 nearest real frames; demoted on 08-11.
- Eddy: Okubo-Weiss detection, same polarity within 5 cells.

Superseded on 08-31 by DDPMLibrary work: with realistic 2 h timed observations CorrDiff and
DistAttn tie and a plain CNN matches both unless CorrDiff gets its priors (all August tables
used simultaneous observations); the conformal factor 1.6787 assumed simultaneous
observations, and 2 h collection needs 3.9142 (intervals 2.3x too narrow); the Okubo-Weiss
eddy metric is biased by divergence; the two RMSE conventions in use differ by sqrt(2).

### Phase 4: the three paper models and the September audit (2026-08-15 to 09-14)

Configurations as shipped in DDPMLibrary (`docs/METHODS.md`, `config.py`):

| | CorrDiff | Stream | DistAttn |
|---|---|---|---|
| params | 16.90 M = 14.97 residual UNet + 1.93 V-CNN | 28.89 M = 14.96 direction + 13.93 magnitude, plus V-CNN 1.93 M for the curl-free part | 17.78 M |
| conditioning | 11 channels: observations + distance-to-observation, priors at 13 h and 25 h, geometry | 10 channels | tokens [x, y, u, v, age]; no priors |
| loss | v-prediction, Min-SNR(5) MSE; cosine schedule, T = 1000 | x0 MSE (Min-SNR 5) + 1.0 (1 - cos theta) + 0.2 (rms ratio - 1)^2, div-free noise; magnitude: Gaussian NLL + 0.05 TV | eps MSE + 0.002 curl/div + 1.0 observation term; linear schedule, T = 1000 |
| data | `data_raw_chrono` | `data_divfree_chrono` | `data_interp` (old 70/15/15 split) |
| training | 200 epochs (best 199), lr 2e-4, batch 16, EMA 0.999 | direction best epoch 78 (METHODS: of 300 at lr 2e-4, batch 6; DATA_AND_STREAM: 80 epochs at lr 5e-5, unresolved); magnitude best epoch 14 of 25 | 150 epochs warm-started from Sam's base (best 142) |
| sampler | 50-step DDIM, 20 draws, 1 h observation cutoff | DPM-Solver++ 2 steps, 20 draws, full field; magnitude fusion breaks below 5 draws | stride 10, 20 draws |
| conformal factor | 2.1801 (simultaneous observations: 1.6787) | 3.155 (earlier 2.909, 3.304, 3.165, 3.147; docs still say 3.162 / 3.165) | 1.490 (earlier 1.621, 1.3592) |

Stream is three networks: the direction net predicts a scalar stream function and outputs its
curl; the magnitude net predicts per-cell speed mean and log-variance; the V-CNN supplies the
curl-free part the stream function cannot produce (added to the ensemble mean only). Each of
20 draws keeps its direction and gets its own speed z-score rescaled to the magnitude net's
mu + sigma z, then the field is reprojected to divergence-free.

Audit changes (DDPMLibrary):
- **09-02 (v0.8.0)**: all predictors return calibrated uncertainty by default; coverage at a
  90% target went CorrDiff / Stream / DistAttn 0.834 / 0.489 / 0.737 -> 0.904 / 0.912 /
  0.898. Stream ships its no-spread weights; sampler 6 -> 2 steps; curl operators unified.
- **09-04**: uncertainty smoothing sigma 0.8 -> 3.2; DistAttn draws 10 -> 20; RePaint stride
  1 -> 5; warnings when n_draws or stride differ from what the factor was fitted at.
- **09-05**: discrete projection symbol sin(2 pi f) (the old one left 1.1e-3 divergence vs
  1.2e-4; costs +0.000646 RMSE); seed aliasing fixed (neighbouring cases had shared 19 of 20
  draws); factors refit; Seth added a dummy `priors` argument to DistAttn.
- **09-07 to 09-11**: priors projected with `leray_project` (factor 3.155, accuracy tied);
  Stream `cond_ch = 12`; non-finite observations dropped with a warning. `main` = `cad0b0f`.

Ablation findings (paired bootstrap unless noted):
- **Observation age**: a 1 h cutoff on CorrDiff's observations is -8.2% RMSE (CI [-0.0102,
  -0.0010]) with 34% narrower intervals; with priors -9.9%, without priors +2.5% (tied).
  DistAttn +15.5%, GP +10.9%, Stream +1.0% (n.s.) under the same change.
- **Conformal factor depends on collection time**: 1.6787 simultaneous, 2.2006 at 1 h,
  3.9142 for the full 2 h track.
- **Stream defaults**: `full_field=False` +12.5% RMSE, `n_draws=1` +3.8%, both +18.8%. 2 vs
  6 sampler steps 0.08651 vs 0.09194 (1 step 0.08186, but vorticity correlation drops to
  0.528). Without the magnitude net 0.08651 -> 0.10352 (+16%), factor 3.162 -> 11.497.
- **Stream spread term**: removing it improves vorticity RMSE (-0.00101), r(sigma, error)
  (0.289 vs 0.225) and width (0.2351 vs 0.2563); a from-scratch 120k-step run without it ties
  the shipped checkpoint (0.08714 vs 0.08651). Dropped 09-02.
- **Structural loss terms do nothing measurable**: CorrDiff vorticity loss tied; Stream
  vorticity loss +0.0048 / +0.0101 vorticity correlation at lambda 1 / 5; magnitude TV term
  inert (-0.000005 RMSE); DistAttn curl/div term tied in 40-epoch retrains.
- **Draw counts**: CorrDiff 10 draws worse on all five metrics, 40 no better than 20; Stream
  20 confirmed; DistAttn 20 vs 10 better on 4 of 6 with 14% narrower intervals. CorrDiff keeps
  50 sampler steps (80 buys 0.9% for 60% more compute).
- **RePaint ties CorrDiff** (v1b -0.0021, CI [-0.0079, +0.0028]) at 41x the cost.
- **Staleness**: CRPS +19.2% for CorrDiff, +21.3% for RePaint as observations age; four fixes
  were null.
- **Eddy metric**: Okubo-Weiss detection is biased by divergence (adding a curl-free part
  moves it 0.458 -> 0.042); FFT vs Poisson projections reverse the model ranking. Eddy-IoU
  comparisons between models with different divergence are confounded.
- **Scattered observations (08-28)**: GP beats CorrDiff with priors by 0.0035 m/s RMSE.
  Withholding priors costs CorrDiff +0.0148 m/s.
- **Hardware**: same seed on MPS vs CUDA, single cases differ by up to 0.224 m/s;
  aggregates match.

Internal benchmark (DDPMLibrary `ocean_bench_v1`: 40 cases, 2 h observation track, 3,749
cells, vector RMSE in m/s). PAPER_NUMBERS marks the DistAttn and Stream rows stale since
2026-09-05; they were never regenerated.

| model | RMSE | angle (rad) | CRPS | raw cov | factor | calibrated cov | width | v1b RMSE / CRPS / blind cov |
|---|---|---|---|---|---|---|---|---|
| CorrDiff (1 h) | 0.0618 | 0.6842 | 0.0242 | 0.908 | 1.009 | 0.920 | 0.174 | 0.0566 / 0.0228 / 0.9171 |
| DistAttn | 0.0738 | 0.7875 | 0.0282 | 0.801 | 1.3592 | 0.891 | 0.164 | 0.0728 / 0.0286 / 0.8943 |
| Stream | 0.0865 | 0.8663 | 0.0389 | 0.435 | 3.162 | 0.894 | 0.207 | 0.0834 / 0.0329 / 0.9101 |

Also: V-CNN 0.0791 m/s / 0.8220 rad, GP 0.1254 / 1.0908, RePaint 0.0595 / 0.7039.
Vorticity RMSE: CorrDiff 0.01219 (corr 0.725), DistAttn 0.01385 (0.634), Stream 0.01822
(0.518), zero field 0.01889. Correlation of predicted sigma with error: 0.447 / 0.414 /
0.231. Spread-skill on the simultaneous task: CorrDiff 1.19, RePaint 0.70, DistAttn 0.62,
Stream 0.50, GP 0.30. Seconds per field on a Titan Xp: CorrDiff 1.2, DistAttn (10 draws)
16.1, Stream 0.3, RePaint 49.7, GP (CPU) 7.0.

### Phase 5: submission to now (2026-09-14 to 12-02)

- 2026-09-14: paper 1 submitted; its experiments ran in Seth's planner.
- No commits to this repo or DDPMLibrary from mid-September until the 2026-11-30 cleanup.
- 2026-11-30: next goal set (generalize to new locations); full-island data inspected
  (section 3); repo cleaned and reorganized (section 7).
- 2026-11-30: window rules settled (60-95% ocean, a headland tip inside, clear of the held-out
  site + 1 km, training hours only); test sites Ram Head, north passage, east bays, west edge.
- 2026-11-30 (06:52 UTC 12-01): **Experiment 01 launched** (VCNN-Residual, Ram Head held out;
  spec `experiments/exp01_ramhead_fold/README.md`) on a vast.ai RTX 3060. Dataset build
  `afc0632e333a`: data_std 0.163309 m/s; 12,576 train / 1,680 val / 1,799 test hours; 16,978
  allowed windows, 11,266 in the Ram Head fold.
- 2026-12-01 (16:27 UTC): **Experiment 01 done**; results in the spec and `results/exp01/`.
  V-CNN best validation vector RMSE 0.1139 m/s (epoch 134). Test, 200 hours per site, Ram
  Head never seen: VCNN-Residual 0.0942 m/s vs V-CNN 0.0979 and GP 0.1246; CRPS 0.0357 vs
  0.0502 (V-CNN MAE) and 0.0499; calibrated 90% coverage 0.854 (GP 0.825), 0.801 in the
  eddy-active third. Seen sites, same hours: north passage 0.0917, east bays 0.0384, west
  edge 0.1101 m/s, coverage 0.87-0.94. Verdict: best of the three at the unseen site, but
  the gain over the V-CNN mean is small there (3.8%, against 5-18% at the seen sites) and
  calibration fitted in the training region under-covers. Relative to current speed, Ram
  Head's error matches east bays', so one fold cannot separate "unseen" from "harder site".
- 2026-12-01: **Experiment 02 set up** (`experiments/exp02_other_folds/`): the other three
  folds with experiment 01's recipe, plus a cross-fold analysis fixed before the run (each
  site unseen in one fold vs seen in three, same test cases). Every fold now has its own
  validation cases in `fold_cases.json` (Ram Head's are experiment 01's; `cases.json` and
  the dataset id unchanged). Experiment 01's slow GP was diagnosed: each worker started 64
  OpenBLAS threads on the box's 7.7-core quota; with one thread a case takes 0.4 s instead of
  about 100 s, and errors agree within 2e-5 m/s. The code that ran experiment 01 is archived
  in `results/exp01/code_as_run/` (gitignored). Pre-launch checks on the box: all four folds
  pass the dataset rules; experiment 01's checkpoints re-scored with the new code
  (`results/exp02/ramhead`) match experiment 01 exactly for VCNN-Residual and V-CNN on all
  800 cases, GP within 2e-5 m/s; evaluation took 27 min instead of 6.5 h.
- 2026-12-01 (20:06 UTC): **Experiment 02 launched** (`run.sh`: north passage, east bays,
  west edge, then `cross_fold.py`), same box; expected about 10.5 h.
- 2026-12-02 (06:31 UTC): **Experiment 02 done** (10 h 25 min); results in the spec,
  `results/exp02/` and `results/exp02/cross_fold.md`. VCNN-Residual vector RMSE, unseen vs
  seen (mean of the three folds that trained there): Ram Head 0.0942 vs 0.0690 m/s (+37%),
  north passage 0.2007 vs 0.0921 (+118%), east bays 0.0461 vs 0.0377 (+22%), west edge 0.1628
  vs 0.1100 (+48%); pooled gap +0.0488 m/s (+0.0444 to +0.0531), unseen worse in 87% of
  cases. V-CNN gaps similar (+24% to +85%). Calibrated 90% coverage unseen / seen: 0.854 /
  0.901, 0.655 / 0.911, 0.942 / 0.927, 0.701 / 0.864. Paired at each unseen site,
  VCNN-Residual still beats its V-CNN and the GP in RMSE and CRPS, but the GP's coverage holds
  better at north passage (0.963) and west edge (0.809). Verdict: an unseen site costs most
  where the flow is fastest, and calibration fitted on the training region fails there; Ram
  Head's experiment-01 error was mostly the cost of being unseen (0.0690 m/s when seen). All
  numbers re-computed independently from the per-case files.
- 2026-12-02: **Experiment 02 post hoc diagnostic** (`experiments/exp02_other_folds/diagnose.py`,
  README section "Post hoc diagnostic"; questions and reading written before running; outputs
  `results/exp02/diagnostic/`). North passage is mostly a speed-range problem: holding it out
  drops the fold's training p99 speed to 0.473 m/s (0.80-0.85 in the other folds), 24.5% of
  its test cells are faster and carry 54% of the unseen V-CNN's squared error, and the unseen
  V-CNN reproduces 67% of the true RMS speed (92% seen); in-range cells are still 1.55 times
  worse. West edge is not (0.7% of cells above its fold's p99); cause open. At every site the
  unseen penalty grows with the hour's speed. Calibration fails where the residual model's
  spread stays at its seen level (0.95 and 0.94 times) while the error grows (2.18 and 1.48
  times). Ran on the box after the laptop failed the V-CNN reproduction check (Voronoi ties,
  section 5).
- 2026-12-02: **West edge follow-up** (`experiments/exp02_other_folds/diagnose_west_edge.py`,
  README section "Follow-up: what makes west edge fail"; questions written before running;
  outputs `results/exp02/diagnostic/west_edge/`, including the box's V-CNN predictions for all
  800 cases and four folds). At matched speed west edge's unseen error gap is no larger than
  Ram Head's (+12% vs +29% at 0.1-0.2 m/s, +36% vs +48% at 0.2-0.3), so its gap is its
  speed; its coverage drop is about twice Ram Head's (-0.091 vs -0.031, -0.142 vs -0.077), so
  its calibration fails beyond its speed, with the spread too small even when seen. Not the
  open western boundary (unseen / seen ratio flat from the edge inward), not clearly distance
  from the path. Its flow runs NW-SE (68% of its kinetic energy) while every fold's training
  runs mostly W (50-65%), and the band next to the boundary is hard for every model; neither
  separates unseen from seen. What sets the residual model's spread there is untested (needs
  per-cell re-sampling on the GPU).
- 2026-12-02: **Follow-up 2: where west edge loses coverage**
  (`experiments/exp02_other_folds/diagnose_spread.py`, README section "Follow-up 2"; questions
  and reading written before running; outputs `results/exp02/diagnostic/spread/`, including the
  re-sampled VCNN-Residual ensembles at west edge and Ram Head under all four folds; box, 31
  min). The re-sampling reproduced `per_case.csv` exactly. 84% of west edge's coverage gap lies
  10 or more cells from the path and 78% in cells faster than 0.2 m/s. There the unseen spread
  is no larger than the seen while the error is 1.3-1.6 times: the spread grows with distance
  from the path (0.006 to 0.073 m/s) but hardly with speed (0.057 to 0.068 m/s from the slowest
  to the fastest cells, while the error goes from 0.061 to 0.235). At Ram Head the unseen
  spread is 1.07-1.34 times the seen in every group, which keeps its coverage. Not the v
  component (56% of west edge's gap, 70% of Ram Head's) and not a boundary layer (cells 20-39
  from the edge are as over-represented as the 20 next to it). West edge's weaker calibration
  when seen is mostly its larger share of fast cells (seen coverage within 0.022 of Ram Head's
  at matched cell speed).

## 5. Open issues

- DDPMLibrary PAPER_NUMBERS and METHODS still say "being regenerated (2026-09-05)"; the
  DistAttn and Stream benchmark rows predate the 09-05 fixes.
- RePaint's conformal factor is stale and stride 1 was never scored.
- DistAttn blind coverage is 0.883, below the 0.90 target.
- 38 cells carry a fabricated v = 0; vorticity RMSE has a 0.00225 floor artifact because
  predictions are zeroed on land and truth is not.
- The ROMS data has no citable source yet.
- Seth's planner zeroes priors and uses a single draw; fixing that is the cheapest gain for
  any planning experiment.
- Missing trainers: DistAttn and V-CNN (section 7).
- Voronoi ties (found 2026-12-02): where a cell is equally far from two path cells,
  `build_voronoi_input` takes whichever one scipy's cKDTree returns, and that differs between
  scipy 1.17.1 (laptop `.venv`) and 1.18.1 (GPU box). 4-30 cells per case differ; per-case
  V-CNN errors move by 1e-5 m/s typically and up to 0.004 m/s. Paths and the other input
  channels are identical. Experiment 01-02 numbers reproduce exactly only in the box's
  environment; a fixed tie-break (e.g. lowest path index) would change every V-CNN input, so
  it waits for the next retraining.

## 6. Next: generalizing to new locations

Order of work:
1. **Data first**: ask the provider which variable `full_dataset.mat` holds (or get a 5 m
   export). The builder is fixed (2026-11-30). Experiment 01 ran on the file as it is, with the
   field difference recorded (`experiments/exp01_ramhead_fold/README.md`).
   The other three folds ran as Experiment 02 (done 2026-12-02, section 4): the unseen-site
   gap is largest, and calibration fails, at the two fastest sites (north passage, west edge).
   Post hoc (2026-12-02): north passage's failure is mostly flow beyond its fold's training
   range (so that fold is already a regime-extrapolation test, item 7). West edge's error
   gap is its speed, and its coverage is lost in fast flow far from the path, where the unseen
   spread grows with distance from the observations but hardly with flow speed (follow-up 2).
   At both, the spread does not grow with the error when unseen.
2. **Spatial hold-out benchmark**: split the island into ~6 regions (Ram Head, south shelf,
   east bays, north channel, west sound, north shelf) with a guard band between them; train
   on some, test on held-out regions during held-out time blocks.
3. **Ram Head as the unseen site**: Ram Head specialist vs a generalist that never saw Ram
   Head vs a generalist that did. The specialist-generalist gap in m/s is the headline. The
   specialist must be retrained on the same variable.
4. **One location-agnostic recipe for all three models**: random-crop training; drop the
   absolute coordinate channels; add bathymetry and coast distance in metres; DistAttn
   tokens as metric offsets. Fully convolutional UNets then run on any window.
5. **Replace the 13 h / 25 h priors** with inputs available at a new site (tidal phase, the
   model's own previous estimate, or a coarse 2-5 km background degraded so it does not leak
   the truth).
6. **Baselines**: GP needs no training and already beat CorrDiff with scattered observations,
   so it is the key competitor at an unseen site; add the Helmholtz GP (Berlinghieri et al.,
   ICML 2023).
7. Then: regime extrapolation (train south, test north channel), calibration under shift,
   few-shot fine-tuning (1-14 days of new-site data), planning at several sites, and later a
   second island.

Location-bound pieces to change: `coord_x/coord_y` geometry channels in CorrDiff and Stream,
coast distance normalised by its own maximum, DistAttn positions normalised to the 94 x 44
grid, and DDPMLibrary's fixed 44 x 94 grid (`config.OCEAN_H/W`). The planner is not
grid-bound (bounds come from the field extent).

Literature to watch (one line each):
- Hafezi & Papalia, arXiv 2611.05776: generative forecast as the belief in closed-loop
  adaptive sampling (coarse SST/SSS, scalars, one domain). Closest threat to the planning
  story.
- Zhou et al., arXiv 2609.06135: no systematic diffusion advantage over a U-Net at high
  sparsity; conditional diffusion gives the more reliable uncertainty.
- GenDA (JAMES 2025), GenDA-URBAN (arXiv 2601.11440), Asefi et al. (arXiv 2507.06479,
  2604.02850), Manshausen et al. (JAMES 2025), Suresh Babu, Sadam & Lermusiaux (JAMES 2026):
  diffusion for ocean state from sparse data.
- Berlinghieri et al. (ICML 2023): Helmholtz-decomposed GP for currents.
- Ho et al. (arXiv 2106.15282): prior art for the sensor-noise dial.
- A quick search (2026-11-30) found no paper testing diffusion current reconstruction on
  regions held out from training; nearest: Asefi 2026 (unseen depths), ReconMOST
  (temperature), a single-region Gulf of Mexico ROMS emulator, SR-mixup on an idealized jet.

## 7. Code provenance and the 2026-11-30 cleanup

Missing from every repo:
- **DistAttn trainer**: never committed (`distattn/README.md`).
- **V-CNN trainer** for `Models/vcnn_weights.pt` (1,930,448 params): only the model file
  exists (`baselines/vcnn.py`, identical to DDPMLibrary `model/vcnn.py`). Sam's June
  VoronoiNet is a different model.
- **Paper GP and SOM**: they ran inside Seth's planner (`BeliefGP` with gpytorch, `BeliefSOM`).
  `baselines/` here holds the August research versions (Matern GP adapter, SOM codebook).

The cleanup: 25 kept files moved into per-method folders, 1,340 tracked files deleted (June-
August side experiments and their results, the August evaluation harness, root scripts and
logs, and the old notes, now folded into this file). Everything deleted is in git history at
`96c4968`. DDPMLibrary docs that cite old paths (`Conditional DDPM/...`, `Magnitude/...`,
`DDPM/model/...`) refer to that commit. New models are evaluated with
`ddpm_library.metrics` so numbers stay comparable to paper 1.

| old path | new path |
|---|---|
| `utils/{dataset,cond_dataset,paths,div_free_noise}.py`, `DDPM/model/{diffusion,model,divfree_projection}.py`, `Model Parameters/Loss Function/loss_functions.py` | `common/` |
| `utils/{build_chrono_dataset,build_full_island_dataset,bake_bathy_into_pickle,lag_autocorrelation,plot_mat_sample}.py` | `data/` |
| `Conditional DDPM/train_corrdiff.py`, `train_corrdiff_v2.py` | `corrdiff/` |
| `Conditional DDPM/train_cond.py` | `stream/train_direction.py` |
| `Magnitude/model.py`, `Magnitude/train.py` | `stream/magnitude_model.py`, `stream/train_magnitude.py` |
| `Magnitude/{mag_dataset,cond_mag_dataset,train_cond_mag,train_cond_mag_hetero}.py` | `stream/` |
| `Conditional DDPM/testing/baseline_adapters.py`, `SOM Baseline/som_baseline.py`, `Models/vcnn.py` (was untracked) | `baselines/` |
| `test_divfree_projection.py` | `tests/` |

Default paths fixed in the move: pickles default to `Datasets/pickles/...`, raw `.mat` files to
`Datasets/full_datasets/...`, checkpoints to `Models/...` (magnitude checkpoints moved to
`Models/magnitude/`), and the V-CNN module to `baselines/`. Smoke-tested 2026-11-30: every
script's `--help`, the projection unit test (8/8), CorrDiff v2 and base `--smoke` on the real
data, one-epoch runs of the Stream direction and all three speed-network trainers on a tiny
subset, and the SOM self-test.

## 8. Conventions

- Tensors are `(N, 2, H, W)` with H = east-west (x), W = north-south (y); channel 0 = u,
  1 = v. DDPMLibrary returns `(lat, lon, 2)`, so divergence in library orientation is
  du/d(axis 1) + dv/d(axis 0). Getting this backwards has produced a wrong table before.
- Report errors in m/s and say which RMSE convention (ensemble mean per component vs vector);
  they differ by sqrt(2).
- One training and evaluation recipe across all models; any per-model deviation must be
  justified and written down here.
- Judge changes on >= 100 frames with paired tests; change one thing at a time; seed runs.
- Calibrate with the conformal factor fitted at the deployed observation timing and draw count.
- Checkpoints in `Models/`, data in `Datasets/`, scripts run from the repo root.
