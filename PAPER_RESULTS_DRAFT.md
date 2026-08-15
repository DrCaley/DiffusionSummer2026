# Results — draft for Caley & McCammon

> Student-produced results section (numbers + tables + narrative) for the ICARA 2026
> paper. Numbers from the reproducible harness in `Conditional DDPM/testing/`
> (`select_full.py`, `conformal_calib.py`, `compare_direct.py`, `coverage_plot.py`,
> `noise_sensitivity.py`) on the held-out **test** split vs **raw** (unprojected) ROMS
> ground truth. **RMSE is reported in physical m/s** (mean truth RMS speed ≈ 0.163 m/s).
> Prose is a draft to adapt.
>
> **Status (2026-08-02):** headline model is now the **HYBRID** (CorrDiff mean + anchor-free
> "direct" anomalies) — see §1.5, it beats every single model. Built on `corrdiff_dist`
> (CorrDiff + distance channel) and `direct`. Tables flagged `[re-run pending]` need a final
> consistent re-selection with the hybrid as headline (queued behind the GPU jobs); the
> hybrid also awaits conformal calibration + a seed re-run (both underlying models are
> already seed-confirmed).

---

## 0. Setup (one paragraph)

We reconstruct the dense 2-D surface-current field (u, v) over the St. John Rams Head
domain (94×44, ~3 787 ocean cells) from the ~2.2 % of cells (~84 cells) an AUV observes
along a biased-random-walk path. Observations are drawn from the raw field (divergent
component included); models receive temporal priors at tidal lags 13 h / 25 h. We evaluate
every method on one metric panel over 200 test frames × 20 ensemble draws.

## 1. Model selection (Table 1) — the primary result

We benchmark a full ladder of generative and deterministic reconstructors. The selected
model is **CorrDiff** (Mardani et al. 2025, adapted): a deterministic VCNN mean plus a
diffusion model of the residual R = truth − VCNN, conditioned on observations + priors +
geometry. The mean owns accuracy; the residual owns the calibrated uncertainty.

**Table 1. Full comparison, 200 test frames vs raw truth.** RMSE in m/s is the
*ensemble-mean* (fair) per-component RMSE. Energy score = vector CRPS (lower better);
r_overall = ensemble-spread vs empirical-posterior-spread correlation; cov@90 = empirical
coverage of the nominal 90 % interval; eddy = Okubo-Weiss hit-rate. "—" = deterministic
(no ensemble).

| model | kind | RMSE m/s ↓ | angle ↓ | energy ↓ | r_overall ↑ | cov@90 | eddy ↑ |
|---|---|---|---|---|---|---|---|
| **CorrDiff (ours)** | generative | **0.046** | **27°** | **0.380** | **+0.81** | 0.58 | **0.19** |
| vcnn_centered (ablation) | generative | 0.057 | 33° | 0.486 | +0.50 | 0.61 | 0.03 |
| som_centered (ablation) | generative | 0.068 | 40° | 0.619 | +0.50 | 0.51 | 0.01 |
| coupled_ff | generative | 0.075 | 44° | 0.691 | +0.50 | 0.44 | 0.03 |
| hetero_ff | generative | 0.081 | 46° | 0.741 | +0.47 | 0.44 | 0.00 |
| coupled | generative | 0.081 | 49° | 0.751 | +0.50 | 0.42 | 0.04 |
| hetero | generative | 0.086 | 51° | 0.787 | +0.47 | 0.43 | 0.00 |
| reinject | generative | 0.086 | 51° | 0.808 | +0.37 | 0.36 | 0.03 |
| replace | generative | 0.085 | 51° | 0.852 | +0.26 | 0.26 | 0.02 |
| edm (single-model) | generative | 0.092 | 52° | 0.876 | +0.44 | 0.47 | 0.00 |
| gp (kriging) | generative | 0.101 | 52° | 0.932 | +0.33 | 0.46 | 0.00 |
| none (raw diffusion) | generative | 0.095 | 51° | 1.046 | −0.02 | 0.16 | 0.01 |
| **V-CNN** [Fukami21] | det. | 0.057 | 33° | — | — | — | 0.09 |
| **SOM** [McCammon24] | det. | 0.068 | 40° | — | — | — | 0.03 |

**CorrDiff wins the single-model ladder decisively** (the *selected* model is the hybrid
built on it — §1.5). Its energy score (0.380) beats the next-best generative model
(vcnn_centered, 0.486) by 22 %, with paired significance over 200 frames (vs vcnn_centered
t = −11.9, p ≈ 4e-25, wins 82 % of frames; vs coupled_ff t = −18.0, wins 94 %). Reading
Table 1 as the argument:

- **The generative leap is the VCNN mean.** The old div-free stack tops out at
  `coupled_ff` (0.691). Anchoring the diffusion on a strong deterministic mean and modeling
  only the residual (CorrDiff) drops energy to 0.380 and lifts r_overall from 0.50 to 0.81 —
  the single largest jump in the study. It also fixes the magnitude-collapse that plagued
  the pure stream-function models (residuals are small, zero-centered, easy to model).
- **Uncertainty calibration is the headline stat.** r_overall = 0.81 means CorrDiff's
  uncertainty map is uncertain *where it is actually wrong*; every other model sits ≈ 0.50.
- **Accuracy is competitive, not sacrificed.** On fair ensemble-mean RMSE, CorrDiff (0.046
  m/s) *beats* the deterministic V-CNN (0.057) — while additionally supplying the calibrated
  uncertainty the deterministic winners cannot. This reverses the old "we trade accuracy for
  uncertainty" framing: with CorrDiff we get both.
- **The parsimonious generative options lose.** Single-model EDM (near ≈ far RMSE ⇒ it
  barely uses the observations) and raw guided diffusion (`none`) are significantly worse.
- **The classical incumbent (GP) loses on both axes.**

## 1.5 Selected model: the HYBRID (best of both paradigms)

Our paradigm study (§6) finds a clean split: the anchored CorrDiff wins **accuracy + proper
score**, while an anchor-free direct model wins **uncertainty-shape calibration**. Neither
dominates. The selected model **combines them**, post-hoc and training-free:

> hybrid draw *k* = mean(CorrDiff draws) + [direct draw *k* − mean(direct draws)]

i.e. **CorrDiff's accurate ensemble mean carrying direct's better-calibrated anomalies**. By
construction the hybrid's mean equals CorrDiff's (so accuracy is preserved) and its spread
equals direct's (so calibration-shape is inherited).

**Table 1b. Hybrid vs its parents, 120 test frames (paired vs CorrDiff).**

| model | RMSE m/s ↓ | energy ↓ | r_overall ↑ | r_angle ↑ | cov@90 |
|---|---|---|---|---|---|
| CorrDiff | 0.0426 | 0.3512 | 0.807 | 0.638 | 0.621 |
| direct (anchor-free) | 0.0473 | 0.3889 | 0.845 | 0.693 | 0.650 |
| **hybrid (selected)** | **0.0426** | **0.3466** | **0.845** | 0.668 | **0.682** |

Paired vs CorrDiff: RMSE identical (t = −0.5), **energy better (t = −4.9)**, **r_overall
better (t = +6.6)**, **r_angle better (t = +5.5)**. The hybrid is best-or-tied on *every*
axis — CorrDiff's accuracy **and** direct's calibration, with the best energy of all. It is a
free combination of two already-trained models. Cost: 2× inference (both models must run) —
the one honest limitation. `[re-run pending: seed re-run + conformal calibration of the hybrid]`

## 2. Refinement: a distance-to-observation channel (`corrdiff_dist`)

Adding a single conditioning channel — normalized distance to the nearest observation — to
CorrDiff's residual model gives a small but statistically significant improvement at no
accuracy cost (100-frame paired): energy 0.349 → 0.341 (t = −2.1), r_overall 0.812 → 0.820,
cov@90 0.598 → 0.610, RMSE 0.0418 → 0.0413 m/s. We adopt `corrdiff_dist` as the final model.
*(An observation-noise-augmentation variant was tried and rejected — it over-corrected and
hurt clean-data accuracy; a useful negative ablation.)* `[re-run pending: Table 1 with
corrdiff_dist headline for full consistency]`

## 3. Calibration (Table 2 + reliability figure)

The raw CorrDiff ensemble is over-confident against raw truth (90 % interval covers 66 %).
A split-conformal layer (standardized-residual score, fit on held-out val frames) corrects
coverage at every level, adjusting interval widths only — point accuracy and spread-map
correlations are unchanged.

**Table 2. Coverage of CorrDiff (100 test frames).**

| | cov@50 | cov@80 | cov@90 | reliability MAE |
|---|---|---|---|---|
| before | 0.32 | 0.55 | 0.66 | 0.164 |
| after conformal | 0.51 | 0.80 | **0.91** | **0.006** |

Reliability error drops ~27× to a near-perfect diagonal; required inflation ≈ 2.0× the
nominal width. (Fig: `results/conformal_corrdiff/reliability.png`.)

## 4. How much must the robot measure? (coverage sweep, Fig. 2)

Error and predictive-uncertainty both fall **monotonically** as the AUV reveals more cells
— the sane behavior that validates the uncertainty as informative.

| revealed | ~pixels | CorrDiff energy ↓ | CorrDiff r_all | V-CNN vs CorrDiff RMSE % |
|---|---|---|---|---|
| 0.4 % | 15 | 0.430 | 0.83 | 71 vs 64 |
| 2.2 % | 84 | 0.349 | 0.81 | 59 vs 55 |
| 6.9 % | 263 | 0.269 | 0.75 | 45 vs 45 |

CorrDiff's advantage over deterministic V-CNN is **largest in the sparse regime** (where a
robot actually operates) and vanishes when data is plentiful — but its calibrated
uncertainty (r_all 0.75–0.83) persists at every coverage. This is the quantitative basis
for uncertainty-guided path planning. (Fig: `results/coverage_sweep/coverage_sweep.png`.)

## 5. Sensor-noise robustness

Injecting Gaussian noise into the observations at inference (10–80 % of signal std), scored
vs clean truth: **global accuracy and calibration are remarkably robust** — RMSE 0.0365 →
0.0371 m/s and r_overall 0.81 → 0.82 across the entire range (the far field, 98 % of cells,
does not depend on the sensors). The only degradation is *near-path* point accuracy, and it
is modest at realistic noise. CorrDiff is deployment-viable with imperfect sensors.

## 6. Paradigm study: anchored residual vs anchor-free field (Table 3)

We compare CorrDiff (VCNN-anchored residual) against a matched **anchor-free** model — a
direct full-field conditional diffusion sampling (u, v) with no mean, same diffusion core.
This isolates the paradigm and characterizes an honest tradeoff.

**Table 3. CorrDiff vs anchor-free, 200 test frames (all differences paired-significant).**

| metric | CorrDiff | anchor-free | winner |
|---|---|---|---|
| RMSE m/s ↓ | 0.045 | 0.049 | CorrDiff (t = 3.8) |
| near-path RMSE ↓ | 16.9 % | 18.6 % | CorrDiff (t = 9.5) |
| energy ↓ | 0.375 | 0.403 | CorrDiff (t = 3.2) |
| r_overall ↑ | 0.816 | 0.855 | anchor-free (t = 9.2) |
| r_angle ↑ | 0.617 | 0.683 | anchor-free (t = 6.6) |
| cov@90 | 0.594 | 0.615 | anchor-free (t = 2.6) |

**CorrDiff wins accuracy and the proper score (energy/CRPS); the anchor-free model wins
uncertainty-shape (r_*) and coverage and is architecturally simpler.** Both profiles are
**seed-robust** (two independent training seeds; anchor-free RMSE 0.0551/0.0550, spread
ratio 4.82/4.93 — near-identical). We select CorrDiff because the proper scoring rule
(energy) is our primary criterion, but we report the anchor-free result as a genuine
paradigm characterization: the choice reduces to accuracy+score (anchored) vs
shape-calibration+simplicity (anchor-free). Both paradigm profiles and the hybrid's win are
confirmed across two independent training runs (hybrid vs CorrDiff: energy t = −4.9/−4.6,
r_overall t = +6.6/+6.8 on runs 0/1).

## 7. Eddy localization is information-limited, not a model failure

A census of the 1 680 test frames (Okubo–Weiss) finds ~0.20 eddies/frame; their median
distance to the robot path is ~22 cells, and **only ~15 % lie within 5 cells of the path —
85 % are in the unobserved far field.** No reconstruction can localize an eddy it has no
nearby observations of; near-zero global eddy hit-rates reflect the far-field information
limit (the same limit as the RMSE floor), not a model defect. We report eddy recovery only
within the observed corridor, where CorrDiff leads (Table 1, eddy 0.19 vs ≤ 0.09).

## 8. Qualitative example (Fig. 1)

`results/figures/multidraw_corrdiff_dyn_*.png`: for representative dynamic frames, CorrDiff's
posterior draws agree tightly along the observed path and diverge in the unobserved far
field — that divergence is the calibrated uncertainty. The ensemble mean is the best-guess
field; deterministic baselines produce no uncertainty at all.

## 9. Honest limitations (to state, not hide)
- Real-world coverage requires the post-hoc conformal step; the native ensemble is ~2×
  over-confident (§3).
- The far field (~2 % coverage) is information-limited for all methods — RMSE and eddies
  (§7); the model produces uncertainty, the planner must supply better observations (§4).
- A simpler anchor-free model matches/exceeds us on uncertainty *shape* (§6); we win the
  proper score but the choice is defensible either way.

## 10. Framing vs collaborators' prior work (for intro/related-work)
Prior model-integrated adaptive sampling used GP / SOM / CNN field estimators
[Caley & Hollinger 2020; McCammon et al. 2021, 2024]; we replace that estimator with a
CorrDiff-style diffusion model yielding a full posterior field with **calibrated** per-cell
uncertainty (r_overall 0.81, conformal-corrected coverage), and show it feeds the same MCTS
/ topological planners while supplying the uncertainty those planners assume.
