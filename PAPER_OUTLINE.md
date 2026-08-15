# Paper Outline — Divergence-Free Calibrated Generative Uncertainty for Sparse Ocean-Current Reconstruction

> Living planning doc. Status: DRAFT skeleton (2026-07-29). Target submission ~Sept–Oct 2026.
> Scope: the **ML-model conference paper**. The real-robot AUV deployment is a SEPARATE WHOI
> journal paper — keep the boundary clean, cite each other.

---

## 1. Target venue & framing

- **Venue:** ICARA, OCEANS, or an applied/robotics ML workshop (NOT IROS/ICRA main track).
- **Framing:** applied ML / systems + design-journey + calibration study. **NOT** a novel-method
  claim (single-method novelty is dead — see §6 threats).
- **UPDATED POSITIONING (2026-08-02):** the winning model is now **CorrDiff** (deterministic VCNN
  mean + residual diffusion), NOT the div-free stream-function pipeline (that is now the *design
  journey / ablation ladder* that motivates CorrDiff). Two consequences:
  1. **We now win accuracy AND uncertainty.** On fair ensemble-mean RMSE, CorrDiff (0.046 m/s) *beats*
     Voronoi-CNN (0.057) — the old "we lose raw accuracy" caveat is retired. Lead with **both**.
  2. New contribution: an honest **paradigm study** — anchored-residual (CorrDiff) vs anchor-free
     conditional diffusion — showing a clean, seed-confirmed accuracy-vs-calibration-shape tradeoff.

## 2. Title candidates

1. *Divergence-Free Generative Reconstruction of Sparse Ocean Currents with Calibrated Uncertainty for Autonomous Sensing*
2. *Physically-Constrained Diffusion for Sparse Tidal-Current Reconstruction: A Calibration Study*
3. *From a Robot's Path to the Whole Ocean: Div-Free Diffusion with Honest Uncertainty*

## 3. Contribution paragraph (honest)

We present an end-to-end system that reconstructs dense 2D ocean-current vector fields from the
~2% of grid cells an AUV observes along its path, with calibrated per-cell uncertainty. The
selected model is a **CorrDiff-style decomposition** — a deterministic mean (Voronoi-CNN) plus a
diffusion model of the residual — adapted to AUV-path sparsity. Contributions: (1) this
decomposition resolves the **magnitude-collapse** failure of end-to-end diffusion on this task and
yields a model that beats the deterministic Voronoi-CNN baseline on **accuracy** (ensemble-mean RMSE
0.046 vs 0.057 m/s) while additionally providing uncertainty it cannot; (2) **calibrated** per-cell
uncertainty (r_overall 0.81 vs an empirical neighbour-posterior analog; proper scoring rules;
split-conformal coverage 0.66→0.91) — the pillar; (3) an honest **paradigm study**, anchored-residual
vs anchor-free conditional diffusion, with a seed-confirmed accuracy-vs-calibration-shape tradeoff;
(4) a **coverage sweep** quantifying error/uncertainty vs how much the robot reveals, and its use for
informative path planning. We further document — as a **design journey** — the div-free
stream-function pipeline and its magnitude collapse (which motivated CorrDiff), and provide ablations
(distance-channel refinement, a rejected noise-augmentation variant, backbone/noise/sampler) that
justify each choice.

## 4. Section-by-section outline

1. **Introduction** — AUV sparse sensing; why plausible *div-free* fields + uncertainty (not a blurry
   mean) matter for eddy localization and planning; the 4-part contribution.
2. **Related work** — see §7 map. Position vs GenDA / Asefi / Thuerey / div-free-diffusion; vs
   Voronoi-CNN / GP; vs GP-based IPP.
3. **Problem setup & data** — Rams Head domain, 94×44 grid, ~3787 ocean cells, hourly frames,
   div-free (Leray) target, temporal priors (M2 tide, lags 13h/25h), biased-walk path model.
4. **Method** —
   - 4.1 Stream-function diffusion (curl(ψ) ⇒ exact div-free); conditional channel-concat (12 ch).
   - 4.2 The magnitude-collapse problem (perception–distortion framing) → two-head decomposition
     (diffusion direction × heteroscedastic magnitude); coupled sampling; Helmholtz reprojection.
   - 4.3 Uncertainty: ensemble spread; calibration protocol (empirical neighbour-posterior analog).
   - 4.4 Fast sampling (DPM-Solver++), device notes.
5. **Experiments** —
   - 5.1 Reconstruction accuracy vs baselines (VCNN, SOM, GP) — CorrDiff wins fair ensemble-mean RMSE
     (0.046 vs VCNN 0.057 m/s); VCNN still tightest *on* the observed path (near-field).
   - 5.2 **Uncertainty quality** (the headline): CRPS, coverage/reliability, spread-skill, r-analog.
   - 5.3 Eddy-localization eval (catalog-based hit rate, cyclonic/anticyclonic).
   - 5.4 Ablations: hard div-free vs soft residual; backbone (UNet vs FNO); noise prior; sampler;
     ensembling; x0 vs v (magnitude collapse); [EDM single-model rebuild — go/no-go].
   - 5.5 In-sim active-sensing demo (uncertainty → next path → error drop).
6. **Discussion / limitations** — moderate real-world (raw) calibration; div-free discards ~12%
   divergent energy; far-field information limit; time-invariance of the shipped library model.
7. **Conclusion** + pointer to the WHOI robot-deployment paper.

## 5. Figure / table plan (mapped to data status)

| # | Artifact | Status |
|---|---|---|
| F1 | Teaser: path → dense div-free field + uncertainty map + eddies | ASSEMBLE (have components) |
| F2 | Method schematic (stream-fn + two-head + coupled fusion) | DRAW |
| T1 | Accuracy vs baselines (VCNN, GP, ours) — RMSE/angle, raw & div-free | HAVE (100-frame + Seth benchmark) |
| T2 | **Uncertainty quality: CRPS / coverage / reliability / spread-skill / r-analog** | **RUN (priority #1)** |
| F3 | Reliability diagram + spread-skill scatter | RUN |
| F4 | Eddy-localization: predicted vs catalog eddies, hit-rate | RUN (catalog exists) |
| T3 | Ablation: hard stream-fn vs soft PDE-residual | RUN (both implemented) |
| T4 | Ablation grid: backbone / noise / sampler / ensembling (mostly negatives) | ASSEMBLE (July dirs) |
| F5 | Magnitude-collapse diagnostic (std-decay curve; x0 vs v) | HAVE (probes) |
| F6 | In-sim active-sensing: error vs #planning-rounds | RUN |
| T5 | [EDM rebuild go/no-go: std-decay 0.96→? , calibration] | RUN (bet) |

## 6. Reviewer objections & rebuttals (prep)

- *"VCNN/regressors beat you on RMSE."* → No longer true: CorrDiff *uses* VCNN as its mean and beats
  it on fair ensemble-mean RMSE (0.046 vs 0.057 m/s) while adding the calibrated uncertainty VCNN
  cannot. VCNN remains tightest only on the observed path itself.
- *"GenDA / Asefi already do diffusion for sparse ocean state."* → They don't hard-enforce div-free,
  don't target AUV-path sparsity as a planning loop, and report less calibration rigor. We close the
  intersection; we cite and differentiate.
- *"Div-free discards divergent energy."* → ~12% (measured); acceptable for coherent-eddy fields;
  `full_field` Helmholtz-recombination option recovers it when needed.
- *"Two-head is a hack."* → Presented as an evidence-based design decision justified by the
  magnitude-collapse ablation; rebuild ablation shows the single-model tradeoff.

## 7. Related-work map (citations in `reference-litreview-2026` memory)

- Generative DA / ocean: SDA (Rozet 2023), **GenDA (Martin 2025)**, **Asefi 2025/2026**, ReconMOST.
- Conditioning: RePaint, DPS, ΠGDM, DDRM, **DDNM**, classifier-free guidance.
- Physics/div-free: stream-fn/Leray, **div-free-diffusion 2601.19368**, Shu 2023 (= our soft baseline),
  HDNet, Thuerey 2510.19971.
- Sparse-sensor DL: **Voronoi-CNN (Fukami 2021)**, Senseiver, Shallow Decoder.
- UQ/calibration: **Blau & Michaeli 2018**, SEEDS, conformal-for-weather.
- Samplers: DDIM, **DPM-Solver++**, **EDM**, v-pred.
- IPP/active sensing (WHOI-adjacent): GP-IPP (Krause; Hollinger), attentive-kernel, CNF+planner (Algorithms 2025).

## 8. Experiment priority queue

1. **Calibration metrics** (T2/F3) — CRPS, coverage, reliability, spread-skill on existing ensembles. *Pillar.*
2. **Eddy-localization eval** (F4) — catalog-based, oceanographer-legible.
3. **Hard vs soft physics ablation** (T3).
4. **In-sim active-sensing demo** (F6).
5. **EDM single-model rebuild** (T5) — Stage-1 go/no-go: single ψ + EDM on div-free data, measure
   std-decay (0.96→0.40 = still collapsed; ~0.9 = fixed). Either outcome is publishable.
6. Assemble negative-result ablations (T4) from July dirs.

## 9. Data-integrity / reproducibility to fix BEFORE numbers ship

- Reconcile `run50.log` vs `rmse_summary.txt` (base 0.161 vs 0.104; physics 0.092 vs 0.074).
- README DPS 0.0499 vs committed 100-seed 0.0583 — use the larger run everywhere.
- Seed the diffusion x_T so runs are reproducible.

## 10. Scope boundary (avoid salami-slicing)

- **THIS paper:** the ML model, physical constraints, calibration, in-*sim* active-sensing utility.
- **WHOI journal paper:** real-robot deployment, field trials (~Oct 2026), on-vehicle planning.
- Get Caley to bless the split; each paper cites the other.
