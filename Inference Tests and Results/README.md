# Inference Tests and Results
Papers used: 
Diffusion Posterior Sampling - https://arxiv.org/abs/2209.14687
Manifold Constrained Gradient - https://arxiv.org/abs/2201.09865
Repaint - https://arxiv.org/abs/2201.09865

*(formerly "Repaint vs DPS")*

This folder benchmarks diffusion-based inpainting for ocean-current-field reconstruction. A pretrained DDPM is given sparse observations along a simulated robot's path (a random-walk mask over the ocean grid) and asked to reconstruct the full 2-channel (u, v) velocity field. It has grown from a 3-method comparison into the project's central test bench: ~10 inference algorithms, ~10 model variants, uncertainty-calibration studies, and cross-architecture comparisons, all sharing the same evaluation harness so results are comparable across scripts.

---

## 1. The model

### 1.1 Architecture — `Repaint` UNet (`repaint_model.py`)

A plain convolutional UNet, no attention:

```
Input (B, 2, 94, 44)  →  pad to (96, 48)
enc0 (c)   96×48
enc1 (2c)  48×24
enc2 (4c)  24×12
enc3 (8c)  12×6
mid  (8c)   6×3   ← bottleneck
dec3 (4c)  12×6   (skip: enc3)
dec2 (2c)  24×12  (skip: enc2)
dec1 (c)   48×24  (skip: enc1)
dec0 (c)   96×48  (skip: enc0)
out_conv    →  unpad to (94, 44)
```
Each level is a `ResBlock` (GroupNorm → SiLU → Conv3×3, twice, with a time-embedding addition and a residual skip). Time is injected via a sinusoidal embedding → 2-layer MLP, added inside every ResBlock. Default `base_ch=64`, `time_dim=256` (~sub-10M params). `in_ch`/`out_ch` are configurable — the Palette-conditional variant uses `in_ch=5` (xt + 2ch observation + 1ch path mask), everything else uses the unconditional `in_ch=out_ch=2`.

### 1.2 Diffusion process — `DDPM` class (`diffusion.py`)

- **Schedules**: linear, cosine, geometric, quadratic, sigmoid beta schedules (`VALID_SCHEDULES`). The baseline checkpoint uses **linear**.
- **`q_sample(x0, t)`** — forward noising: `x_t = √ᾱ_t·x0 + √(1-ᾱ_t)·noise`, `noise ~ N(0, noise_std²)`.
- **`p_sample_step(model, xt, t, t_prev)`** — one reverse step: predicts `x0_hat` via Tweedie's formula, then samples the DDPM posterior `q(x_{t-1}|x_t,x0_hat)` (mean + variance formulas account for strided jumps, so `stride>1` "skips" timesteps correctly).
- **`q_sample_from_prev`** — re-noises a clean/partial estimate back up one strided jump; this is what RePaint's resampling loop and every "hard merge known cells" step use.
- **Training loss** = `eps_MSE` (ocean cells only) `+ curl_div_weight * curl_div_loss(x0_hat, x0)` — a structural regularizer discouraging spurious curl/divergence in the reconstructed field. Baseline weight is `0.002`.

### 1.3 Observation setup — the shared convention every method uses

- **`biased_walk_path(land_mask, n_steps=150, seed, straight_bias=0.75)`** (`repaint_infer.py`) — simulates a slow robot doing a directionally-persistent random walk (75% chance to continue straight, ~12.5% each side-step) that never crosses land. Returns a `(H, W)` bool `path_mask` — `True` = visited/observed cell. A plain `random_walk_path` (no directional bias) also exists.
- **`x0_known`**: the true `(2, H, W)` field with all cells *outside* `path_mask` zeroed out — the "observation."
- **Every inference method** in this folder takes `(x0_known, path_mask, land_mask)` and reconstructs the full field, merging the known region back in via `q_sample`-based re-noising at (nearly) every reverse step — this RePaint-style hard/soft merge is the one thing all ~10 methods share.
- **Seeds**: almost every script uses `SEEDS = list(range(0, 700, 7))` (0, 7, 14, ..., 693) — a fixed, non-consecutive spread across the ~1965-sample test split, sliced to whatever `n_seeds` is requested — so results across different scripts/methods are directly comparable sample-for-sample.
- **Caveat**: none of the diffusion sampling (initial noise, per-step ancestral noise, per-step re-noising of the known region) is seeded via `torch.manual_seed`. "Same seed" only fixes *which test sample and path mask* are used, not the actual sampling trajectory — rerunning identical configs gives different RMSE each time. Methods with no gradient guidance and no resampling (plain RePaint r=1) are the most exposed to this variance; a few scripts (`run_z_sweep.py`) explicitly reset `torch.manual_seed(seed)` per method call to control for it.

### 1.4 Checkpoint

| Field | Value |
|---|---|
| File | `best-model-linear-curldiv-gaussian/checkpoints_linear/best_model_linear.pt` |
| Epoch / val_loss | 147 / 0.00019 |
| Schedule | linear, `noise_std = 0.11619` |
| Data | `OceanCurrentDataset` (94×44 grid, St. John USVI ROMS current field), test split = 2 |

### 1.5 Model variants compared across this folder's scripts

The baseline above is one of **ten** model variants exercised by scripts in this folder (most live in sibling project folders — this folder's scripts pull in their checkpoints for head-to-head comparisons):

| Variant | What's different | Lives in |
|---|---|---|
| **Linear-CurlDiv** (baseline) | Unconditional eps-predictor, linear schedule, + curl/div structural loss | `best-model-linear-curldiv-gaussian/` (this folder) |
| **Physics-Informed** | Same architecture/objective, + 3 extra PDE losses: divergence-free/continuity residual, Helmholtz stream-function reconstruction (FFT Poisson solve), Okubo-Weiss eddy-structure loss. (Shu, Li, Farimani 2023, arXiv:2211.14680) | `Physics Informed/` |
| **Linear-Perceptual** | Same architecture, + perceptual loss from a fine-tuned autoencoder's encoder features | `Perceptual Loss/` |
| **FNO2dDDPM** | Spectral Fourier Neural Operator instead of a conv UNet, same DDPM training objective | `Neural Operator/model_fno_ddpm.py` |
| **Palette-conditional** | `in_ch=5` — observation + path mask concatenated onto `x_t`; trained end-to-end on `p(x0\|y,mask)` instead of guided at inference time (Saharia et al. 2022) | `train_palette.py` (this folder) |
| **Flow-Matching** | Predicts a constant velocity field `v = x1-x0` along a straight interpolation path instead of DDPM noise; Euler-ODE sampling (Lipman 2023 / Liu 2022) | `flow_matching.py` / `train_flow_matching.py` (this folder) |
| **Consistency-distilled** | Distilled from the baseline DDPM teacher (Song et al. 2023) to map any ODE-trajectory point directly to `x0` in ~18 anchor steps; self-distilled, EMA target | `train_consistency.py` (this folder) |
| **StreamDDPM** | *Conditional* — stream-function-parameterized direction model (incompressible by construction) + a separate heteroscedastic-magnitude UNet, Helmholtz-fused; conditioned on temporal lags. Trained on a chronological split (`data_chrono_raw.pickle`). | External (`ddpm_library_min`/`stride_cond`, remote-only) |
| **UnconstrainedStream** | A stream-function model variant without StreamDDPM's fusion constraint | External (`unconstrained_dir`, remote-only) |
| **DistAttn** | Cross-attention conditioned UNet with a learned **distance-based attention penalty**: `attn = (q·kᵀ)/√d − α·distance(query_xy, obs_xy)`, α zero-initialized so training starts identical to a plain cross-attention baseline | `Conditioning/3_DistanceAwareAttention/` (only referenced as an external RMSE baseline here, not run from this folder) |

---

## 2. Inference methods

All methods below operate at **T=1000, stride=10 (100 reverse steps)** unless noted, on the baseline checkpoint, against the same `biased_walk_path` observation convention.

### 2.1 No-guidance baselines

| Method | Idea | Script |
|---|---|---|
| **RePaint r=10** | Standard RePaint: 10 resampling passes per step (reverse step → hard-merge known cells → re-noise → repeat) | `run_repaint_compare.py`, `run_all_methods.py`, `run_12methods.py` |
| **RePaint r=1** | Same, but 1 pass per step (no resampling loop) — cheapest method tested | same scripts |
| **DDIM inpainting (η=0 / η=1)** | Swaps the DDPM posterior step for a DDIM step (Song et al. 2021); η=0 deterministic, η=1 ≈ DDPM-equivalent stochasticity. Known cells still hard-merged every step. | `run_ddim_inpaint.py`, `run_12methods.py` |

### 2.2 Gradient-guided (DPS family)

All apply a Diffusion Posterior Sampling gradient correction: `x_{t-1} ← x̂_{t-1} − (ζ/‖r‖)∇_{xt}‖r‖², r = mask·(x̂_{0|t} − y)` (Chung et al. 2022).

| Method | Backbone | Known-region handling | Notes |
|---|---|---|---|
| **DPS** | Ancestral `p_sample_step` | Soft only (gradient everywhere, no hard overwrite) | ζ=0.04 is the accuracy sweet spot; ζ=0.5 degrades badly |
| **MCG** (Manifold Constrained Gradient) | Ancestral `p_sample_step` | Gradient **+** hard re-noised merge of known cells every step | Calls the model *twice* per step (once for the gradient, once inside the backbone step) — ~25-30% slower than DDIM+DPS for the same math |
| **RePaint+DPS ("RD") r=1 / r=10** | RePaint resampling loop | Gradient + hard merge | r=10 costs ~10x r=1 for no measurable accuracy benefit |
| **DDIM+DPS (η sweep)** | DDIM step | Gradient + hard merge | At **η=1, mathematically identical** to MCG's backbone (DDIM's η=1 case is proven equivalent to the DDPM posterior — Song et al. 2021); differs only in reusing one model forward pass instead of two, hence faster |

### 2.3 Other posterior-sampling families (`run_new_inverse_methods.py`)

| Method | Idea |
|---|---|
| **DDNM** (Wang, Yu, Zhang, ICLR 2023) | Hard-projects `x0_hat`'s known cells to the observation every step — no gradient, no step-size to tune |
| **PiGDM** (Song, Vahdat, Mardani, Kautz, ICLR 2023) | Soft-blends `x0_hat` toward the observation with a weight that anneals automatically from the noise schedule (`r_t²/(r_t²+σ_y²)`) — replaces DPS's hand-tuned ζ with a principled one |
| **DiffPIR** (Zhu, Zhang, Van Gool, Timofte, CVPR-W 2023) | Same hard projection as DDNM, but blends the deterministic eps-direction with fresh noise via a tunable `zeta` (1→ancestral, 0→DDIM-like) |
| **CoPaint** (Zhang et al., ICML 2023) | DDIM (η=0) backbone; a short inner Adam loop refines `x_t` against the masked reconstruction loss before each DDIM step, replacing RePaint's stochastic resampling — by far the slowest method tested (~8s/sample) |

### 2.4 Fast / few-step samplers

| Method | Idea | Script |
|---|---|---|
| **DPM-Solver++(2M) + MCG** (Lu et al. 2022) | 2nd-order multistep ODE solver as the backbone, replacing ancestral `p_sample_step`; extrapolates using the previous step's raw `x0_hat` (kept guidance-free to avoid destabilizing the multistep memory), with MCG's gradient + hard merge applied only as an additive correction to the output. Needs far fewer steps for the same quality. | `run_dpmpp_mcg.py` |
| **Restart Sampling** (Xu, Liu, Lai, Farimani, Bengio, NeurIPS 2023) | Deterministic DDIM descent for most of the trajectory, but inside a `[t_min, t_max]` window, repeatedly (K times) re-noises back up and re-descends — gets stochastic self-correction without paying the full per-step noise cost everywhere. Not "faster than RePaint r=1"; it's a quality/cost trade that can match ancestral-sampling quality more cheaply than full resampling (r=10) would. | `run_restart_sampling.py` |
| **Consistency model (multistep)** | Samples over ~18 trained anchor timesteps (Song et al. 2023 Algorithm 2) instead of 100 strided steps; uses DDNM-style hard projection (no gradient — too crude a correction with only 18 steps) | `run_new_models_infer.py` |
| **Flow-Matching + MCG** | Euler ODE integration of the learned velocity field + MCG-style gradient/hard-merge each step | `run_new_models_infer.py` |
| **Palette (native conditional)** | Plain conditional ancestral sampling (model already saw the observation during training) + a cheap DDNM-style hard merge for exactness — no gradient guidance needed | `run_new_models_infer.py` |

### 2.5 Diagnostics / sweeps (not full inference comparisons)

| Script | What it measures |
|---|---|
| `run_z_sweep.py` | MCG vs. DPS RMSE across step sizes ζ ∈ {0.01, 0.02, 0.04, 0.06, 0.08} using common random numbers (seeded per method call) to isolate ζ's effect from sampling noise |
| `ensemble_nsample_experiment.py` (+ `n_samples/`) | Does averaging N independent RePaint draws reduce RMSE? Tests N ∈ {1, 5, 10, 15, 20} |
| `schedule_deviation.py` | Tracks how much the per-step `x0_pred` estimate changes between successive reverse steps — a trajectory-smoothness/instability diagnostic, not an accuracy metric |
| `visualize_ddpm_process.py` | Illustrates one reverse step in isolation: noised field `x_t`, predicted noise `eps_hat`, and the Tweedie `x0` estimate, as three quiver-plot images |

---

## 3. Benchmark results (T=1000, stride=10, baseline checkpoint)

**Original 8-method comparison, 20 seeds:**

| Method | Mean RMSE | Mean Time (s) |
|---|---|---|
| DPS ζ=0.04 | **0.0499** | 3.3 |
| RePaint+DPS r=1 ζ=0.04 | 0.0508 | 3.3 |
| RePaint+DPS r=10 ζ=0.04 | 0.0618 | 33.6 |
| RePaint+DPS r=10 ζ=0.5 | 0.0619 | 37.5 |
| RePaint r=10 | 0.0752 | 8.7 |
| RePaint r=1 | 0.0772 | 1.2 |
| DPS ζ=0.5 | 0.1033 | 3.7 |
| RePaint+DPS r=1 ζ=0.5 | 0.1139 | 3.4 |

**5 posterior-sampling methods, 20 seeds** (`Results/18_new_methods_T1000_s10_20seeds`):

| Method | Mean RMSE | Std | Mean Time (s) |
|---|---|---|---|
| MCG | **0.0478** | 0.0201 | 2.66 |
| DiffPIR | 0.0705 | 0.0276 | 0.71 |
| PiGDM | 0.1125 | 0.0645 | 0.71 |
| DDNM | 0.1220 | 0.0341 | 0.74 |
| CoPaint | 0.1704 | 0.0428 | 8.27 |

**MCG / DPS / DDIM+DPS, 100 seeds** (`Results/25_mcg_dps_ddimdps_T1000_s10_100seeds`):

| Method | Mean RMSE | Std | Mean Time (s) |
|---|---|---|---|
| MCG z=0.04 | 0.0599 | 0.0298 | 2.45 |
| DPS z=0.04 | 0.0620 | 0.0250 | 2.39 |
| DDIM+DPS z=0.05 | 0.0678 | 0.0288 | 1.92 |

**6-method comparison, 100 seeds** (`Results/7_all6_T1000_s10_100seeds`):

| Method | Mean RMSE | Std | Mean Time (s) |
|---|---|---|---|
| RD r=1 z=0.04 | **0.0585** | 0.0257 | 3.00 |
| DPS z=0.04 | 0.0610 | 0.0226 | 2.98 |
| RePaint r=10 | 0.0905 | 0.0391 | 8.16 |
| RePaint r=1 | 0.1159 | 0.0506 | 0.80 |
| DPS z=0.5 | 0.1303 | 0.0643 | 2.96 |
| RD r=1 z=0.5 | 0.1404 | 0.0661 | 3.02 |

**Fast samplers:**

| Method | Mean RMSE | Std | Mean Time (s) | N |
|---|---|---|---|---|
| DPM-Solver++(2M) + MCG | 0.0666 | 0.0320 | 1.94 | 200 samples |
| DiffPIR ζ=0.04 (standalone) | 0.0754 | 0.0349 | 0.74 | 20 seeds |
| Restart Sampling (K=2, window [100,300]) | 0.0926 | 0.0421 | 0.76 | 20 seeds |

**z-sweep (MCG vs DPS, 10 seeds):**

| ζ | MCG RMSE | DPS RMSE |
|---|---|---|
| 0.01 | 0.0473 | 0.0566 |
| 0.02 | 0.0460 | 0.0553 |
| **0.04** | **0.0437** | **0.0527** |
| 0.06 | 0.0447 | 0.0515 |
| 0.08 | 0.0478 | 0.0533 |

ζ=0.04-0.06 is the empirical sweet spot for both methods — confirms the default used everywhere else in this folder.

**Ensemble averaging (RePaint r=1, 50 seeds):**

| N samples averaged | Mean RMSE | Mean Time (s) |
|---|---|---|
| 1 | 0.1015 | 1.05 |
| 5 | 0.0876 | 5.13 |
| 10 | 0.0893 | 10.32 |
| 15 | **0.0809** | 15.29 |
| 20 | 0.0806 | 20.35 |

Most of the benefit comes from N=5; diminishing returns after that.

**Key findings across all of the above:**
- Gradient guidance (DPS/MCG/DDIM+DPS/RD) beats every non-guided or purely-projection method (RePaint, DDNM, PiGDM, CoPaint) by a wide margin.
- MCG and DDIM+DPS(η=1) are mathematically the same update rule — MCG is just slower due to a redundant model call (see §2.2).
- Resampling (`r=10`, CoPaint's inner-loop refinement) buys little to no accuracy over `r=1` at 5-10x the cost.
- ζ=0.04 (or DiffPIR's/PiGDM's principled equivalents) is consistently near-optimal; ζ=0.5 consistently hurts.
- At n=20 seeds, per-seed variance (unseeded sampling) is large enough that small mean-RMSE gaps between methods are not reliable — prefer the 100-seed runs when comparing close methods, and check per-seed win-counts, not just means.

---

## 4. Cross-model comparisons

| Comparison | Winner | Script / Results |
|---|---|---|
| Linear-Baseline vs Linear-Perceptual, RePaint r=1, 20 seeds | Baseline (0.1254 vs 0.1707) | `Perceptual Loss/infer_compare_perceptual_vs_baseline_repaint_r1.py` |
| Same, 100 seeds | **Essentially tied** (0.1529 vs 0.1541; win-count 56/44) — the 20-seed gap was mostly sampling noise | same script |
| Same, RePaint r=10, 20 seeds | Near-tied, perceptual slightly ahead (0.1187 vs 0.1245) | same script, `--r 10` |
| Physics-Informed vs Linear-CurlDiv, RePaint r=1, 50 seeds | **Physics-Informed** (0.1211 vs 0.1726) | `infer_compare_physics_vs_linear_repaint_r1.py` |
| Physics-Informed vs Linear-CurlDiv, DPS z=0.04, 50 seeds | **Linear-CurlDiv** (0.0694 vs 0.0887) — ranking flips with guidance | `infer_compare_physics_vs_linear.py` |
| UNet vs FNO, RePaint r=10 / r=1 / DPS z=0.04, 50 seeds | Mixed — FNO wins RePaint r=10 (0.1361 vs 0.1489) and r=1 by time; UNet clearly wins under DPS guidance (0.0746 vs 0.1041) | `infer_compare_unet_fno.py` |
| Linear (Model A) vs StreamDDPM (Model B), MCG z=0.04, 100 seeds | **Linear** (0.0593 vs 0.1018) | `run_linear_vs_stream_mcg_100seeds.py` |
| MCG-guided baseline UNet vs DistAttn (external, same seeds) | Baseline MCG: 0.0772 mean RMSE (DistAttn's own number tracked externally) | `run_mcg_vs_distattn_100seeds.py` |

Takeaway: architectural improvements (physics-informed losses, FNO, perceptual loss) mostly help the *unguided* RePaint pathway, but a well-tuned DPS/MCG gradient correction tends to close or reverse that gap — test-time guidance quality matters more than architecture once guidance is present.

---

## 5. Uncertainty calibration suite

A separate experimental family answering: **does the model's own sampling-ensemble spread predict where it's actually wrong**, given a fixed sparse observation? Method: draw an ensemble of independent reconstructions (same observation, different noise), compute the per-pixel spread across the ensemble, and correlate it (Pearson `r`) against the spread of an *empirical* posterior (real dataset frames whose known cells best match the observation). Three metrics: `r_dir` (direction), `r_mag` (magnitude), `r_vec` (full vector).

| Script | Comparison |
|---|---|
| `uncertainty_validation_pilot.py` | MCG-linear vs StreamDDPM ensembles, 50 seeds, `path_steps=90` |
| `uncertainty_validation_dps.py` | Same, but MCG → DPS guidance |
| `uncertainty_validation_fixed90px.py` | MCG-linear / DPS-linear / StreamDDPM, fixed-coverage path (exactly 90 unique cells, not just 90 steps) |
| `uncertainty_validation_fixed90px_6methods_newseeds.py` | Extends to 6 methods (+ Linear-Perceptual, + UnconstrainedStream) on a fresh 50-seed block |
| `uncertainty_validation_3methods_savefields.py` | Same 3-method protocol, persists raw fields for later reuse |
| `add_linear_perceptual.py`, `redo_streamddpm_full_pipeline.py`, `redo_unconstrained_100steps.py` | Splice-in scripts adding/recomputing one method's ensemble into an existing run rather than rerunning everything |

**Fixed-90px, 50 seeds result** (`Results/39_uncertainty_validation_fixed90px/summary.txt`):

| Model | r_dir | r_mag | r_vec |
|---|---|---|---|
| MCG-linear | 0.643 | 0.717 | **0.812** |
| DPS-linear | 0.632 | 0.719 | 0.795 |
| StreamDDPM | 0.415 | 0.466 | 0.404 |

Both linear-model guidance methods are reasonably well-calibrated (r_vec ≈ 0.8 — the ensemble spread is a decent proxy for actual error); StreamDDPM's ensemble is markedly less informative about its own error.

---

## 6. Real-trajectory and process-visualization additions (this session)

- **`run_3methods_real_trajectory.py`** — Takes a literal lat/lon/u/v robot trajectory (not the synthetic `biased_walk_path`), maps it onto the 94×44 grid via nearest-neighbor lookup against the source `.mat` file's `lat`/`lon` arrays, and runs MCG/DPS/DDIM+DPS against it. Results in `Results/32_real_trajectory/`.
- **`run_3methods_100seeds.py`**, **`gen_extra_comparison_images.py`** — The MCG/DPS/DDIM+DPS 100-seed sweep used throughout this session, plus a lightweight follow-up script for generating extra per-seed comparison images without rerunning the full sweep. Also reports magnitude error (RMSE of speed) and mean angular error (degrees) alongside vector RMSE. Results in `Results/22_3methods_100seeds_T1000_s10/`.
- **`visualize_ddpm_process.py`** — Extended this session to also plot the model's predicted noise `eps_hat` alongside the noised field and the x0 estimate. Results in `Results/23_ddpm_process/`.

---

## 7. The `Results/` folder and its number prefixes

Every run's output (`results.csv`, `summary.txt`, `bar_chart.png`, comparison images) used to be split across two top-level folders (`outputs/` and `results/`) with inconsistent naming. These have been consolidated into a single **`Results/`** folder.

**What the number prefix means**: every subfolder is named `Results/<N>_<descriptive-name>/`, where `N` is that run's position in the chronological order the runs were actually produced in — `1` is the very first run ever produced in this folder (`Results/1_T1000/`), and the numbering increases monotonically up through the most recent run at time of writing (`Results/42_uncertainty_validation_fixed90px_100seeds_combined/`). The prefix is purely a creation-order index — it carries no information about the method, seed count, or quality of that run (that's what the descriptive part of the name and its `summary.txt` are for). Sorting `Results/` alphabetically by filename therefore also sorts it chronologically, which is the point of putting the number first rather than last.

Practically:
- To find the *oldest* comparable run of a given kind, look for the lowest-numbered folder matching that description.
- To find the *latest*/most authoritative run, look for the highest-numbered one — later runs generally supersede earlier ones as methods/hyperparameters get refined (e.g. `7_all6_T1000_s10_100seeds` and `25_mcg_dps_ddimdps_T1000_s10_100seeds` cover overlapping methods; the higher-numbered one reflects the more recent measurement).
- A **new** run should use the next free integer as its prefix, e.g. `--out_dir Results/43_my_new_run`.
- The first 10 prefixes (1-10) were assigned manually during the project's early runs (anchoring the chronology); prefixes 11-42 were assigned afterward by cross-referencing each folder's earliest file timestamp against those 10 known anchor points.

---

## 8. Known caveats

- **Unseeded sampling** (§1.3): rerunning any method/seed combination gives a different result each time. Prefer ≥100-seed comparisons and win-counts over small-n mean comparisons.
- **`biased_walk_path_fixed_coverage`** is duplicated (copy-pasted, not imported) across most of the `uncertainty_validation_*.py` scripts.
- **No shared plotting module** — `plot_quiver`/`plot_path`/`plot_error` are redefined nearly identically in `visualize_comparison.py`, `mcg_visualize.py`, `diffpir_visualize.py`, `mcg_vs_dps_visualize.py`, `run_3methods_100seeds.py`, and `run_3methods_real_trajectory.py`. Changing the visual style project-wide means editing each file.
- **StreamDDPM / UnconstrainedStream / DistAttn** are external to this local checkout — only their *usage* (via `sys.path.insert` onto a remote package) is visible from scripts here; their model definitions live in sibling projects (`Physics Informed/`, `Perceptual Loss/`, `Neural Operator/`, `Conditioning/`) or entirely on the remote training machine.

---

## 9. Quick start

```bash
# Main entry point — all 8 baseline methods
python run_all_methods.py \
    --pickle data.pickle --checkpoint best-model-linear-curldiv-gaussian/checkpoints_linear/best_model_linear.pt \
    --T 1000 --stride 10 --n_seeds 20 --out_dir Results/43_my_run

# 5 posterior-sampling methods (DDNM/PiGDM/DiffPIR/CoPaint/MCG)
python run_new_inverse_methods.py --pickle data.pickle --checkpoint <ckpt> --T 1000 --stride 10 --n_seeds 20

# Fast DPM-Solver++ + MCG
python run_dpmpp_mcg.py --pickle data.pickle --checkpoint <ckpt> --T 1000 --stride 10 --n_seeds 200
```

Every script writes `results.csv` (per-seed), `summary.txt` (aggregate mean/std/min/max), and usually a `bar_chart.png`, into `--out_dir`.
