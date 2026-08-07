# Neural Operator

Fourier Neural Operator (FNO) experiments for reconstructing ocean-current
vector fields (94×44 grid, 2 channels: u, v) from sparse robot-path
observations, benchmarked against the UNet DDPM baseline in `../Repaint vs
DPS/`. This folder's story runs through four generations of models, each one
a direct response to what the previous generation got wrong.

## TL;DR — where things ended up

Best deterministic reconstruction, then best way to add controlled
non-determinism on top of it:

| Model | RMSE | Notes |
|---|---|---|
| UNet + DPS z=0.04 (`../Repaint vs DPS/`) | **0.0746** | Best pixel-space diffusion baseline, for reference |
| Pixel-space FNO-DDPM + DPS | 0.1041 | FNO backbone alone did not beat the UNet |
| FNO latent diffusion + DPS (decode-through) | 0.1491 | Compression + diffusion compounds the gap |
| **FNOHetero, deterministic mean** | **0.0585** | Single-shot regressor, beats every diffusion method above |
| FNOHetero + MCG warm-start (UNet backbone, t0=200) | **0.0532** | Best accuracy found in this folder, ~flat RMSE inflation |
| FNODropout, MC-dropout sampling | 0.0633 (det. 0.0606) | Best *non-deterministic* option: +4.5% RMSE for real diversity |

The throughline: **a model trained end-to-end on the actual sparse-observation
task (FNOHetero) beats every generic diffusion denoiser** tried here, by a
wide margin, in one forward pass. Diffusion only helps once it's warm-started
from that same deterministic prior rather than from pure noise.

## The four generations

### 1. Autoencoder-as-prior hack (`model_fno.py`, `train_fno.py`, `dataset.py`, `repaint_infer_fno.py`)

The original approach: train `FNO2d` as a plain clean-field → clean-field
autoencoder (no masking, no noise, no time conditioning — just
`decoder(encoder(x))` at constant spatial resolution), then bolt it onto a
DDPM sampling loop after the fact via `FNOx0Predictor` in
`repaint_infer_fno.py`, which algebraically converts its output into a noise
prediction. It was never trained on noisy or sparse inputs.

Result: **RMSE ≈ 1.44** (`checkpoints/best_fno.pth`, see the old
`waiter.log` / `repaint.log` in git history) — roughly 20-30x worse than the
UNet baseline. This uses the standalone `dataset.py` (`PickleFieldDataset`, a
flexible loader independent of `../Repaint vs DPS/dataset.py`) and is kept
around for reference only; nothing downstream depends on it.

### 2. Proper noise-conditioned FNO-DDPM (`model_fno_ddpm.py`, `train_fno_ddpm.py`)

Fixed the root problem: `FNO2dDDPM` adds a sinusoidal time embedding
(reusing `sinusoidal_embedding`/`_num_groups` from
`../Repaint vs DPS/repaint_model.py` so the scheme matches the UNet exactly)
and is trained as a real epsilon-predictor — `FNO(x_t, t) → ε` — on the same
DDPM schedule, same curl/div loss, same data as the UNet. Drop-in compatible
with `../Repaint vs DPS/repaint_infer.py`'s `repaint()` and with
`diffusion.py`'s `p_sample_step` — no wrapper needed, unlike generation 1.
No spatial padding needed either (FNO operates natively at 94×44; the UNet
needs to pad to 96×48 for clean 2x downsampling).

Result: RMSE 0.1041 with DPS (`checkpoints_fno_ddpm/best_fno_ddpm_linear.pt`)
— a real, working diffusion model, but still behind the UNet (0.0746).
Spectral convolutions did not outperform learned conv filters for this field.

Also tried: **latent diffusion** — `model_fno_autoencoder.py` /
`train_fno_autoencoder.py` train `FNOAutoencoder` (encoder+decoder with a
real bottleneck this time: two stride-2 convs down to an 8×24×11 latent,
~3.9x compression, reconstruction RMSE ≈0.005 — the bottleneck itself was
never the problem), then `train_latent_fno_ddpm.py` trains a second
`FNO2dDDPM` to denoise in that latent space. `infer_latent_compare.py`
evaluates both a naive latent-space DPS residual and a theoretically correct
"decode-through" DPS (PSLD/ReSample-style — decode `z0_hat` to pixel space
before measuring the residual, so gradient flows through the decoder). The
decode-through fix helped substantially (RMSE 0.168 → 0.149) but latent
diffusion never caught up to pixel-space FNO-DDPM: compressing to latent
space costs more than the compression ratio numbers alone would suggest,
because conditioning on sparse pixel-space observations only maps
approximately into latent coordinates.

### 3. Single-shot masked regression (`model_fno_hetero.py`, `train_fno_hetero.py`, `infer_fno_hetero_compare.py`)

A completely different framing: stop treating this as "denoise from pure
noise, conditioned on sparse observations" and instead train a network
*directly* for the actual task — `FNOHetero(x0_obs, path_mask, ocean_mask) →
(mean, log_var)` in **one forward pass, no diffusion timesteps at all**. The
sparse observation and both masks are concatenated as input channels (4 in
total); output is a per-pixel Gaussian (trained with masked NLL loss).

A fresh `biased_walk_path` mask is needed for every training sample — doing
that with a Python loop per batch was the single biggest performance trap in
this folder (~74s/epoch, dominated by ~9600 CPU-bound calls/epoch). Fixed by
precomputing a pool of 4096 masks once (`--mask_pool_size`) and sampling from
it with a vectorized gather (~20s/epoch after the fix). Training runs with
`ReduceLROnPlateau` + patience-based early stopping (`--patience`, default
20) rather than a fixed epoch count, since the right question is "train until
it plateaus," not "train for N epochs."

Result: **deterministic mean RMSE 0.0585** — better than every diffusion
method tried, including the UNet. Trained end-to-end for exactly this
reconstruction task, it doesn't pay the "generic denoiser" tax.

### 4. Adding controlled non-determinism on top of the generation-3 prior

The generation-3 model is a single point estimate — genuinely useful
non-determinism (an ensemble, a sense of uncertainty) requires deliberately
reintroducing randomness. Three ways were tried, in order of how well they
preserve the 0.0585 floor:

**A — Sample directly from FNOHetero's learned Gaussian**
(`infer_fno_hetero_compare.py`). Draw `x0 ~ N(mean, exp(log_var))`. Well
calibrated (predicted σ≈0.044 vs. empirical σ≈0.042 from repeated draws) but
i.i.d. per-pixel noise inflates RMSE by **+58%** the moment you sample
instead of taking the mean — that's a property of independent per-pixel
noise adding in quadrature, not a calibration bug. Run-to-run std of the
*aggregate* RMSE is tiny (±0.0008) because RMSE averages over ~15,000
pixels and washes out under the CLT — individual pixels do vary meaningfully
between draws, the aggregate metric just doesn't show it.

**B — Warm-started / few-step diffusion, SDEdit-style**
(`infer_fno_warmstart_diffusion.py`, visualized by
`visualize_warmstart_t0.py`). Instead of starting reverse diffusion from
pure noise at t=T, forward-diffuse FNOHetero's mean guess only partway to a
small `t0 ≪ T` using the trained FNO-DDPM's schedule, then reverse for just
those `t0` steps (known path pixels re-merged at every step via
`q_sample` of the true values). `t0` is a direct, tunable fidelity/diversity
dial: `t0=20` is free (RMSE ≈ the deterministic floor), `t0=400` costs +13%
RMSE for a real, spatially-structured diversity — visibly different eddy/flow
detail between samples, not just uniform per-pixel jitter (see
`outputs/warmstart_t0_200_visual/` vs `outputs/warmstart_t0_400_visual/`).

A parallel variant, **`infer_fno_hetero_warmstart_mcg.py`**, warm-starts the
*UNet* DDPM backbone (`../Repaint vs DPS/checkpoints_linear/`) instead of the
FNO one, and replaces the plain RePaint hard-merge with MCG's
(Chung et al. 2022, "Improving Diffusion Models for Inverse Problems Using
Manifold Constraints") DPS-gradient correction at every step — pulling the
trajectory back toward the true observations, not just re-merging them. This
combination is the best accuracy found anywhere in this project:
RMSE ≈0.053 flat through t0=100, only +0.0022 at t0=400 (vs. plain
warm-start's +0.0068) — see `outputs/hetero_warmstart_mcg_T_20seeds/`.

**C — MC-dropout ensembling** (`model_fno_dropout.py`, `train_fno_dropout.py`,
`infer_fno_dropout_compare.py`). A second single-shot regressor, same task
and input format as FNOHetero but a plain point estimate (no variance head)
trained with masked MSE, with dropout (`p=0.1`) inside every spectral block.
At inference, `enable_mc_dropout()` puts the model in eval mode (GroupNorm
has no train/eval distinction here) except `Dropout`/`Dropout2d` layers,
which stay active — each forward pass is then a different random
subnetwork. **This won**: RMSE inflation only **+4.5%** (0.0606 → 0.0633)
while producing *more* run-to-run diversity (std 0.0052) than either
warm-start diffusion setting — and it costs a single forward pass, no
diffusion loop, no schedule to tune beyond the dropout rate.

Ranking on "non-deterministic while staying close to the deterministic
floor": **MC-dropout > warm-start diffusion > direct Gaussian sampling.**

## Files

**Models**
| File | What it is |
|---|---|
| `model_fno.py` | Generation 1: plain `FNO2d` autoencoder, no time conditioning |
| `model_fno_ddpm.py` | Generation 2: `FNO2dDDPM`, noise-conditioned epsilon-predictor |
| `model_fno_autoencoder.py` | Generation 2: `FNOAutoencoder`, encoder/decoder with a real latent bottleneck |
| `model_fno_hetero.py` | Generation 3: `FNOHetero`, single-shot masked regressor with learned per-pixel variance |
| `model_fno_dropout.py` | Generation 4C: `FNODropout`, single-shot masked regressor with MC-dropout |

**Training**
| File | Trains | Notes |
|---|---|---|
| `train_fno.py` | `model_fno.FNO2d` | Generation 1, autoencoding task, uses `dataset.PickleFieldDataset` |
| `train_fno_ddpm.py` | `model_fno_ddpm.FNO2dDDPM` | Pixel-space DDPM, epochs fixed (default 300) |
| `train_fno_autoencoder.py` | `model_fno_autoencoder.FNOAutoencoder` | Reconstruction-only pretraining stage |
| `train_latent_fno_ddpm.py` | `FNO2dDDPM` sized for the latent tensor | Freezes the autoencoder's encoder; `curl_div_weight=0` (not meaningful on a non-uv latent) |
| `train_fno_hetero.py` | `model_fno_hetero.FNOHetero` | Masked-NLL, mask pool + `ReduceLROnPlateau` + patience early stopping |
| `train_fno_dropout.py` | `model_fno_dropout.FNODropout` | Masked-MSE, same mask-pool/early-stopping pattern as hetero |

**Inference / evaluation**
| File | Evaluates | Metrics |
|---|---|---|
| `repaint_infer_fno.py` | Generation-1 autoencoder wrapped as a DDPM prior | RMSE only (the RMSE≈1.44 result) |
| `infer_autoencoder_visualize.py` | `FNOAutoencoder`, plain encode/decode (no masking — full clean field in, full field out) | RMSE/mag/angle + quiver+error plots |
| `infer_latent_compare.py` | Latent FNO-DDPM, RePaint r=10/r=1 + both DPS variants | RMSE/mag/angle, 50-seed |
| `infer_fno_hetero_compare.py` | FNOHetero, deterministic vs. N stochastic Gaussian draws | RMSE/mag/angle + run-to-run std + σ calibration |
| `infer_fno_warmstart_diffusion.py` | FNOHetero guess warm-starting FNO-DDPM, RePaint-style merge | Same, swept across `--t0_values` |
| `infer_fno_hetero_warmstart_mcg.py` | FNOHetero guess warm-starting the **UNet** DDPM with **MCG** gradient guidance | Same, swept across `--t0_values` |
| `visualize_warmstart_t0.py` | Warm-start diffusion at one fixed t0 | Ground-truth/guess/N-samples quiver+error grid, per seed |
| `infer_fno_dropout_compare.py` | FNODropout, deterministic vs. N MC-dropout draws | RMSE/mag/angle + run-to-run std |

All inference/training scripts auto-locate `diffusion.py`/`dataset.py`
(`../Repaint vs DPS/`, falling back to `/root/Repaint_vs_DPS` on the remote)
and, where needed, `repaint_model.py` for `sinusoidal_embedding`/
`_num_groups` — no manual `PYTHONPATH` setup required, on the local machine
or the vast.ai box.

## Checkpoints

| Directory | Contains | Trained via |
|---|---|---|
| `checkpoints_fno_autoencoder/` | `best_fno_autoencoder.pt` | `train_fno_autoencoder.py`, 100 epochs |
| `checkpoints_fno_ddpm/` | `best_fno_ddpm_linear.pt` | `train_fno_ddpm.py`, 300 epochs |
| `checkpoints_latent_fno_ddpm/` | `best_latent_fno_ddpm_linear.pt` | `train_latent_fno_ddpm.py`, 300 epochs |
| `checkpoints_fno_hetero/` | `best_fno_hetero.pt` | `train_fno_hetero.py`, early-stopped ~epoch 179-199 |
| `checkpoints_fno_dropout/` | `best_fno_dropout.pt` | `train_fno_dropout.py`, early-stopped ~epoch 125 |

Checkpoints store `epoch`, `model` (state dict), `val_loss`/`val_rmse`, and
`args` (the training hyperparameters, so eval scripts can reconstruct the
exact architecture without guessing widths/modes). The DDPM ones also store
`schedule` and `noise_std`; the hetero/dropout ones don't need to, since
there's no diffusion schedule involved.

## Outputs

Each `outputs/<run_name>/` folder is a self-contained result: `results.csv`
(per-seed), `summary.txt` (aggregated), and a `.png` chart or per-seed
comparison images. Naming follows `<method>_<config>_<N>seeds[_<M>runs]`:

- `autoencoder_visualize/` — generation-2 plain encode/decode, 5 test samples
- `latent_compare_T1000_s10_50seeds/`, `latent_compare_decode_T1000_s10_50seeds/` — latent diffusion, naive vs. decode-through DPS
- `hetero_T_50seeds_20runs/` — FNOHetero deterministic vs. Gaussian-sampled
- `warmstart_T_20seeds/`, `warmstart_t0_200_visual/`, `warmstart_t0_400_visual/` — warm-start diffusion sweep + visual examples
- `hetero_warmstart_mcg_T_20seeds/` — warm-start + MCG on the UNet backbone (best accuracy)
- `dropout_T_50seeds_20runs/` — FNODropout deterministic vs. MC-dropout (best non-determinism/fidelity tradeoff)

## Data & conventions

- Field: `(2, 94, 44)` — channels are (u, v), land cells are 0 (originally
  NaN). Loaded via `OceanCurrentDataset` (`../Repaint vs DPS/dataset.py`),
  splits 0/1/2 = train/val/test.
- Path masks: `biased_walk_path(land_mask, n_steps=150, seed=seed)` from
  `../Repaint vs DPS/repaint_infer.py` — a directionally-persistent random
  walk simulating a slow robot's sparse track (~120-150 of ~7,545 ocean
  pixels, under 2% coverage).
- Seeds for evaluation: `SEEDS = list(range(0, 700, 7))[:n_seeds]`, matching
  the convention used throughout `../Repaint vs DPS/` so results are
  directly comparable across every folder in this project.
- On the remote (vast.ai), the dataset pickle lives at
  `/root/ocean_ddpm/data_local.pickle` and this folder at
  `/root/NeuralOperator/` — paths baked into every script's `--pickle`
  default.
