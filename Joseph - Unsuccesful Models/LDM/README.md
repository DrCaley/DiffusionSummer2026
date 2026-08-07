# LDM — Latent Diffusion Model

Latent-space version of the ocean-current reconstruction pipeline used elsewhere in
this repo (see `Stride/`, `Inference Tests and Results/`). Instead of running the
DDPM directly on `(2, 94, 44)` pixel-space current fields, this folder trains a VAE
to compress each field into a small `(4, 24, 12)` latent, then trains a DDPM to
diffuse in that latent space. The goal is to see whether latent-space DPS guidance
matches pixel-space reconstruction quality while being cheaper/faster.

This folder is not self-contained — it imports shared modules from elsewhere in the
repo: `diffusion.py` (DDPM schedule/sampling), `dataset.py` (`OceanCurrentDataset`),
`repaint_model.py` (pixel-space UNet baseline), `ae_model.py` (plain autoencoder
baseline).

## Pipeline

1. **Train the VAE** (`train_vae.py`) on raw current fields.
2. **Train the latent DDPM** (`train_latent_ddpm.py`) on latents produced by the
   frozen VAE encoder.
3. **Run inference** with Latent DPS (`batch_rmse_ldm.py`, `visualize_ldm.py`,
   `batch_compare_stride10.py`) to reconstruct full fields from sparse
   path observations.

`train_ldm_sequential.sh` runs steps 1 and 2 back-to-back on a remote box.

## Files

### Models

- **`vae_model.py`** — `OceanVAE`. Encoder pads the `(2, 94, 44)` field to
  `(96, 48)` and downsamples 4× (two stride-2 convs) to a `(4, 24, 12)` latent
  (mu/logvar), ~8× spatial compression. Decoder mirrors this with transposed
  convs and crops back to the original size. Residual blocks + GroupNorm/SiLU
  throughout.

- **`latent_unet.py`** — `LatentUNet`. A lightweight 2-level UNet with sinusoidal
  time embeddings that predicts noise on `(C_lat, 24, 12)` latent tensors instead
  of pixels.

### Training

- **`train_vae.py`** — Stage 1. Trains `OceanVAE` with ocean-masked reconstruction
  MSE + small-β KL divergence, early stopping on val loss, checkpointing
  (`best_vae.pt` / `last_vae.pt`).

- **`train_latent_ddpm.py`** — Stage 2. Loads the frozen trained VAE, encodes the
  full dataset to latent codes (deterministic `mu`, no reparameterisation sampling),
  then trains `LatentUNet` as a standard ε-prediction DDPM on those latents.

- **`train_ldm_sequential.sh`** — Runs stage 1 then stage 2 on a remote machine,
  logging each stage to its own file.

### Inference / Evaluation

All three inference scripts implement **Latent DPS**: at each reverse diffusion
step, estimate `z0` via Tweedie's formula, decode it through the VAE to pixel
space, compute the residual against sparse path-cell observations, and
backpropagate that gradient through the decoder into latent space to steer the
reverse step.

- **`batch_rmse_ldm.py`** — Runs Latent DPS over many test samples and reports
  aggregate RMSE (mean/std/min/max) to `ldm_dps_summary.txt` /
  `ldm_dps_per_sample.csv`.

- **`visualize_ldm.py`** — Runs Latent DPS on a handful of chosen sample indices
  and saves qualitative comparison figures (ground truth vs. Latent DPS vs. a
  plain Autoencoder baseline, plus error maps).

- **`batch_compare_stride10.py`** — The main head-to-head benchmark. At a fixed
  stride (reduced step count), compares four methods: RePaint r=1, RePaint r=10
  (resampling), pixel-space DPS, and Latent DPS. Reports RMSE, magnitude RMSE,
  angular error, and wall-clock time per method, plus 6-panel comparison images
  for selected samples.

## Checkpoints

- `checkpoints_vae/best_vae.pt` — trained `OceanVAE` (c_lat=4, base_ch=32,
  latent shape (4,24,12)).
- `checkpoints_ldm/best_latent_ddpm.pt` — trained `LatentUNet` (epoch 109,
  T=1000, linear schedule, latent noise_std=0.6353). Both trained on the same
  `data.pickle` as the pixel-space linear model (same land mask, same test
  split), which is why `uncertainty_validation_ldm.py` below can reuse the
  exact-90px shared path / empirical-neighbour machinery unchanged.

Both checkpoints store their training `args` dict alongside the state dict, so
downstream scripts reconstruct `OceanVAE`/`LatentUNet` with matching
hyperparameters automatically.

## Uncertainty calibration + RMSE (MCG/DPS, z=0.04, 100 seeds)

`uncertainty_validation_ldm.py` runs the same fixed-90px methodology used
throughout this project (100 seeds 0..693, exactly 90 shared pixels/seed,
n=10 ensemble draws, r_dir/r_mag/r_vec calibration vs. empirical spread,
plus RMSE) against this latent model, with both MCG and DPS guidance:

- **DPS** — Latent DPS exactly as in `batch_rmse_ldm.py`: at each reverse
  step, estimate `z0` via Tweedie's formula, decode to pixel space, compute
  the residual against the known path pixels, and backprop that gradient
  through the VAE decoder into latent space to steer the step. No hard
  merge — gradient guidance only, run as a 10-member ensemble.

- **MCG** — Latents have no per-pixel spatial correspondence at (4,24,12)
  resolution, so RePaint's pixel-space hard-merge doesn't translate
  directly. Implemented the standard latent-diffusion-inpainting adaptation
  instead: after computing the same gradient-corrected ancestral step as
  DPS, hard-replace the known pixels with the true observation on the
  decoded clean (Tweedie) estimate in **pixel space**, re-encode that merged
  field to a latent (deterministic `mu`), and forward-diffuse (`q_sample`)
  it back up to the `t_prev` noise level to continue the chain — i.e. the
  manifold-projection step happens in the space where "known/unknown" is
  spatially meaningful, then returns to the correct noise level before the
  next latent step.

Results: `results/uncertainty_validation_ldm_100seeds/` (`results.csv`,
`summary.txt`, `fields.pt` with ground truth + all 10 MCG and 10 DPS
predictions per seed).

| Method  | r_dir | r_mag | r_vec | RMSE (mean±std) | RMSE min–max |
|---|---|---|---|---|---|
| MCG-LDM | +0.369 | +0.492 | +0.550 | 0.0940 ± 0.0430 | 0.0397–0.3243 |
| DPS-LDM | +0.532 | +0.569 | +0.627 | 0.0683 ± 0.0278 | 0.0229–0.1873 |

DPS clearly beats MCG here — the opposite of the pixel-space models, where
MCG's hard merge is a pure win. Plausible reason: the merge/re-encode/
re-noise round trip on every single step is a much rougher intervention in
an 8×-compressed latent space than a direct pixel overwrite is in pixel
space, likely pushing the latent off-manifold and injecting reconstruction
noise at every step. Both are clearly weaker than every pixel-space method
in the project (RMSE ~0.07-0.09 vs. ~0.04-0.05 elsewhere) — full cross-method
table: `Inference Tests and Results/Results/42_uncertainty_validation_fixed90px_100seeds_combined/rmse_combined_table_MASTER.txt`.
