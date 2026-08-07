# Perceptual Loss

Adds a **perceptual loss** to the Stride/Repaint diffusion pipeline: instead of comparing the model's denoised prediction (`x0_hat`) against the true field (`x0`) pixel-by-pixel, both are passed through a frozen autoencoder and compared in its internal *feature space*. The idea is borrowed from image-domain perceptual loss / LPIPS (which uses a frozen VGG) — here the "VGG" is a `RepaintAutoencoder` trained on this same ocean-current data, since an ImageNet-pretrained network has no relevant features for 2-channel velocity fields.

This folder also ended up answering a broader question along the way: **does any of this actually help**, tested against three different attempts to improve the perceptual loss, three different inference methods (RePaint r=1, RePaint r=10, MCG), and a completely different non-diffusion baseline (a plain supervised autoencoder used directly). Short version: **only the simplest original design held up**; see [Key findings](#key-findings) at the bottom.

## How it fits together

```
training (train.py)                          inference (infer_*.py, visualize_*.py)
─────────────────────                         ────────────────────────────────────
x0 (true field)  ─┐                           trained Repaint UNet checkpoint
x0_hat (model's   ├─> PerceptualEncoder        (perceptual loss played NO role here —
 denoised guess)  ┘   (frozen AE, encoder      it only shaped the weights during
                       half only) -> loss       training; inference is a plain
                                                 unconditional UNet steered by
diffusion.py: eps_mse + curl_div_loss           RePaint/MCG algorithms)
             + perceptual_weight * this
```

The perceptual encoder is **never used at inference time** — RePaint and MCG only call the diffusion UNet's own `p_sample_step`/`q_sample` methods (see `infer_compare_perceptual_vs_baseline_repaint_r1.py`'s comment: `perceptual_weight=0.0` when constructing `DDPM` for inference).

## Core library files

| File | What it defines |
|---|---|
| `dataset.py` | `OceanCurrentDataset` — loads `data.pickle`, exposes train/val/test splits and the land mask |
| `repaint_model.py` | `Repaint` — the diffusion UNet (copied from `Stride/`) |
| `diffusion.py` | `DDPM` — noise schedules (linear/cosine/geometric), `q_sample`/`p_sample_step`/`q_sample_from_prev`, and `training_loss` (where the perceptual term gets added: `eps_mse + curl_div_weight*curl_div + perceptual_weight*perceptual`) |
| `loss_functions.py` | Structural losses: `curl_div_loss`, `stream_function_loss`, `okubo_weiss_loss`, `spectral_loss`, `strain_rate_loss`, `DEFAULT_WEIGHTS` |
| `ae_model.py` | `RepaintAutoencoder` (in_ch=3: u, v, observed-mask) — the "masked" AE architecture, with an `encode()` method added for perceptual-feature extraction |
| `ae_model_plain.py` | `RepaintAutoencoderPlain` (in_ch=2: u, v only) — no mask-channel hack, used by the idea #2 experiment |
| `perceptual_loss.py` | `PerceptualEncoder` — wraps either AE architecture frozen, extracts multi-scale features (`enc1/enc2/enc3/mid`), computes masked MSE between prediction and truth in feature space. `plain=True/False` selects which AE architecture to load. |

## Training scripts

| Script | Trains | Notes |
|---|---|---|
| `finetune_autoencoder.py` | The perceptual encoder used by the **original / best-performing** variant | Resumes from `Autoencoder Cascade/best_model_autoencoder.pt` (trained on 1-6% sparse masks), pushes `mask_ratio` to 0.8-1.0 so its features suit the fully-observed regime the perceptual loss actually uses it in |
| `finetune_autoencoder_structural.py` | **Idea #1** — AE variant with added structural losses | Same as above, plus `stream_function_loss`/`okubo_weiss_loss`/`spectral_loss` on top of `curl_div_loss`, using `DEFAULT_WEIGHTS` |
| `train_autoencoder_plain.py` | **Idea #2** — AE variant with no mask-channel input | Trains `RepaintAutoencoderPlain` as a **denoising** autoencoder (small noise added to input, clean field as target — avoids the trivial identity shortcut the skip connections would otherwise allow on a plain reconstruction objective). Partial warm-start from the original AE checkpoint (all layers except `enc0`, which differs in input-channel count). |
| `train.py` | The diffusion model itself | Trains `Repaint` from scratch with `eps_mse + curl_div + perceptual` loss. Flags: `--schedule`, `--perceptual_ckpt`, `--perceptual_plain` (use the plain AE architecture), `--perceptual_weight`, `--curl_div_weight`. |

## Inference / comparison scripts

All follow the same paired-seed protocol: for each seed, the same ground-truth sample and the same simulated robot observation path (`biased_walk_path`) are used across every model being compared, so differences reflect the models, not the test conditions. All produce `results.csv` + `summary.txt` + `bar_chart.png`.

| Script | Inference method | Compares |
|---|---|---|
| `infer_compare_perceptual_vs_baseline_repaint_r1.py` | RePaint, `--r` configurable (1 = fast/single-pass, 10 = higher-fidelity with resampling) | Any two `Repaint` checkpoints |
| `infer_compare_perceptual_vs_baseline_mcg.py` | MCG (Chung et al. 2022 — DPS gradient + hard re-noised merge) | Any two `Repaint` checkpoints |
| `infer_compare_perceptual_vs_baseline_mcg_fixed90px.py` | MCG, but the observation path is walked until **exactly** a fixed pixel count is observed (default 90), rather than a fixed step count (which gives a variable ~121-147px for the default `path_steps=150`) | Any two `Repaint` checkpoints |
| `infer_autoencoder_vs_baseline.py` | RePaint (diffusion) vs. a **single forward pass** through the standalone original AE (`Autoencoder Cascade/best_model_autoencoder.pt` — the untouched one, matched to the sparse-mask regime) | Diffusion pipeline vs. plain supervised reconstruction |
| `visualize_side_by_side.py` | RePaint, `--r` configurable | Produces quiver-plot reconstruction images (ground truth / robot path / two models), a few seeds at a time |
| `visualize_side_by_side_mcg.py` | MCG | Same, for MCG |

**Important caveat baked into all of these**: the `seed` argument only seeds the observation-path generator (`biased_walk_path`'s `np.random.default_rng(seed)`). The diffusion sampling's own randomness — the initial `torch.randn` noise draw, and (for RePaint/MCG) the `q_sample` calls made at every timestep — is **never seeded**. Re-running the identical command twice gives different numeric results each time. This is why several results below needed larger sample sizes to trust (see [Key findings](#key-findings)).

## Checkpoints

| Directory | Contents | Produced by |
|---|---|---|
| `checkpoints_autoencoder_finetuned/` | The perceptual encoder for the **original / best** diffusion variant | `finetune_autoencoder.py` |
| `checkpoints_autoencoder_finetuned_structural/` | Idea #1's AE (structural losses added) | `finetune_autoencoder_structural.py` |
| `checkpoints_autoencoder_plain/` | Idea #2's AE (plain/denoising, no mask channel) | `train_autoencoder_plain.py` |
| `checkpoints_linear/` | **The original uniform-weighted perceptual diffusion model — best performer overall** | `train.py` with `--perceptual_ckpt checkpoints_autoencoder_finetuned/...` |
| `checkpoints_linear_structural/` | Idea #1's diffusion model | `train.py` with the structural-loss AE |
| `checkpoints_linear_plain/` | Idea #2's diffusion model | `train.py --perceptual_plain` with the plain AE |
| `checkpoints_linear_scaleweighted/` | Idea #3's diffusion model (resolution-weighted perceptual scales — code since reverted to uniform weighting; this checkpoint is the artifact of that experiment) | `train.py`, same AE as the original but with scale-weighted `perceptual_loss.py` |

Each `.pt` file is a dict with `model`, `optimizer`, `scheduler` state, plus `epoch`, `val_loss`, `schedule`, `noise_std`, `args` (for AE checkpoints: also fine-tuning hyperparameters). Only the `model` key is needed for inference.

The **non-perceptual baseline** used throughout (`Linear-Baseline` in every comparison) lives outside this folder, at `Inference Tests and Results/best-model-linear-curldiv-gaussian/checkpoints_linear/best_model_linear.pt` (this folder was previously named `Repaint vs DPS` — same file, renamed parent directory) — a `Repaint` UNet trained with `eps_mse + curl_div` only, no perceptual term.

## Outputs

Each subfolder of `outputs/` is one comparison run (`results.csv` per-seed data, `summary.txt` aggregate table, `bar_chart.png`). Naming pattern: `{variant}_vs_{other}_{method}_s{stride}_{N}seeds`.

## Key findings

**Only the original design won.** Three deliberate attempts to improve the perceptual loss were tried; all failed to beat training with a plain `curl_div`-only AE encoder and uniform feature-scale weighting:

| Variant | vs. Linear-Baseline (RePaint r=10, 20 seeds) | Verdict |
|---|---|---|
| **Original (uniform-weighted)** | RMSE 0.1187 vs 0.1245 (−4.7%), better on all 3 metrics | **Win** |
| Idea #3 — resolution-weighted feature scales | RMSE 0.1681 vs 0.1332 (+26%) | Regression |
| Idea #1 — structural losses added to AE fine-tuning | RMSE 0.1854 vs 0.1111 (+67%) | Regression (worst) |
| Idea #2 — plain/denoising AE, no mask channel | RMSE ≈ tied, but angle error consistently +18-31% worse | Inconclusive / not better |

**Sample size matters more than it looks like it should.** The original variant's MCG win (0.0674 vs 0.0785, then 0.0621 vs 0.0744 on a second draw) looked like a confirmed, reproducible effect after two 20-seed runs — until a 100-seed run came back essentially a wash (0.0889 vs 0.0869). A follow-up 100-seed run with the observation path fixed to exactly 90 pixels (`infer_compare_perceptual_vs_baseline_mcg_fixed90px.py`, vs. the default's variable ~121-147px) corroborated the null result again (0.0953 vs 0.0921 — perceptual mildly worse, within noise). At n=20, std RMSE ≈ 0.04-0.05 gives a standard error large enough that a genuine null effect can produce a "clean win" more often than intuition suggests. Treat any n=20 result in this folder as suggestive, not confirmed, unless corroborated at n=100.

**The biggest practical finding has nothing to do with the perceptual loss.** A plain supervised autoencoder (`Autoencoder Cascade/best_model_autoencoder.pt`, trained directly on the sparse-reconstruction task, used via one forward pass — see `infer_autoencoder_vs_baseline.py`) beat every diffusion variant tested, at every inference method, on point-estimate accuracy — RMSE 0.0870 vs. the diffusion pipeline's 0.11-0.19 range under RePaint — while running roughly **500x faster** (13ms vs. 6-7s per sample). If the goal is "best single reconstruction from a sparse path," none of the diffusion machinery in this folder is the right tool. Diffusion's actual value proposition — generating diverse plausible samples / representing uncertainty over the unobserved region — isn't something RMSE measures at all, so this isn't a knock against diffusion in general, just against using it here purely for point-estimate accuracy.
