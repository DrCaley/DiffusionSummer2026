# Linear Best Model — Time Conditioned

Everything needed to train, run, and evaluate the time-conditioned model —
the linear Repaint architecture additionally shown the REAL ocean state 13
hours and 25 hours before the target frame (a genuine per-pixel history
signal, not a global hour-of-day embedding), read from a chronologically
ordered dataset so those priors are never fabricated.

For the plain (non-conditioned) sibling model, see
`../Linear Best Model - Not Time Conditioned/`.

## Status: trained and evaluated

- **Training**: complete. 150 epochs run; best validation loss (0.00021)
  reached at **epoch 120** — epochs 121-150 just oscillated (0.00022-0.00026)
  with no further improvement, so training was not extended further.
- **Evaluation**: complete. MCG/DPS (z=0.04) uncertainty-calibration + RMSE run
  over 100 seeds, exactly 90 shared pixels/seed, n=10 ensemble each — same
  process used throughout this project. Results below.

## Files

| File | Role |
|---|---|
| `chrono_dataset.py` | `ChronoOceanDataset` — loads the chrono_v1 pickle; each item is `{"target": (2,H,W), "cond": (4,H,W)}` where `cond` = `[prev_13h(u,v), prev_25h(u,v)]`, looked up from one continuous hourly `fields` array so priors are always real history |
| `repaint_model.py` | `Repaint` UNet, extended with an optional `cond_ch` param (channel-concat before the first conv) |
| `diffusion.py` | `DDPM` class, extended with an optional `cond` passthrough in `training_loss`/`p_sample_step` |
| `loss_functions.py` | `curl_div_loss` — the structural regularizer added to eps-MSE |
| `repaint_infer.py` | `biased_walk_path` / `random_walk_path` path generators |
| `train_TimeConditioned.py` | Training entry point (the script that produced the checkpoint below) |
| `run_mcg_dps_z004_TimeConditioned.py` | MCG/DPS (z=0.04) inference, single-shot RMSE, 100-seed sweep (variable path coverage) |
| `uncertainty_validation_time_conditioned.py` | The actual script used for the 100-seed evaluation below — exact-90-pixel shared path, n=10 ensemble, r_dir/r_mag/r_vec calibration + RMSE, saves every per-seed prediction |
| `checkpoints_TimeConditioned_linear/best_model_TimeConditioned_linear.pt` | **Trained checkpoint** (epoch 120, val_loss=0.00021) |
| `results/uncertainty_validation_time_conditioned_100seeds/` | `results.csv` (per-seed metrics), `summary.txt` (aggregates), `fields.pt` (ground truth + all 10 MCG and 10 DPS predictions, every seed) |

## External data dependency (not copied here)

Both training and evaluation need `Stride Conditional/data_chrono_raw.pickle`
(564MB) — referenced by path, not duplicated into this folder. If that file
ever moves, update `--pickle` in `train_TimeConditioned.py` /
`uncertainty_validation_time_conditioned.py` accordingly.

`repaint_model.py`/`diffusion.py`'s `cond_ch=0`/`cond=None` path still
reproduces a plain unconditional model exactly, but the unconditional
training/inference SCRIPTS themselves (`train.py`, `run_mcg_dps_z004.py`)
live in the sibling `Not Time Conditioned` folder, not here.

## Results (100 seeds, 0..693, exactly 90 shared pixels, n=10 ensemble, z=0.04)

| Method | r_dir | r_mag | r_vec | RMSE (mean±std) | RMSE min–max |
|---|---|---|---|---|---|
| MCG-TimeConditioned | +0.569 | +0.673 | +0.747 | 0.0414 ± 0.0155 | 0.0189–0.1019 |
| DPS-TimeConditioned | +0.579 | +0.682 | +0.755 | 0.0410 ± 0.0144 | 0.0173–0.0888 |

For context, the plain (unconditional) linear model on the same 100 seeds:
MCG/DPS-linear RMSE ≈ 0.052–0.053, r_vec ≈ 0.82. **Time conditioning cut RMSE
by roughly 20%** — the best point-accuracy of every method tested in this
project — at the cost of slightly weaker uncertainty calibration (r_vec 0.75
vs 0.82), plausibly because the temporal priors make the model genuinely more
confident, narrowing ensemble spread below what's needed to match the
empirical uncertainty pattern. Full cross-method table:
`Inference Tests and Results/results/uncertainty_validation_fixed90px_100seeds_combined/rmse_combined_table_MASTER.txt`.
