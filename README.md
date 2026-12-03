# Diffusion reconstruction of ocean currents from AUV observations

Research code for reconstructing full 2D current fields (u, v) from the sparse observations an
AUV collects along its path, with physics-informed diffusion models. Paper 1 (submitted
September 2026, under review) covers the Ram Head crop of St. John, U.S. Virgin Islands; the
current work extends it to the full island and new locations.

**Project history, results, open issues: [NOTES.md](NOTES.md).**

## Layout

| folder | contents |
|---|---|
| `common/` | shared code: datasets (`dataset.py`, `cond_dataset.py`, `window_dataset.py` for full-island windows), robot paths (`paths.py`), diffusion core (`diffusion.py`, `div_free_noise.py`, `loss_functions.py`), UNets (`model.py`), divergence-free projection (`divfree_projection.py`) |
| `data/` | dataset builders: Ram Head chronological pickles, full-island windows (`build_full_island_dataset.py`), bathymetry, lag analysis, `.mat` preview |
| `corrdiff/` | CorrDiff: V-CNN mean + residual diffusion. `train_corrdiff.py` (base), `train_corrdiff_v2.py` (paper configuration), `train_vcnn_residual.py` + `eval_windows.py` (full-island windows) |
| `stream/` | Stream: direction network (`train_direction.py`, stream function, divergence-free) and the speed network chain (`train_magnitude.py` -> `train_cond_mag.py` -> `train_cond_mag_hetero.py`) |
| `distattn/` | DistAttn: README only, the trainer is not in any repo |
| `baselines/` | `vcnn.py` (V-CNN model), `train_vcnn.py` (V-CNN trainer, full-island windows), `baseline_adapters.py` (V-CNN / GP / SOM wrappers), `som_baseline.py` (SOM codebook) |
| `experiments/` | one folder per experiment: frozen spec (`README.md`), `run.sh`, results summary |
| `tests/` | `test_divfree_projection.py`, `test_window_dataset.py` |

Not in git: `Datasets/` (raw `.mat` exports and pickles) and `Models/` (checkpoints).
Inference wrappers, shipped weights and the audited metric suite live in
[DDPMLibrary](https://github.com/DrCaley/DDPMLibrary); evaluate new models with
`ddpm_library.metrics` so numbers stay comparable to the paper.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Expected local files:

```
Datasets/full_datasets/ramhead_dataset.mat   Ram Head, 94 x 44, 17,040 hourly frames, 5 m depth
Datasets/full_datasets/full_dataset.mat      full island, 242 x 329, 18,192 hourly frames
Datasets/pickles/data_raw_chrono.pickle      raw fields, chronological splits (CorrDiff)
Datasets/pickles/data_divfree_chrono.pickle  Helmholtz-projected fields (Stream)
Models/vcnn_weights.pt                       V-CNN checkpoint used as the CorrDiff mean
```

## Run

All scripts run from the repo root. Each one takes `--help`.

```bash
# data (Ram Head): Helmholtz-projected pickle, then the raw one (no projection)
python data/build_chrono_dataset.py --verify
python data/build_chrono_dataset.py --n_iter 0 --out Datasets/pickles/data_raw_chrono.pickle
python data/bake_bathy_into_pickle.py --verify

# CorrDiff, sensor-noise configuration
python corrdiff/train_corrdiff_v2.py --mean_type vcnn --noise_max 0.10 --noise_cond 1 \
    --epochs 200 --save_dir Models/corrdiff_sigma

# Stream: direction network, then the speed network chain
python stream/train_direction.py --std_only --parameterization x0 --save_dir Models/stream/direction
python stream/train_magnitude.py
python stream/train_cond_mag.py
python stream/train_cond_mag_hetero.py --init_checkpoint Models/Cond_Magnitude_UNet.pt

# SOM baseline codebook
python baselines/som_baseline.py train

# tests
python tests/test_divfree_projection.py
```

The exact settings behind each paper checkpoint are in NOTES.md; script defaults are not always
the paper settings.

## Conventions

- Model tensors are `(N, 2, H, W)` with **H = east-west (x)** and **W = north-south (y)**;
  channel 0 = u, 1 = v. DDPMLibrary returns `(lat, lon, 2)`; transpose with care.
- Fields are normalised by std only (mean 0, so directions are preserved); report errors in m/s.
- Checkpoints go in `Models/`, data in `Datasets/`.
