# Time Based Conditioning — St. John Diffusion Models

All models here are Repaint-UNet DDPMs trained on the same source dataset —
`stjohn_hourly_5m_velocity_ramhead_v2.mat`: 17,040 hourly current-velocity
frames on a 94×44 grid (3,787 ocean cells / 349 land cells). They share the
same backbone architecture (`repaint_model.py`: ResBlock UNet, additive
diffusion-timestep embedding, linear noise schedule, `T=1000`) and differ
only in **what extra information they condition on** and, in one branch,
**how the train/val/test split is built**.

Evaluation throughout is RePaint r=1 inference (a robot walks a biased
random path, 150 steps; the model reconstructs the full field from that
sparse observation) — RMSE / magnitude error / angle error over ocean
cells, averaged across 50 test samples unless noted.

## Summary

| Model | Folder | Conditioning | RMSE | vs. Base |
|---|---|---|---|---|
| **Base** (unconditioned) | `stjohn_best_model_20260703/` | none | ~0.134–0.143 | — |
| Tidal, original init | `stjohn_tidal_model_20260708/` | M2+S2 phase (4-dim) | 0.149 | 8–11% **worse** |
| **Tidal, zero-init** ⭐ | `stjohn_tidal_zeroinit_20260713/` | M2+S2 phase (4-dim) | **0.124** | **13% better** |
| Calendar, original init | `stjohn_original_calendar_models/timecond_model.pt` (= `stjohn_timecond_model_20260706/`, identical checkpoint) | hr+doy+trend (5-dim) | 0.116–0.148 | 6–9% worse |
| Calendar, zero-init (chronological split) | *not preserved* | hr+doy+trend (5-dim) | 0.161 | 13% worse |
| Calendar, zero-init (stratified split) | *not preserved* | hr+doy+trend (5-dim) | 0.186 | 49% worse |
| Hour-of-day only, zero-init | `stjohn_hourofday_model/` | hour-of-day only (2-dim) | **0.291** | **~2× worse** |

The one unambiguous win is **tidal zero-init**. Everything calendar/time-of-day-flavored
underperformed the unconditioned baseline, including after the same zero-init fix that
made tidal conditioning work. See [Key findings](#key-findings) for why.

---

## Models, in the order they were built

### 1. Base — unconditioned
**`stjohn_best_model_20260703/best_model_linear.pt`**

Plain Repaint UNet, no conditioning input at all. The reference point every
other model here is measured against.

- DPS (zeta=0.04) inference: RMSE **0.1069** (`infer_compare_results/dps_base_vs_timecond_s10_50seeds/`)
- RePaint r=1 inference: RMSE **0.134–0.143** across different comparison runs (`infer_compare_results/rmse_results.csv`, `zeroinit_4way/`, `stratified/`) — the spread is normal run-to-run seed/path variance, not a methodology change.

### 2. Calendar-conditioned ("TimeCond"), original (non-zero) init
**`stjohn_timecond_model_20260706/best_model_linear.pt`** and
**`stjohn_original_calendar_models/{base_model.pt, timecond_model.pt}`**
(duplicate copy of the same base/timecond pair, saved before their remote
checkpoints were deleted)

Conditioned on 5 calendar features — `[sin_hr, cos_hr, sin_doy, cos_doy, norm_days]`
— injected additively into the diffusion timestep embedding (`cond_mlp`
projects the feature vector, adds it to `t_emb`, which every ResBlock reads).
The `cond_mlp` was **randomly initialized**, not zero-initialized.

- DPS: RMSE **0.1156** (8% worse than Base's 0.1069)
- RePaint r=1: RMSE **0.146–0.148** depending on comparison run — consistently worse than Base.

This was the original motivating problem: *why does adding time
information make the model worse?*

### 3. Tidal-conditioned (M2+S2), original (non-zero) init
**`stjohn_tidal_model_20260708/best_model_linear.pt`**

Same additive-injection mechanism, but conditioned on physically-derived
M2+S2 tidal phase — `[sin_M2, cos_M2, sin_S2, cos_S2]` — computed directly
from `ocean_time` via `build_tidal_pickle.py`. Also **not** zero-initialized.

- RePaint r=1 (3-way comparison with Base and Calendar): RMSE **0.14894** — the *worst* of the three, despite tidal phase being the physically correct signal (`infer_compare_results/rmse_results.csv`, `infer_3models.log` on remote).

That result — the physically-correct signal doing *worse* than an
unconditioned model — was the clue that the problem was architectural,
not about which feature was chosen.

### 4. Tidal-conditioned, zero-init ⭐ (the fix)
**`stjohn_tidal_zeroinit_20260713/best_model_linear.pt`**

Identical to #3, except `cond_mlp`'s `Linear` layer is initialized to
`weight=0, bias=0`. At the start of training, `cond_proj = SiLU(0) = 0`
exactly — the conditioning branch is a true no-op, so training starts
identical to the unconditioned model and only learns to use the tidal
signal if it genuinely helps, instead of immediately corrupting the (far
more important) noise-level signal in `t_emb` with a randomly-initialized
projection.

- RePaint r=1 (4-way: Base / TimeCond / Tidal-old / **TidalZeroInit**): **RMSE 0.12385** — best of all four, 13% better than Base and 17% better than the non-zero-init tidal model (`infer_compare_results/zeroinit_4way/`).
- Training converged faster too: early-stopped at epoch 172 (best val `0.00020295`) vs. the original's epoch 202 (val `0.00020566`).

**This confirmed the root cause**: the additive conditioning branch,
randomly initialized, was corrupting the timestep-embedding signal from
step one of training — not a flaw in tidal phase as a feature.

### 5. Calendar-conditioned, zero-init, chronological split
*(checkpoint not preserved — concluded negative result)*

Same zero-init fix applied to the 5-dim calendar model, same chronological
70/15/15 split as everything above.

- RePaint r=1: Base 0.13935 vs. TimeCond(old) 0.14791 vs. **TimeCondZeroInit 0.16062** — zero-init made it *worse*, the opposite of the tidal result (`infer_compare_results/timecond_zeroinit_chronological/`).

### 6. Calendar-conditioned, zero-init, blocked-stratified split
*(checkpoint not preserved — concluded negative result)*

Hypothesis: the chronological split gives train/val/test disjoint ranges of
the monotonic `norm_days` feature (train only ever sees `[0, 0.70]`, test
sees `[0.85, 1.0]`) — forcing the model to extrapolate at test time. Fix
tested: chop the timeline into ~week-long blocks, shuffle with a fixed seed,
and assign blocks to train/val/test so every split spans the full calendar
range (`build_stratified_calendar_pickle.py`).

- Confirmed the OOD problem was fixed (`norm_days` now overlaps across all three splits).
- RePaint r=1: StratifiedBase 0.12490 vs. **StratifiedTimeCondZeroInit 0.18559** — **49% worse**, even more dramatic than the chronological case (`infer_compare_results/stratified/`).

Fixing the OOD issue made things *worse*, not better — ruling out
`norm_days` extrapolation as the (sole) explanation. Best remaining
read: calendar time is just a structurally weaker signal for this task
than tidal phase (see [Key findings](#key-findings)).

### 7. Hour-of-day only, zero-init
**`stjohn_hourofday_model/best_model_linear.pt`**

Isolates one piece of the calendar feature set: `[sin_hr, cos_hr]` only, no
day-of-year or trend term. Same zero-init mechanism, chronological split
(reuses `data_tidal.pickle`'s u/v splits — see `build_hourofday_pickle.py`).

- RePaint r=1: **RMSE 0.29095, MagErr 0.13337, AngErr 85.66°** — by far the worst model built this session, roughly 2× Base's RMSE and an angle error close to random (90° = no directional correlation at all). Full per-sample breakdown in `stjohn_hourofday_model/infer_results/`.
- Not a uniform mild degradation: per-sample results range from good (idx 417: RMSE 0.148, angle 36°) to catastrophic (idx 2033: RMSE 0.453, angle 144° — predicting close to the *opposite* direction).

---

## Key findings

1. **Zero-init the conditioning branch, always, when it's additively injected into the timestep embedding.** A randomly-initialized `cond_mlp` corrupts the noise-level signal from the first training step, regardless of whether the feature being conditioned on is any good. This was unambiguously the fix for tidal phase (worst → best) — but it's not a universal cure: it doesn't help a feature that's fundamentally uninformative (calendar, hour-of-day), and can't be credited/blamed independent of feature quality.

2. **Feature *periodicity relative to the target dynamics* matters more than "it's cyclic."** Tidal phase (M2 ≈ 12.42h) is incommensurate with the 24h solar day, so it drifts continuously against calendar/hour-of-day features. Over the ~497-day training window this means: every tidal-phase value is seen many times in-distribution (good), while hour-of-day is a **low-cardinality signal (only 24 distinct values)** that, because of the drift, pairs with almost the *entire range* of true tidal states across the training set — i.e. it carries close to zero mutual information with the actual current field. Conditioning on it doesn't just fail to help; the network partially (mis)uses it, which is worse than ignoring it.

3. **Split methodology changes what's being measured, and can't fix a bad feature.** The chronological → blocked-stratified experiment (#5 → #6) isolated this cleanly: fixing the `norm_days` OOD-extrapolation problem made the *unconditioned* baseline better (as expected — a stratified split is an easier interpolation task) but made the calendar-conditioned model *worse*. The split matters for measurement validity, but the underlying weak-feature problem is orthogonal to it.

4. **Training loss is not a reliable proxy for RePaint reconstruction quality.** Every model here reaches a similar `eps_MSE + curl_div` validation loss (~0.0002–0.0003) regardless of whether its downstream RMSE is 0.12 or 0.29 — the loss doesn't directly measure the iterative-resampling reconstruction task RePaint performs at inference. Always evaluate with the actual inference method you care about, not just val loss.

---

## Related work not in this folder

The conditioning approach explored here (a single global scalar, injected
additively into the timestep embedding) is one of two conditioning styles
tried this project. The other — per-pixel spatial conditioning (known
robot-path pixels, distance-to-path, 13h/25h temporal prior *fields*, grid
coordinates, distance-to-coast; concatenated as extra input channels rather
than added to the timestep embedding) — lives in **`../Stride Conditional/`**
and outperforms every model in this folder (best RMSE 0.102, vs. this
folder's best of 0.124). See `Stride Conditional/results/` for those numbers.

## File guide

- `stjohn_hourly_5m_velocity_ramhead_v2.mat` — raw source data (u, v, ocean_time).
- `build_stjohn_pickle.py` / `build_tidal_pickle.py` — build the base (unconditioned) and tidal-feature pickles.
- `data_tidal.pickle` — u/v fields (chronological 70/15/15 split) + tidal phase features; also the base for the hour-of-day pickle.
- `test_calendar_feats.npy` — precomputed calendar features for the *original* (non-zero-init) TimeCond model's test split.
- `infer_compare_*.py` — the various comparison/eval scripts (RePaint r=1 and DPS), one per experiment above.
- `infer_compare_results/` — saved CSVs, bar charts, and run logs for every comparison.
- `ways_to_condition.txt` — empty; unused scratch file from early planning.
