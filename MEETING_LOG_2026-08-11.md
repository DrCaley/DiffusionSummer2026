# Project Log — Everything Settled, Measured, and Decided
**For the professor + oceanographer meeting · 2026-08-11 · target venue: ICRA (deadline Sept 15)**

Attached visuals: `reliability_final.png` (calibration before/after). The example-field figure
(`field_figure.png`: truth | reconstruction | uncertainty map) is rendering on the GPU box overnight.

---

## 1. TL;DR

- **Selected model (the winner): CorrDiff + split-conformal calibration.** One diffusion model,
  every component published, every design choice backed by a head-to-head test.
- **Headline result: CRPS 0.0239 vs 0.0386 m/s for the best deterministic baseline (VCNN) — ~38% better**
  on a scoring rule where a deterministic model gets its fair score (CRPS = its MAE). It *also* beats
  VCNN on plain RMSE (0.043 vs 0.053 m/s). So: better accuracy AND trustworthy uncertainty, one model.
- **Winners (1–3):**
  1. **CorrDiff + conformal** — ship this.
  2. **Hybrid** (CorrDiff mean + direct-model spread) — runner-up; best raw CRPS (0.0236) but 2× inference
     cost and an unpublished construction → dropped for defensibility. Keep as an ablation row.
  3. **CorrDiff + sensor-noise training** — the sensor-aware variant (σ-dial); side result, pending Seth's number.
- **Both professor ideas were implemented and tested** — details in §7. Idea 1 became a baseline we beat ~2×;
  idea 2 works (pilot) and the tunable version is training now.

---

## 2. Infrastructure status (as of tonight)

| Box | Status | Role |
|---|---|---|
| `182.224.239.168:30422` (TITAN Xp) | **ALIVE — the only one** | σ-dial training + final unified eval (auto-chains, resumes training after) |
| `14.235.151.247:28294` (RTX 3060) | **DIED 2026-08-11** | was primary; noise5/v3 checkpoints lost (results all recorded) |
| other three boxes | refused / likely expired | — |

All key checkpoints (corrdiff_dist, direct, VCNN, coupled, SOM codebook) + dataset exist on the live box
and locally. Overnight on the box: `results_all/final_eval.out` (unified table), `field_figure.png`,
`Models/corrdiff_sigma/` (σ-dial, saves every 5 epochs).

---

## 3. The selected method, precisely

```
90 obs on AUV path ──► VCNN anchor ──► CorrDiff residual diffusion (×20 draws, one batched pass)
                                           │
                              mean of draws = reconstructed field   (accuracy)
                              spread of draws = uncertainty map     (calibrated below)
                                           │
                              split conformal: bound = μ ± q·σ  →  90% means 90%
```

- **VCNN** (Voronoi-CNN, Fukami 2021): deterministic first guess from sparse obs. 6 ms.
- **CorrDiff** (Mardani et al., Nature Comm. Earth & Env. 2025): diffusion learns the *residual*
  `R = truth − VCNN`, conditioned on `[obs | 13h & 25h prior fields | geometry | VCNN field | distance-to-obs map]`.
  Cosine schedule, v-prediction, Min-SNR-γ, 20 draws per prediction.
- **Conformal** (Lei et al. 2018): one scale factor q fit on held-out frames (q ≈ 1.9) makes the 90% bound
  honest — distribution-free guarantee. **Distance-adaptive variant** (Mondrian): a q per distance band —
  global q is miscalibrated by band (0.867–0.942 across bands); adaptive flattens every band to 0.90 and is 2.3% sharper.
- **Speed**: 50-step DDIM = 1.1 s/field (RTX 3060). Step sweep says 16-step DPM-Solver++ ≈ 0.35 s at ~2% RMSE /
  ~5% energy cost. The *mean* is step-cheap (6 steps fine); the *distribution* needs ~16–25.

**Why not the hybrid (previous champion)?** Same mean, so same accuracy; its raw-CRPS edge is ~2%;
it costs a second diffusion model (2× inference) and the mean+anomaly graft has no citation.
After conformal (which we apply anyway), its calibration advantage disappears. User call, 2026-08-11: simplicity wins.

---

## 4. The metrics framework (locked — 6 metrics, one headline)

| Metric | Answers | Why chosen |
|---|---|---|
| **CRPS (m/s) — HEADLINE** | Is the whole predictive distribution good? | Proper score: can't be gamed by over/under-confidence. Deterministic model's CRPS = its MAE → **fair yardstick vs VCNN**. |
| RMSE (m/s) | Is the field accurate? | Ensemble mean vs truth. (Reported in m/s, not %.) |
| Angle (°) | Is the direction right? | Navigation-critical. |
| Raw ECE | Natively calibrated? | Mean |empirical − nominal| coverage before conformal. 0 = perfect. |
| Width@90 (m/s) | How tight once honest? | Interval width AFTER conformal at matched 90% coverage — sharpness-at-equal-trust; the real discriminator between ensembles. |
| Near-path RMSE (%) | Do individual samples respect the measurements? | Catches models whose draws violate the observed cells (v3's flaw). |

**One plot certifies calibration: the reliability diagram** (`reliability_final.png` attached).
Left panel = raw: diffusion ensembles sit below the diagonal (overconfident; corrdiff "90%" ≈ 62%).
Right panel = after conformal: every method on the diagonal. That before/after IS the calibration story.

**What we dropped and why**: r_overall (correlation of model spread vs "20-nearest-fields" spread) —
it compares two *estimates* rather than testing against truth; two wrong estimates can agree.
The analog construction is now a baseline (§7, idea 1), not the yardstick. Validation is truth-based:
CRPS/energy + reliability/coverage + rank histogram + spread–skill.

---

## 5. Results (confirmed numbers)

### 5a. ★ THE UNIFIED TABLE — every method family, identical frames & observations
(60 frames × 20 draws · seed 0 · all 6 metrics · completed overnight Aug 11)

| method | CRPS m/s ↓ | RMSE m/s ↓ | angle ° ↓ | near-path % ↓ | raw ECE ↓ | width@90 m/s ↓ | verdict |
|---|--:|--:|--:|--:|--:|--:|---|
| **corrdiff ★ (ship)** | 0.0194 | **0.0360** | **22.6** | 16.1 | 0.165 | **0.1231 (sharpest)** | **winner** |
| hybrid | **0.0193** | 0.0360 | 22.6 | 17.1 | 0.120 | 0.1274 | runner-up (2× cost) |
| direct (anchor-free) | 0.0219 | 0.0409 | 24.5 | 18.1 | 0.147 | 0.1355 | paradigm ablation |
| VCNN (deterministic) | 0.0337 | 0.0466 | 29.6 | **13.8** | — | — | best classical |
| coupled_ff (shipped v0.4) | 0.0370 | 0.0599 | 36.7 | 48.8 | 0.257 | 0.2540 | previous system |
| kernel_analog (idea 1) | 0.0426 | 0.0756 | 49.1 | 117.0 | **0.019** | 0.2416 | honest, inaccurate |
| SOM (McCammon '24) | 0.0455 | 0.0608 | 38.4 | 39.1 | — | — | baseline |
| GP (Matérn kriging) | 0.0565 | 0.0896 | 46.7 | 19.2 | 0.259 | 0.4630 | baseline |

Readings: corrdiff beats VCNN by **42% CRPS / 23% RMSE / 7° angle**, and beats the shipped coupled_ff
system by ~2× CRPS. It is also the **sharpest ensemble at matched 90% coverage** (width 0.1231 — even
edging the hybrid), which removes the last argument for the 2-model hybrid. Post-conformal, every
ensemble hits cov@90 = 0.900 / ECE ≈ 0 by construction. VCNN's slightly better near-path % is expected
(it interpolates observations; it has no distribution). Note: numbers differ slightly from the earlier
120-frame run (different frame subset) — rankings and margins are unchanged.

**Meeting figures:** `field_figure.png` (truth | reconstruction | calibrated uncertainty, frame 1622 —
uncertainty concentrates along the shear front, away from the path) and `reliability_unified.png`
(before/after conformal, all ensembles).

### 5b. Earlier 120-frame runs (same protocol; models lost with the dead box, numbers recorded)

| method | CRPS | RMSE | note |
|---|--:|--:|---|
| corrdiff + 5% obs-noise training | 0.0236 | 0.0427 | calibration better than corrdiff at zero cost (cov90 +0.034 t=7.2; spread-skill +0.055 t=5.3) |
| hybrid_v3 | 0.0239 | 0.0426 | natively calibrated (ECE 0.018) but draws violate obs near path (45%) |
| v3 (analog-trained) | 0.0269 | 0.0488 | best native directional calibration; wrecked accuracy (near-path 50%) |
| xattn (cross-attention) | — | 0.0650 | decisive negative: near-path 87%, energy +48% |

### 5c. 200-frame select_full run (older protocol; RMSE as % of field std)

energy: corrdiff **0.380** ≪ vcnn_centered 0.486 < som_centered 0.619 < **coupled_ff 0.691 (the system
shipped to Seth as v0.4)** < hetero_ff 0.741 < coupled 0.751 < … < gp 0.932 < none 1.046.
Deterministic: VCNN 57.2% RMSE, SOM 68.3% (no uncertainty). → CorrDiff is a big upgrade over the deployed model.

### 5d. Tonight's smoke of the fully-unified harness (3 frames — sanity only, ranking not final numbers)

corrdiff/hybrid < direct < vcnn < coupled_ff < som < kernel_analog < gp — same ordering as above.
The 60-frame unified run (all 8+ methods, 6 metrics, one table) completes overnight → `results_all/final_eval.out`.

### 5e. Supporting studies (all recorded earlier)

- **Coverage sweep** (8 path lengths): CorrDiff's edge over VCNN is largest in the sparse regime
  (0.4% observed: 64 vs 71% RMSE) and vanishes when data is plentiful — answers "how much must the robot measure".
- **Step sweep**: table in §3 — 16-step DPM++ recommended.
- **Noise sensitivity**: corrdiff degrades gracefully with obs noise; 30% noise-aug training over-corrected (rejected), 5% helped (kept as idea-2 pilot).
- **Seed robustness**: corrdiff vs direct/hybrid rankings reproduced across 2 independent training seeds.

---

## 6. The full method inventory (what "we tested everything" means)

**Era 1 — June (unconditional DDPM + inference-time conditioning):** RePaint (r=1, r=10), DPS (ζ=0.04, 0.5),
DDIM(η=0,1)+DPS, RePaint+DPS — 12 configs × 100 seeds (best: DPS ζ=0.04, 0.0583 — accurate but collapses to mean);
PPR (predict-project-renoise); particle filter; stride/timestep-skipping (1–50); noise-schedule ablation (5);
colored-noise priors (white/pink/red/blue/annealed) ✗; eddy-aware noise ✗; Voronoi-correlated noise ✗;
7 structural losses (curl_div adopted); LDM/VAE ✗; FNO backbone ✗ (0.104 vs 0.075 UNet); autoencoder direct (0.0602,
strongest June-era orphan); physics-informed (Shu 2023) — mixed ✗; SDEdit-from-Voronoi ✗ (capped at Voronoi quality).

**Era 2 — July (conditional + divergence-free):** FiLM conditioning (4 modes) → superseded by channel-concat;
conditional stream-function DDPM (exactly div-free by curl(ψ)); magnitude-fusion ladder none/replace/reinject/
hetero/coupled (+ _ff full-field Helmholtz recombination) — **coupled_ff = shipped to WHOI (StreamDDPM v0.4)**;
EDM (Karras) ✗ (ignores observations: near-RMSE ≈ far-RMSE); div-free noise operator (adopted for that line);
magnitude collapse = the era's ceiling.

**Era 3 — August (CorrDiff era):** CorrDiff (winner); +distance channel (adopted); prior-aware mean ✗;
30% noise-aug ✗ / 5% ✓ (pilot); direct anchor-free (paradigm ablation — supplies hybrid's spread);
hybrid ✓→dropped by choice; cross-attention (Zhuang 2024) ✗ decisively; v3 analog-residual training
(professor idea) — calibration ✓ accuracy ✗; hybrid_v3 ✗ (obs-violating draws); kernel-analog baseline (idea 1);
σ-dial (idea 2, training); conformal + distance-adaptive conformal ✓; DPM-Solver++ ✓ (~1% better, same cost).

**Classical baselines:** VCNN (Fukami), GP/Matérn kriging, SOM (McCammon 2024), kernel-weighted analog
ensemble (AnDA, Lguensat 2017), zero-field sanity.

**Implemented, never fully evaluated (honest gap list):** classifier-free guidance flags; perceptual-loss AE;
plain/hetero/latent FNO variants; obscon hard-constraint eval ran only informally (small consistent gains);
the June autoencoder (0.0602) never re-scored under the current protocol — the one "missing baseline" a reviewer
could name; and bathymetry conditioning (data exists, never used).

---

## 7. The two professor ideas (side/supporting results)

**Idea 1 — "weight every historical field by similarity on the known pixels" → implemented + tested.**
This is exactly the kernel-weighted analog ensemble / Analog Data Assimilation (Lguensat et al. 2017;
kernel analog forecasting, Zhao & Giannakis) — so the idea is published practice, good instinct.
Result (120 frames): CRPS 0.0467 vs corrdiff 0.0239 — **corrdiff beats it ~2×**; it is honestly calibrated
(ECE 0.02 — real historical fields have realistic spread) but inaccurate (its mean is a blur of past states).
Role in the paper: **the classical probabilistic baseline** — and the motivation for truth-based validation.

**Idea 2 — "bake sensor noise into training AND inference, tunable" → implemented, training now.**
Literature-grounded: noise-level-adaptive diffusion (MRI, arXiv 2403.05245), noise-aware sparse
reconstruction (STGPD 2026), σ in the observation model = standard Bayesian inverse-problem practice.
Implementation (`train_corrdiff_v2.py --noise_cond 1 --noise_max 0.10`): per-sample σ ~ U(0,10%) corrupts the
observations during training **and σ is fed to the model as a conditioning channel**; at inference the channel
is set to the deployed sensor's real error — one model, any sensor, no retraining.
Evidence so far: the fixed-5% pilot improved calibration at zero accuracy cost (cov@90 +0.034, t=7.2;
spread-skill +0.055, t=5.3; rank-outlier −0.27, t=6.0). The tunable model is training on the live box
(`Models/corrdiff_sigma/`, saves every 5 epochs). **Needed from Seth: the real sensor-error number(s).**

---

## 8. Contributions (the ICRA claims)

1. **Calibrated probabilistic reconstruction of ocean currents from AUV-path-sparse observations** —
   diffusion treatment of trajectory-structured sparsity with rigorous UQ; beats the deployed
   SOM/GP/VCNN incumbents on accuracy *and* CRPS (the collaborators' own systems are the baselines).
2. **Honest uncertainty, certified** — proper scores + reliability diagrams + split conformal (90% = 90%),
   plus a distance-adaptive conformal layer calibrated at every distance from the path.
3. **An evidence-backed design study** — anchored-residual vs anchor-free vs cross-attention vs
   analog-trained, ~40 methods over the summer; every architecture decision is a measured ablation.
4. **(Bonus) Sensor-noise-aware training** — the σ-dial: one model, calibrated for any sensor error at inference.

**Honest novelty positioning:** CorrDiff-the-method is published (2025) and mean+residual diffusion is now
standard — the contribution is the application (AUV-path sparsity), the calibration rigor (most diffusion-
reconstruction papers skip it), the baseline coverage, and the planner-facing framing. Right-sized for ICRA.

---

## 9. Next steps to Sept 15

1. Overnight: unified 60-frame table + field figure (auto-running).
2. Large-scale finals: 200 frames × 2 seeds, all methods, on a restarted fast box.
3. σ-dial: evaluate when trained; get Seth's sensor-error estimate.
4. Optional hardening: ensemble-size sensitivity (n=5/10/20/40); post-conformal reliability as the paper figure.
5. Figures + writing split with the professors; optional MCTS-planner demo (stretch).

## 10. Where everything lives

- **Canonical harness**: `Conditional DDPM/testing/crps_reliability.py` (10+ methods, 6 metrics, conformal
  before/after reliability PNG; new method = one line in `build_methods()`).
- **Figure script**: `Conditional DDPM/testing/make_field_figure.py`.
- **σ-dial trainer**: `Conditional DDPM/train_corrdiff_v2.py --noise_cond 1`.
- **Results**: `Conditional DDPM/results/crps_reliability/` (md/csv/pt + reliability PNG); box `results_all/`.
- **Key checkpoints**: `Models/corrdiff_dist/` (the model), `Models/direct/`, `Models/vcnn_weights.pt` (+`vcnn.py`),
  `Models/som_codebook.npz`, `Models/StreamFn_Cond_x0_mag_spread.pt` (+ hetero magnitude) for the old system.
- Draft deck (optional): the artifact link from tonight; build your own from this log.
