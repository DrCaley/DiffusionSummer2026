# Field Literature Review — August 2026
**Positioning, state-of-the-art model, state-of-the-art metric.**
Compiled from four parallel verified surveys (backbones · sparse reconstruction · ocean+AUV · metrics).
Verification protocol: claims marked **VERIFIED** were checked on the primary page (arXiv abstract /
publisher / Scholar) with verbatim quotes; **REPORTED** = search-level metadata only. Comparative claims
labeled [self-claim] vs [intercomparison].

---

## 0. The three answers, up front

**Q1 — The state-of-the-art model?** There is **no single one** — SOTA is per-subproblem:
- *Global ensemble forecasting:* **GenCast** (diffusion; Nature 2025) — the flagship result; ECMWF's
  **AIFS-CRPS** is the operational push (CRPS-trained, single-pass sampling).
- *Downscaling / mean+residual:* **CorrDiff-class residual diffusion is still the reference and still
  competitive.** The only true intercomparison (Rampal et al.) finds **diffusion ≈ flow matching, both
  better-calibrated than GANs.** NVIDIA's own successor (AFM, ICML 2025) swaps the core to flow matching
  [self-claim of gains] **but keeps the mean + generative-residual decomposition** — the design we use.
- *Sparse-observation field reconstruction (our problem):* **no established SOTA, no shared benchmark —
  every published claim is self-referential.** The slot is open (see §3).

**Q2 — The state-of-the-art metric?** **CRPS — which has been *promoted*, not replaced:** it is now the
*training loss* of flagship models (AIFS-CRPS, FuXi-ENS, CRPS-LAM). The verified flagship evaluation
suite = **CRPS + ensemble-mean RMSE + spread/skill ratio + rank histograms** (+ Brier for extremes,
power spectra, and GenCast's **pooled CRPS** for spatial structure). Conformal prediction is **not**
flagship canon — our conformal layer is *added rigor beyond current practice*, a differentiator.

**Q3 — Our positioning?** The verified gap: **no paper combines (i) full 2-D ocean *vector-current*
reconstruction, (ii) robot-trajectory-structured sparsity, and (iii) demonstrated calibrated per-cell
uncertainty (+ (iv) planner integration).** Every individual axis now has a 2025–26 claimant; the
conjunction does not. Position the paper on the conjunction, precisely.

---

## 1. Backbones: diffusion vs flow matching vs stochastic interpolants (VERIFIED highlights)

- **CorrDiff** (Mardani et al., arXiv:2309.15214; Comms Earth & Env 2025): the reference residual method.
  Abstract is honest: *"CorrDiff exhibits encouraging skill in bulk MAE and CRPS"*; *"Calibration of model
  uncertainty remains challenging"* — i.e., the under-dispersion we measured **replicates the published
  behavior**; our conformal layer addresses their stated open problem.
- **Being scaled up in 2026**, not retired: China 3-km CorrDiff (EGUsphere 2026-822, →GMD), HiRO-ACE
  (arXiv:2512.18224, →AGU Advances).
- **AFM/SFM** (Fotiadis, …, Mardani — ICML 2025, arXiv:2410.19814): same team, same Taiwan benchmark,
  *"significantly outperforms existing methods such as conditional diffusion and flows"* [self-claim] —
  **keeps the deterministic-mean + generative-residual pattern, swaps diffusion→FM.**
- **Only true intercomparison** (Rampal et al., arXiv:2512.13987, precipitation downscaling)
  [intercomparison]: *"GANs, flow matching and diffusion perform competitively across most metrics, except
  that diffusion and flow matching produce higher-fidelity predictions and better-calibrated ensembles
  compared to GANs."* Also: higher-order solvers cut diffusion sampling cost *"with only a minor reduction
  in skill"* (→ our 16-step DPM-Solver++ is exactly this).
- **Independent FM-vs-diffusion head-to-head** (Wetherell, arXiv:2606.00281): FM wins spatial skill but
  *"underestimates the upper tail … resulting in a dry bias"* — author's own verdict: *"competitive."*
- **Stochastic interpolants**: *"competitive baseline for physical emulation"* (Zhou et al.,
  arXiv:2509.26282), advantage specific to autoregressive next-state settings; **CDSI** (arXiv:2603.03838)
  abstract makes **no comparative claim vs diffusion at all**. SI-turbulence (arXiv:2508.13770) claims wins
  but doesn't name competitors in the abstract; journal status unverified.
- **Consistency models** (Swift, arXiv:2509.25631): 39× **faster**, skill *"competitive"* — a sampler-cost
  result, not a quality win.

**Verdict:** residual diffusion is a **validated default, not a dated choice**; the *sampler* was the dated
part and we already modernized it. Reviewer-proofing sentence (use nearly verbatim): *"the residual
decomposition is backbone-agnostic; we use a diffusion core as a validated default rather than a claimed
optimum, and note flow-matching/interpolant cores (Fotiadis et al. 2025) as drop-in alternatives."*

## 2. Sparse-observation reconstruction: the method families (13 abstracts VERIFIED)

| family | flagship 2024–26 | UQ shown? |
|---|---|---|
| Guided/posterior diffusion | Amorós-Trepat et al. (Thuerey grp), PoF 38:015112 2026, arXiv:2510.19971 | none in abstract |
| Conditionally-trained diffusion | Tsao et al. AIES 2026 (1% coverage); **SOLID** arXiv:2603.04431; **Asefi** arXiv:2604.02850 / 2507.06479 (IOP) | SOLID: calibration-headline (ρ>0.7); others: ensembles w/o calibration |
| Cross-attention conditioning | Zhuang/Cheng/Duraisamy, CMAME, arXiv:2409.00230 | capability, not demonstrated |
| Transformer sparse-sensing (det.) | **Senseiver**, Nat. Mach. Intell. 2023 | deterministic — none |
| Flow matching | Patched FM arXiv:2606.22084 (0.25% coverage); FM4PDE arXiv:2605.25509 (guidance-bias theory); RPFM arXiv:2605.28625 (ICML'26, "calibrated") | RPFM claims calibrated; metric unnamed |
| AE–diffusion cascade | Yi et al., JCP 565 2026, arXiv:2512.01572 | none in abstract |

- **No shared benchmark exists** → all "SOTA" claims in this subfield are self-referential. (This is a
  quotable related-work sentence.)
- **Calibration is the field's blind spot:** of 14 papers, exactly one (SOLID) makes it the headline; none
  verifiably shows coverage/rank-histogram/conformal rigor at abstract level.
- **Trajectory sparsity**: claimed only by GenDA-urban (below) and TGPP (radio maps, arXiv:2605.05844);
  Li et al. (Comms Phys 2025) reconstruct along-track signals, not the surrounding field.

## 3. Ocean + AUV: competitors, threats, baselines (VERIFIED highlights)

**Two papers named "GenDA" — never conflate:**
- *GenDA-ocean* (Martin, Manucharyan & Klein, JAMES 2025, 10.1029/2025MS005063) — score-based diffusion
  assimilating **satellite** obs → surface currents. Peer-reviewed, closest published ocean work. Not
  vehicle-track; no decision-facing calibration; no planner. [REPORTED metadata, well-corroborated]
- *GenDA-urban* (Giral et al., arXiv:2601.11440, v3 Jul 2026) — **FULL TEXT READ 2026-08-12 — corrects the
  abstract-level claim.** It DOES produce ensembles and **reports CRPS** (0.040–0.058) + Wasserstein:
  *"generative posterior reconstruction, producing ensembles of physically plausible flow fields that
  support uncertainty-aware inference."* Trajectory obs = *path-like routes on street networks, aggregated
  over STEADY RANS flows* (0.03–1.3% coverage; trajectories degrade accuracy vs random: RRMSE 0.345 vs
  0.291). Still absent (verified in full text): **any calibration analysis beyond CRPS** (no coverage /
  reliability / rank histograms / conformal), time-varying fields, ocean, realistic vehicle paths, and any
  planning/downstream use. → nearest UQ-bearing neighbor; not calibration-certified, not ocean, not unsteady.

**The Asefi line (He/Chattopadhyay) — biggest single overlap, publishes fast:**
- arXiv:2507.06479 (**now journal-published**, IOP 10.1088/3049-4753/ae0b70) — **FULL TEXT READ 2026-08-12
  (arXiv v1): the threat is much weaker than feared.** Despite the DDPM, evaluation is **deterministic-only**
  — a single reconstruction, **no ensembles, no CRPS/spread/coverage/calibration of any kind**; metrics are
  RMSE/CC/SSIM/spectra/KE/vorticity. Obs geometry = *random 99% grid removal* (synthetic) or *satellite
  nadir tracks* (real) — not vehicle transects. **No physical constraints** (their own words: data-driven
  models "inherently lack explicit physical constraints"); no robotics. Architecture note worth citing: it
  is a **two-stage deterministic-first-guess (FNO) + conditional diffusion refinement** — structurally the
  same pattern as our VCNN+CorrDiff, but producing point estimates where we produce calibrated
  distributions. That contrast is a clean related-work sentence. (Journal version could differ — v1 read.)
- arXiv:2604.02850: conditional DDPM, Gulf of Mexico, surface→3-D T/S/velocity. Probabilistic; calibration
  not stated. [abstract-level]

**The planning loop is claimed via normalizing flows, not diffusion:** *Algorithms* 19(2):147 (Feb 2026,
10.3390/a19020147) — ST-GNN + CNF inside an adaptive AUV planner. **Detailed-abstract check 2026-08-12
(full text inaccessible — MDPI blocks fetchers AND the browser pane; verify at camera-ready):** the CNF
reconstructs **OCCUPANCY** (*"multi-hypothesis occupancy samples and uncertainty for unobserved regions"*
under sonar occlusion) — **not the current field**; currents enter only as priors in edge feasibility.
**BUT it uses conformal calibration** (*"conformal calibration reduces coverage error by about 6.6%"*)
[REPORTED]. → Two consequences: (a) on the reconstruction axis it is further from us than feared
(obstacles, not currents); (b) **conformal-in-an-AUV-pipeline now has precedent** — cite it; our claim
narrows to "conformally calibrated *current-field* reconstruction," which remains unclaimed.

**Uncertainty-aware ocean diffusion DA exists:** DiffSRDA (arXiv:2604.21180) — ensemble spread
"concentrated in dynamically active regions"; **plausibility, not calibration.**

**Baselines verified:**
- SOM — exact citation: McCammon, Jia & Zhang, *"Predicting time-varying flow fields using sparse
  observations with self-organizing maps,"* IEEE/OES AUV Symposium 2024 (SOM manifold + recursive Bayesian
  filter updated by AUV current obs; vs two GP estimators; 2-yr Ram Head, St. John USVI data — the same
  region as our dataset lineage).
- Analog DA — Lguensat et al., MWR 145(10):4093–4107, 2017. Cite accurately: catalog-based analog
  forecasting inside EnKF/particle filters, **demonstrated on Lorenz-63/96** (ocean applications are
  follow-ups).
- **No new McCammon/Caley 2025–26 publications surfaced** (≈5 searches; absence of evidence, not proof).

**Conformal in neighboring fields:** GeoConformal (Annals AAG 2025), EO conformal (arXiv:2401.06421),
conformal-for-robotics (UPenn xLAB). **No paper applies conformal to generative ocean-current
reconstruction** → our distance-adaptive conformal is first-in-niche as far as verified.

## 4. Metrics: the flagship suites (VERIFIED)

| flagship | trains on | reports |
|---|---|---|
| GenCast (Nature 2025) | diffusion loss | **CRPS** (headline), ens-mean RMSE, bias, spread/skill, rank histograms, Brier (extremes), **pooled CRPS** (120–3828 km, avg+max), spectra, REV, TC tracks |
| AIFS-CRPS (ECMWF, arXiv:2412.15832) | **CRPS as loss** (afCRPS) | fair CRPS, ens-mean RMSE, spread, ACC, spectra, MJO |
| NeuralGCM (Nature 2024) | CRPS-based (stoch.) | CRPS, RMSE/ACC (WeatherBench2), spread/skill, spectra, climate diagnostics |
| FuXi-ENS (Sci Adv 2025) | **CRPS+KL loss** | RMSE/ACC, CRPS, SSR, Brier (extremes), TC position |
| CorrDiff (CEE 2025) | MSE + diffusion | ens-mean MAE, **CRPS**, spread-skill, **rank histograms (honestly reporting under-dispersion)**, spectra, PDFs |

- **CRPS→training-loss trend:** AIFS-CRPS, FuXi-ENS, CRPS-LAM (arXiv:2510.09484; 39× faster than a
  diffusion LAM). Nothing is replacing CRPS; complements only (Pic et al. ASCMO 2025 aggregation/
  transformation framework — pooled CRPS and variogram score are both instances; Allen et al. pre-rank
  histograms + e-values).
- **Adoptable upgrades for us:** (1) **fair CRPS** (finite-ensemble correction — one line); (2) **pooled
  CRPS** at 2–3 scales (the modern spatial-structure check); (3) optionally Allen-style pre-rank tests.
- **Conformal:** absent from all five flagships (VERIFIED absence) → frame ours as *"calibration rigor
  beyond current flagship practice,"* with the exchangeability caveat stated.

## 5. Our exact claim (drafted for the paper)

> *"We present, to our knowledge, the first reconstruction of full time-varying 2-D ocean current fields
> from observations along an autonomous vehicle's trajectory with **demonstrated calibration** — coverage,
> reliability, spread–skill and rank-histogram diagnostics, plus distance-adaptive conformal guarantees —
> evaluated against deterministic (VCNN), geostatistical (GP), analog, SOM, and prior generative baselines.
> The nearest neighbors each lack at least one axis: trajectory-conditioned diffusion for steady urban wind
> reports CRPS-scored ensembles but no calibration analysis (Giral et al. 2026); extreme-sparsity ocean
> diffusion evaluates only deterministic point estimates despite the generative model (Asefi et al. 2026);
> calibration-first sparse diffusion exists outside oceanography (Valencia et al. 2026); and AUV planners
> consume conformally-calibrated occupancy — not current-field — reconstructions (Algorithms 2026)."*

**Cautions:** (1) do **not** claim divergence-free for the shipped corrdiff — that was the stream-function
line; div-free is an available extension, not a current property. (2) Full-read status 2026-08-12:
GenDA-urban v3 ✅ read (correction applied: it HAS CRPS ensembles); Asefi ✅ read (v1 — deterministic-only
eval confirmed; re-check the IOP version at camera-ready); Algorithms 19(2):147 ❌ full text inaccessible
(MDPI blocks automated access; detailed abstract used — verify manually before camera-ready, especially
the conformal-on-occupancy reading). (3) Preprint velocity in this space is high; re-run the novelty
sweep near submission.

## 6. Action items extracted
1. Add **fair CRPS** + **pooled CRPS** columns to the harness (cheap; flagship-aligned).
2. Read in full: GenDA-urban v3 (2601.11440), Asefi IOP version, Algorithms 19(2):147.
3. Adopt the backbone-agnostic sentence (§1) + the claim paragraph (§5) in the draft.
4. Cite SOM with its exact title; describe AnDA's testbeds accurately.
5. Optional (post-deadline): flow-matching core ablation (AFM-style) — the one reviewer request we can
   anticipate.

---

## ADDENDUM 2026-08-15 — two framing corrections (no new experiments needed)

### ★ CRITICAL: the σ-dial mechanism has prior art — cite it or lose the claim
**Ho et al., "Cascaded Diffusion Models for High Fidelity Image Generation," arXiv:2106.15282**
introduced **conditioning augmentation**: train over a range of conditioning-noise levels,
feed the level to the denoiser, sweep it at inference. That is structurally identical to
sigma~U(0,10%) + the dial. VERIFIED (abstract): *"conditioning augmentation prevents
compounding error during sampling in a cascaded model."* An image-diffusion reviewer will
recognise it immediately.

**Do NOT claim "we introduce noise-level conditioning."** Cite CDM and reposition to what
actually survives:
1. the augmentation level is given a **physical meaning** (sensor error sigma, not a
   hallucination knob),
2. we demonstrate a **monotone, calibrated** uncertainty response to it (validated: spread
   rises with the dial; matched-dial keeps calibration under real injected noise),
3. it is **coupled to split conformal** so ONE model gives valid coverage across sensor
   grades.
That claim is defensible; "we invented the dial" is not.

### GenDA-urban v3 now explicitly claims trajectory observations
arXiv:2601.11440 **v3 (9 Jul 2026)**, VERIFIED: *"We consider both sparse fixed sensors and
trajectory-based observations using the same reconstruction procedure."* Our earlier threat
note understated this. Trajectory-structured sparsity alone is no longer ours to claim — the
conjunction (ocean vector currents + trajectory sparsity + demonstrated calibration) still is.
They have no conformal and no coverage analysis.

### Model improvements: nothing clears the evidence bar
- **CFG: do not add.** Evidence points the wrong way for our headline metric — REPORTED
  (arXiv:2605.31204, precip nowcasting): *"CRPS rises monotonically as guidance increases,
  reflecting reduced distributional coverage."* GenDA's CFG gains are vs GNN baselines, not a
  CFG on/off ablation, so they are not evidence CFG helps. Optional cheap pre-empt: sweep
  cfg_scale on the existing train_cond checkpoint and show CRPS degrading (one figure panel,
  no retraining).
- **Bathymetry:** no verified ablation evidence in a comparable setting; the evidenced part
  (geographic/coordinate information) we ALREADY have via coord_x/coord_y/dist_coast. Worth
  one run only as a cheap ablation row, not as an expected win.
- **EMA:** already used. Post-hoc EMA (Karras 2312.02696) states no quantified gain in its
  abstract and needs retraining. Reject.
- Self-conditioning / alternative parameterisations / loss weighting / test-time ensembling:
  no comparable-setting evidence found. Reject.

### Uncertainty decision-value (the planner claim)
- **No standard no-planner proxy exists** for "our uncertainty helps path planning." Either
  show a planner or don't claim it.
- BUT the *informativeness* claim has an AMS-endorsed diagnostic we lack: the **discard test
  + spread-skill plot + monotonicity fraction** (Haynes et al. 2023, *AIES* 2,
  doi:10.1175/AIES-D-22-0061.1, VERIFIED) — the geoscience name for sparsification/AUSE
  (Ilg et al. ECCV 2018, arXiv:1802.07095). ~1 day, expected by our audience. DO THIS.
- **Precedent that we don't need a planner demo:** SAGE (arXiv:2603.16272, Mar 2026), a peer
  ocean diffusion-UQ paper, publishes with no sampling/planner experiment at all.
- **Warning if we do attempt a sampling experiment:** greedy max-variance placement can LOSE
  to uniform for learned reconstructors (arXiv:2605.14137, REPORTED), because model accuracy
  depends on the observation configuration. Run it quietly before promising it.

### Still unverified (check before camera-ready)
MDPI IJGI 15(4):171 (STGPD, explicit observation-noise model inside the sampler — closest in
spirit to the dial; MDPI blocks fetchers); the CFG/CRPS and Anemoi conditioning-noise
sentences (body text, REPORTED only).
