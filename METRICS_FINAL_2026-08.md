# FINAL METRIC SUITE — SETTLED 2026-08-15

Four verified literature sweeps (probabilistic core · spatial-verification standards ·
topological adoption · adversarial redundancy). Claims tagged VERIFIED (primary page fetched
+ quoted) vs REPORTED (search-level). **This list is closed.**

Framing sentence for the paper:
> *"We evaluate across the spatial-verification families of Gilleland et al. (2009) that fit
> continuous signed vector fields — neighborhood (FSS), spectral (radially-averaged KE PSD),
> and object-based (Okubo–Weiss eddy matching) — alongside the standard ensemble battery
> (fair CRPS, spread–skill, rank histogram, conformal coverage)."*

---

## THE 8 HEADLINE METRICS

### Accuracy
| # | metric | one-line defense |
|---|---|---|
| 1 | **RMSE (m/s)** — reported **split: at observed vs unobserved locations** | The split is non-negotiable: ReconMOST reports a 14× gap between guidance and reconstruction points (VERIFIED). A reviewer *will* ask whether the reconstruction honors the robot's own measurements. Zero cost — it is a stratification, not a new metric. |
| 2 | **Angle error (°)** | The **magnitude-collapse discriminator**. On vector fields, shrinking speeds toward zero *improves* RMSE; angle error is scale-invariant and separates "knows the flow direction" from "hedged." Our documented failure mode + what the planner consumes. Precedent in current-vector inversion (AAE, REPORTED). |

### Probabilistic skill + calibration
| # | metric | one-line defense |
|---|---|---|
| 3 | **CRPS (m/s, fair-corrected)** — figure carries a **pooled-CRPS inset** | The headline proper score; degenerates to MAE so deterministic baselines compete on the same axis. Fair correction (Ferro 2014) because m=20. Pooled inset because marginal CRPS cannot see *joint* spatial coherence (GenCast, REPORTED) — one panel, not a headline slot. |
| 4 | **Spread–skill ratio** | Calibration as a **scalar** — goes in the table beside all baselines. Paired with #5 by community convention (CorrDiff, GenCast, REPORTED). |
| 5 | **Rank histogram** | Calibration as a **figure**, threshold-free (works on continuous fields where event-based reliability needs an invented threshold). |
| — | *(+ conformal empirical coverage @90/50 as a table scalar; reliability diagram kept as the before/after conformal figure)* | Conformal is a **method**; what reports it is coverage. |

### Structural / physical
| # | metric | one-line defense |
|---|---|---|
| 6 | **KE power spectrum (radially-averaged PSD)** | **The best-supported structural metric in this literature** and native to continuous signed fields. VERIFIED in CorrDiff; corroborated GenCast/Asefi/AirCast-SR. Omitting it invites "your samples are just blurry" with no defense. **Currently missing from our harness — must add.** |
| 7 | **Okubo–Weiss eddy hit-rate / ensemble eddy recall** (near/far split) | The ocean-native, **ensemble-aware** object metric — 20 draws = 20 structural hypotheses, which no deterministic object score can express. Planner-relevant. Canonical lineage (Okubo 1970; Weiss 1991; Chelton 2011). ⚠️ Report **threshold sensitivity** or cross-check a second detector: OW detection rate is ~52% vs alternatives and "strongly depended on the choice of threshold" (REPORTED, JTECH 2021). |
| 8 | **FSS (Fractions Skill Score)** on speed | The **neighborhood family** — and per ECMWF's operational statement, the named answer to the double-penalty problem: *"scores that rely on neighbourhood analyses of different sizes instead of just point-wise"*; *"FSS … does not automatically penalise location errors"* (VERIFIED). Yields the **skilful spatial scale** — "the reconstruction has skill at scales ≥ X" — which is exactly the collaborators' displaced-but-present question. Needs a stated speed threshold; justify in one line. |

---

## SUPPORTING (computed, table/appendix only — no headline slots)
- **SAL** (S and per-draw S_drw on |vorticity|) — see the SAL ruling below.
- **SSIM (on speed) + CC (on anomalies)** — defensive: reported by Asefi (VERIFIED) and GenDA (VERIFIED, "SSIM by 23–33%"), i.e. 2 of 5 neighbors. Present them *with* Asefi's own published critique that these metrics "tend to emphasize large-scale structures and fail to capture the full quality … due to spectral bias" (REPORTED). If they saturate across our baselines while RAPSD/eddy recall separate them, that **empirically justifies our structural choices using the neighboring paper's own argument.** Compute SSIM on speed (not averaged over u,v); CC on anomalies (raw-field CC saturates ~0.95).
- **KE ratio (pred/true)** — one scalar; the pre-answered EKE question + a direct magnitude-collapse number.
- **Energy score, width@90, near-path per-draw %, mode_iou, vec_corr** — appendix.
- **EMD** — reframed as a **distributional** metric (PDF match), never as spatial structure (NICHE there; the 2025 optimal-transport spatial work is a proposal).

## CUT
- **mode_disp** — noisy (~21–31 cells for every method); superseded by eddy recall.
- **SAL from the headline** — demoted, not deleted (see ruling).
- **EKE as a separate metric** — it is the integral of the KE spectrum; adding it invites the redundancy objection. KE-ratio scalar covers it.
- **Scale-separation (wavelet) / field-deformation families** — canonical in the taxonomy, unused in ML papers.
- **Anything topological** — see ruling.

---

## RULING 1 — Topological metrics: ADD NOTHING (settled)
Persistent homology / Betti numbers / Morse–Smale / critical-point analysis appear in geoscience
as **analysis, classification, and tracking tools applied to one field at a time — never as a
metric scoring a prediction against truth.** VERIFIED: the AMS TDA primer (AIES 2023) feeds a
*classifier*; the 2025 cyclone-topology paper computes Wasserstein distances *between consecutive
time steps of the same dataset*, not model vs truth. The only topological *evaluation* framework
that exists (TopoCast, arXiv:2606.25439, 2026) is months old, self-described as novel, and
operates on **1-D time series**, not 2-D fields. There is no adopted topological verification
metric to omit.

**Also: rename the section "object-based / feature-based verification," not "topological
accuracy."** Object-based verification is the accepted practical response to the
double-penalty/displacement problem; calling it topological is what invites the question.

## RULING 2 — SAL: DEMOTE to supporting (kept, not headlined)
The two adversarial passes disagreed, so this was decided against **our own 40-frame data**:
- **The cut argument (agent):** SAL's **L** degenerates on space-filling fields — when objects
  tile the domain, both centers of mass sit near the center regardless of skill.
- **Our data confirms exactly that failure:** GP — structurally broken (SAL_S +0.73, **zero**
  eddies recovered) — scored **SAL_L 0.176, better than VCNN's 0.187.** A location term that
  ranks the worst model above a reasonable one is not discriminating.
- **But the S component works and earned a real result:** VCNN +0.18 (blurry), GP +0.73 (mush),
  corrdiff draws **−0.008 ≈ structurally perfect** — the cleanest quantitative statement of the
  perception–distortion argument we have.
- SAL is also precip-native (needs a vorticity threshold) with no ocean peer expectation, and is
  deterministic by construction (we extended it per-draw; prior art = ensemble-SAL,
  Radanovics et al. 2018).

**Ruling:** FSS takes the headline displacement slot (better-supported, ensemble-neutral, yields
skilful scale). **SAL is retained in supporting for its S / S_drw components only**, with the L
caveat stated. This honors the professor's request, keeps our best structural result, and puts
the defensible metric in front.

---

## Harness work required
1. **KE power spectrum (RAPSD)** — FFT of (u,v), radial average, predicted vs true by wavenumber. *(the important one — canonical and currently absent)*
2. **FSS** on speed at 2–3 thresholds × neighborhood sizes → report skilful scale.
3. **Fair-CRPS** correction (m=20) — one term.
4. **Pooled CRPS** at 2–3 scales — CRPS-figure inset.
5. **RMSE split** observed vs unobserved — reframe existing near-path computation.
6. **SSIM (speed) + CC (anomalies)** — supplementary table.
7. **KE ratio** scalar; **OW threshold sensitivity** check.
8. Drop mode_disp; relabel EMD as distributional.

## Confidence
HIGH: probabilistic core; RAPSD canonical; no topological metric to add; FSS as the
neighborhood/double-penalty answer; RMSE observed/unobserved split.
MEDIUM: SSIM/CC peer expectation (2 of 5 neighbors — hence supplementary, not headline);
FSS-vs-SAL relative usage (adoption claims REPORTED, not upgraded).
⚠️ **Before submission:** pull **Wernli et al. 2008 (MWR)** and the Gilleland ICP paper directly —
both AMS pages 403'd, so our load-bearing spatial-verification citations are snippet-level.
