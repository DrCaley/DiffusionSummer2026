"""
Model-agnostic uncertainty-quality metrics for the model-selection harness.

These are the STANDARD proper scoring rules / calibration diagnostics that the
existing probes do NOT compute (the repo's r_angle/r_magnitude/r_overall measure
the SHAPE of the uncertainty map vs an empirical analog; these measure whether
the ensemble is calibrated in MAGNITUDE against the actual truth). Reviewers at
ICARA/OCEANS will expect CRPS + coverage alongside the bespoke r-values.

Everything here operates on a plain ensemble:
    members : list of np.ndarray, each shape (2, H, W)   -- (u, v) draws
    true    : np.ndarray shape (2, H, W)                 -- ground-truth field
    ocean   : np.ndarray shape (H, W) bool               -- True = ocean cell
All quantities are in whatever units the fields are in (normalized diffusion
units by default); metrics that are unit-sensitive (CRPS, energy score) scale
linearly, so report them consistently or pass fields in physical m/s.

No torch, no model imports -> importable and testable without loading anything.

Self-test:  python "Conditional DDPM/testing/selection_metrics.py"
"""
import numpy as np

EPS = 1e-8


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _stack(members):
    """list of (2,H,W) -> (M, 2, H, W) float64."""
    return np.stack(members, axis=0).astype(np.float64)


def _speed(arr):
    """(..., 2, H, W) -> (..., H, W) Euclidean speed."""
    return np.sqrt((arr ** 2).sum(axis=-3))


def _crps_scalar(A, y):
    """
    Per-cell CRPS for a scalar ensemble, using the exact sorted estimator.

        CRPS = (1/M) Σ_i |x_i - y|  -  (1/(2 M^2)) Σ_i Σ_j |x_i - x_j|

    A : (M, H, W)   ensemble of a scalar quantity
    y : (H, W)      truth
    returns (H, W) per-cell CRPS.
    """
    M = A.shape[0]
    term1 = np.abs(A - y[None]).mean(axis=0)                      # (H,W)
    As = np.sort(A, axis=0)                                       # sort over members
    k = np.arange(1, M + 1).reshape(M, 1, 1)
    # Σ_ij |x_i - x_j| = 2 Σ_k (2k - M - 1) x_(k)   for sorted x
    pair_sum = 2.0 * ((2 * k - M - 1) * As).sum(axis=0)           # (H,W)
    term2 = pair_sum / (2.0 * M * M)
    return term1 - term2


def _energy_score(A, y):
    """
    Per-cell vector energy score (multivariate CRPS) with Euclidean norm.

        ES = (1/M) Σ_i ||x_i - y||  -  (1/(2 M^2)) Σ_i Σ_j ||x_i - x_j||

    A : (M, 2, H, W)   vector ensemble
    y : (2, H, W)      vector truth
    returns (H, W).
    """
    M = A.shape[0]
    term1 = np.sqrt(((A - y[None]) ** 2).sum(axis=1)).mean(axis=0)   # (H,W)
    # pairwise term (loop over pairs -> modest memory; M is small)
    acc = np.zeros(A.shape[-2:], dtype=np.float64)
    for i in range(M):
        d = A[i][None] - A                                          # (M,2,H,W)
        acc += np.sqrt((d ** 2).sum(axis=1)).sum(axis=0)            # (H,W)
    term2 = acc / (2.0 * M * M)
    return term1 - term2


# --------------------------------------------------------------------------- #
# public metrics
# --------------------------------------------------------------------------- #
def crps(members, true, ocean):
    """
    Ocean-mean CRPS for u, v, and speed channels, plus the vector energy score.
    Lower = better. Returns dict.
    """
    A = _stack(members)                       # (M,2,H,W)
    o = ocean
    out = {
        "crps_u":     float(_crps_scalar(A[:, 0], true[0])[o].mean()),
        "crps_v":     float(_crps_scalar(A[:, 1], true[1])[o].mean()),
        "crps_speed": float(_crps_scalar(_speed(A), _speed(true))[o].mean()),
        "energy_score": float(_energy_score(A, true)[o].mean()),
    }
    out["crps_uv"] = 0.5 * (out["crps_u"] + out["crps_v"])
    return out


def interval_coverage(members, true, ocean, levels=(0.5, 0.8, 0.9)):
    """
    Empirical coverage of central prediction intervals. For each nominal level p
    the central-p interval is [q_{(1-p)/2}, q_{(1+p)/2}] of the ensemble, per cell;
    coverage = fraction of ocean cells whose truth lies inside. Well-calibrated
    ==> coverage ≈ p. Computed on speed and on the (u,v) components (averaged).
    Returns {'speed': {p: cov}, 'uv': {p: cov}}.
    """
    A = _stack(members)                       # (M,2,H,W)
    o = ocean
    spd_A = _speed(A); spd_t = _speed(true)
    res = {"speed": {}, "uv": {}}
    for p in levels:
        lo_q, hi_q = (1 - p) / 2, (1 + p) / 2
        # speed
        lo = np.quantile(spd_A, lo_q, axis=0); hi = np.quantile(spd_A, hi_q, axis=0)
        inside = (spd_t >= lo) & (spd_t <= hi)
        res["speed"][p] = float(inside[o].mean())
        # components (average u & v)
        covs = []
        for c in (0, 1):
            lo = np.quantile(A[:, c], lo_q, axis=0); hi = np.quantile(A[:, c], hi_q, axis=0)
            ins = (true[c] >= lo) & (true[c] <= hi)
            covs.append(float(ins[o].mean()))
        res["uv"][p] = float(np.mean(covs))
    return res


def spread_skill(members, true, ocean):
    """
    Spread-skill diagnostics.

    spread_skill_ratio = sqrt(mean_cell ensemble-variance) / RMSE(ensemble mean)
        Well-calibrated ensembles have ratio ≈ 1; <1 = over-confident (too narrow),
        >1 = under-confident (too wide). Ensemble variance is the TOTAL vector
        variance (var_u + var_v); RMSE is the vector RMSE of the mean vs truth.

    spread_error_corr = Pearson r over ocean cells between per-cell ensemble
        std (sqrt total variance) and per-cell error magnitude ||mean - truth||.
        This is the INTERNAL analog of the empirical uncertainty-map r and is the
        single most planning-relevant number: is the model uncertain where it is
        actually wrong (so an IPP planner steered by the spread map samples the
        right places)?
    Returns dict.
    """
    A = _stack(members)                        # (M,2,H,W)
    o = ocean
    mean = A.mean(axis=0)                       # (2,H,W)
    var_cell = A.var(axis=0).sum(axis=0)        # (H,W) total vector variance
    err2_cell = ((mean - true) ** 2).sum(axis=0)  # (H,W) squared error magnitude
    ratio = float(np.sqrt(var_cell[o].mean()) / (np.sqrt(err2_cell[o].mean()) + EPS))
    std_cell = np.sqrt(var_cell[o]); errmag = np.sqrt(err2_cell[o])
    if std_cell.std() < EPS or errmag.std() < EPS:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(std_cell, errmag)[0, 1])
    return {"spread_skill_ratio": ratio, "spread_error_corr": corr}


def rank_histogram(members, true, ocean):
    """Verification rank histogram / Talagrand diagram (Anderson 1996; Hamill 2001) —
    the field-standard ensemble-calibration diagnostic, computed against the realized
    truth only (no reference distribution needed). Per ocean cell & component, the rank
    of truth among the M members is uniform on {0..M} iff truth and members are
    exchangeable (= calibrated). Returns:
      hist         : (M+1,) normalized rank frequencies (flat = calibrated,
                     U-shape = under-dispersed, hump = over-dispersed)
      rank_ri      : reliability index Δ = Σ|hist_i − 1/(M+1)|  (0 = perfectly flat)
      rank_outlier : observed mass in the two extreme bins / expected 2/(M+1)
                     (>1 = under-dispersed, <1 = over-dispersed) — direction scalar.
    """
    A = _stack(members)                                   # (M,2,H,W)
    M = A.shape[0]
    rank = (A < true[None]).sum(axis=0)                   # (2,H,W) ranks 0..M
    ties = (A == true[None]).sum(axis=0)
    if ties.any():        # randomized (seeded) tie-break — ties otherwise fake under-dispersion
        rank = rank + np.random.default_rng(0).integers(0, ties + 1)
    r = rank[:, ocean].ravel()
    hist = np.bincount(r, minlength=M + 1).astype(np.float64)
    hist /= max(hist.sum(), 1)
    u = 1.0 / (M + 1)
    ri = float(np.abs(hist - u).sum())
    outlier = float((hist[0] + hist[-1]) / (2 * u))
    return {"hist": hist, "rank_ri": ri, "rank_outlier": outlier}


def all_uncertainty_metrics(members, true, ocean, levels=(0.5, 0.8, 0.9)):
    """Convenience: everything, flattened into one dict with prefixed keys."""
    out = {}
    out.update(crps(members, true, ocean))
    ss = spread_skill(members, true, ocean); out.update(ss)
    cov = interval_coverage(members, true, ocean, levels)
    for p in levels:
        out[f"cov_speed_{int(p*100)}"] = cov["speed"][p]
        out[f"cov_uv_{int(p*100)}"] = cov["uv"][p]
    rh = rank_histogram(members, true, ocean)
    out["rank_ri"] = rh["rank_ri"]; out["rank_outlier"] = rh["rank_outlier"]
    return out


# --------------------------------------------------------------------------- #
# self-test: a calibrated ensemble should ~hit nominal coverage & ratio≈1;
# an over-confident (too-narrow) ensemble should under-cover with ratio<1.
# --------------------------------------------------------------------------- #
def _selftest():
    rng = np.random.default_rng(0)
    H, W, M = 44, 94, 400
    ocean = np.ones((H, W), bool)
    # Latent mean field; truth and every member are INDEPENDENT draws from
    # N(mu, sigma^2) -> truth is exchangeable with the members (the definition of
    # a calibrated ensemble). sigma varies in space (heteroscedastic) so that the
    # spread-error correlation has something to detect.
    mu = rng.standard_normal((2, H, W)) * 0.3
    sigma = 0.05 + 0.15 * rng.random((H, W))          # per-cell std, 0.05..0.20
    sig2 = sigma[None]                                 # broadcast over (2,H,W)

    def draw(scale=1.0):
        return mu + scale * sig2 * rng.standard_normal((2, H, W))

    cal = [draw() for _ in range(M)]
    truth = draw()                                     # co-draw -> calibrated
    print("--- calibrated ensemble (expect coverage≈nominal, ratio≈1, corr>0) ---")
    c = interval_coverage(cal, truth, ocean)
    print("  coverage speed:", {p: round(v, 3) for p, v in c["speed"].items()})
    print("  coverage uv   :", {p: round(v, 3) for p, v in c["uv"].items()})
    print("  spread_skill  :", {k: round(v, 3) for k, v in spread_skill(cal, truth, ocean).items()})
    print("  crps          :", {k: round(v, 4) for k, v in crps(cal, truth, ocean).items()})
    rh = rank_histogram(cal, truth, ocean)
    print(f"  rank hist     : RI={rh['rank_ri']:.3f} outlier={rh['rank_outlier']:.2f} (expect ~0, ~1)")

    # over-confident: truth is drawn 2.5x wider than the members believe.
    over_truth = mu + 2.5 * sig2 * rng.standard_normal((2, H, W))
    print("--- over-confident: truth 2.5x wider than ensemble (expect under-coverage, ratio<1) ---")
    c2 = interval_coverage(cal, over_truth, ocean)
    print("  coverage uv   :", {p: round(v, 3) for p, v in c2["uv"].items()})
    print("  spread_skill  :", {k: round(v, 3) for k, v in spread_skill(cal, over_truth, ocean).items()})
    rh2 = rank_histogram(cal, over_truth, ocean)
    print(f"  rank hist     : RI={rh2['rank_ri']:.3f} outlier={rh2['rank_outlier']:.2f} (expect U-shape: outlier>1)")

    # under-confident: truth 2.5x NARROWER than the members believe (over-cover, ratio>1).
    und_truth = mu + 0.4 * sig2 * rng.standard_normal((2, H, W))
    print("--- under-confident: truth 2.5x narrower (expect over-coverage, ratio>1) ---")
    c3 = interval_coverage(cal, und_truth, ocean)
    print("  coverage uv   :", {p: round(v, 3) for p, v in c3["uv"].items()})
    print("  spread_skill  :", {k: round(v, 3) for k, v in spread_skill(cal, und_truth, ocean).items()})
    rh3 = rank_histogram(cal, und_truth, ocean)
    print(f"  rank hist     : RI={rh3['rank_ri']:.3f} outlier={rh3['rank_outlier']:.2f} (expect hump: outlier<1)")


if __name__ == "__main__":
    _selftest()


# ---------------------------------------------------------------------------
# Fair (unbiased) CRPS and pooled CRPS -- added in the 2026-08 metric settle.
# ---------------------------------------------------------------------------

def _crps_terms(A, y):
    """(skill, spread) terms of the ensemble CRPS for a scalar ensemble.
        skill  = (1/m) sum_i |x_i - y|
        spread = sum_i sum_j |x_i - x_j|      (undivided; callers set the normalisation)
    A : (M,H,W), y : (H,W).  Returns two (H,W) arrays."""
    M = A.shape[0]
    skill = np.abs(A - y[None]).mean(axis=0)
    As = np.sort(A, axis=0)
    # sum_ij |x_i-x_j| = 2 * sum_i (2i - M + 1) * x_(i)   for sorted x
    w = (2.0 * np.arange(M) - M + 1.0).reshape(M, 1, 1)
    spread = 2.0 * (w * As).sum(axis=0)
    return skill, spread


def crps_fair(members, true, ocean):
    """Fair / unbiased ensemble CRPS (Ferro 2014): the spread term is normalised by
    2*M*(M-1) instead of 2*M^2, removing the finite-ensemble bias that makes a small
    ensemble look better than it is. With M=20 the biased estimator understates CRPS by
    ~5%; the correction matters when comparing ensembles of different sizes (ours vs a
    deterministic 1-member baseline), so the fair version is the one we report.

    For a deterministic forecast (M=1) the spread term is undefined; fair CRPS is defined
    to equal |mu - y| = MAE, matching the standard degenerate case.
    Returns {'crps_fair_u','crps_fair_v','crps_fair_uv'} (ocean-mean, normalised units)."""
    A = _stack(members)                                  # (M,2,H,W)
    M = A.shape[0]
    out = {}
    for ci, cn in ((0, "u"), (1, "v")):
        skill, spread = _crps_terms(A[:, ci], true[ci])
        if M > 1:
            val = skill - spread / (2.0 * M * (M - 1))
        else:
            val = skill                                  # degenerate: CRPS == MAE
        out[f"crps_fair_{cn}"] = float(val[ocean].mean())
    out["crps_fair_uv"] = 0.5 * (out["crps_fair_u"] + out["crps_fair_v"])
    return out


def _block_mean(x, ocean, n):
    """Ocean-weighted block mean of (…,H,W) over n x n blocks; returns the block values
    and a mask of blocks containing any ocean. Land is excluded from the average rather
    than treated as zero, so coastal blocks are not artificially damped."""
    H, W = x.shape[-2:]
    Hp, Wp = (H // n) * n, (W // n) * n
    xs = x[..., :Hp, :Wp].reshape(*x.shape[:-2], Hp // n, n, Wp // n, n)
    os_ = ocean[:Hp, :Wp].reshape(Hp // n, n, Wp // n, n)
    cnt = os_.sum(axis=(1, 3))
    num = (xs * os_[(None,) * (x.ndim - 2)]).sum(axis=(-3, -1))
    return num / np.maximum(cnt, 1), cnt > 0


def crps_pooled(members, true, ocean, scales=(1, 4, 8)):
    """CRPS of spatially POOLED fields (GenCast's average-pooling evaluation). Marginal
    per-cell CRPS is blind to whether ensemble members are JOINTLY coherent in space: an
    ensemble with correct per-cell marginals but scrambled spatial structure scores the
    same as a coherent one. Pooling to n x n blocks before scoring makes the score
    sensitive to that joint structure, so the pooled curve tests spatial calibration at
    each scale. Returns {'crps_pool_<n>': ocean-mean fair CRPS of the pooled field}."""
    A = _stack(members)
    M = A.shape[0]
    out = {}
    for n in scales:
        Ab, m_ok = _block_mean(A, ocean, n)               # (M,2,h,w)
        Tb, _ = _block_mean(true, ocean, n)
        vals = []
        for ci in (0, 1):
            skill, spread = _crps_terms(Ab[:, ci], Tb[ci])
            v = skill - spread / (2.0 * M * (M - 1)) if M > 1 else skill
            vals.append(float(v[m_ok].mean()))
        out[f"crps_pool_{n}"] = 0.5 * (vals[0] + vals[1])
    return out
