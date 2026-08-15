"""
Spectral, neighborhood and image-similarity metrics for ocean current field reconstruction.

The metrics settled in METRICS_FINAL_2026-08:
  radial_ke_spectrum / spectrum_metrics  -- radially-averaged KE power spectrum (RAPSD).
        The canonical structural check for generative field papers (CorrDiff reports it;
        GenCast/AirCast-SR corroborate). Native to continuous signed vector fields, unlike
        the precipitation-derived object metrics. Answers "is it blurry?" scale by scale.
  fss                                    -- Fractions Skill Score (Roberts & Lean 2008), the
        neighborhood family; ECMWF's named answer to the double-penalty problem. Yields the
        SKILFUL SCALE: the smallest neighborhood at which the forecast beats the FSS_useful
        threshold, i.e. "this reconstruction has skill at scales >= X cells".
  ssim_speed / anomaly_cc                -- defensive supplementary metrics (reported by
        Asefi 2026 and GenDA 2026). SSIM on SPEED (a scalar field; averaging SSIM over signed
        u,v is not meaningful); CC on ANOMALIES from the catalog mean (raw-field CC saturates
        near 0.95 and cannot discriminate).

All functions take (2,H,W) float arrays with land already zeroed plus an `ocean` bool mask.
"""
import numpy as np


# --------------------------------------------------------------------------- #
# 1. Radially-averaged kinetic-energy power spectrum (RAPSD)
# --------------------------------------------------------------------------- #
def radial_ke_spectrum(field, ocean, n_bins=24):
    """Radially-averaged KE spectrum E(k) of a (2,H,W) velocity field.

    E(k) = <0.5(|u_hat|^2 + |v_hat|^2)> averaged over the annulus |k| in bin k.
    A Hann window is applied before the FFT: the domain is non-periodic and land-zeroed,
    so an unwindowed transform leaks edge discontinuities into the high wavenumbers and
    would mask exactly the small-scale deficit we are trying to detect. The same window is
    applied to prediction and truth, so the comparison is like-for-like.

    Returns (k_centres, E) with k in cycles per domain-length (non-dimensional).
    """
    u = np.where(ocean, field[0], 0.0).astype(np.float64)
    v = np.where(ocean, field[1], 0.0).astype(np.float64)
    H, W = u.shape
    wy = np.hanning(H)[:, None]; wx = np.hanning(W)[None, :]
    win = wy * wx
    U = np.fft.fftshift(np.fft.fft2(u * win))
    V = np.fft.fftshift(np.fft.fft2(v * win))
    ke = 0.5 * (np.abs(U) ** 2 + np.abs(V) ** 2) / (H * W) ** 2

    ky = np.fft.fftshift(np.fft.fftfreq(H)) * H          # cycles per domain
    kx = np.fft.fftshift(np.fft.fftfreq(W)) * W
    kr = np.hypot(*np.meshgrid(ky, kx, indexing="ij"))
    k_max = min(H, W) / 2.0
    edges = np.linspace(0.5, k_max, n_bins + 1)
    idx = np.digitize(kr.ravel(), edges) - 1
    flat = ke.ravel()
    E = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            E[b] = flat[m].mean()
    return 0.5 * (edges[:-1] + edges[1:]), E


def spectrum_metrics(pred, true, ocean, n_bins=24, small_scale_frac=0.5):
    """Compare predicted vs true KE spectra. Returns

      ke_ratio        total resolved KE ratio pred/true (1 = correct energy; <1 = damped
                      magnitudes -- the one-number magnitude-collapse check, and the
                      pre-answered "where is EKE?" question, EKE being an integral of E(k))
      ke_ratio_small  same restricted to the small-scale half of the spectrum, where
                      over-smoothing shows up first (<1 = blurry, >1 = spurious noise)
      spec_logerr     mean |log10(E_pred/E_true)| over bins with finite power -- a single
                      scale-averaged spectral fidelity number (0 = perfect)
    """
    k, Ep = radial_ke_spectrum(pred, ocean, n_bins)
    _, Et = radial_ke_spectrum(true, ocean, n_bins)
    ok = np.isfinite(Ep) & np.isfinite(Et) & (Et > 0) & (Ep > 0)
    small = ok & (k >= small_scale_frac * k.max())
    return dict(
        ke_ratio=float(np.nansum(Ep[ok]) / np.nansum(Et[ok])) if ok.any() else float("nan"),
        ke_ratio_small=float(np.nansum(Ep[small]) / np.nansum(Et[small])) if small.any() else float("nan"),
        spec_logerr=float(np.mean(np.abs(np.log10(Ep[ok] / Et[ok])))) if ok.any() else float("nan"),
        k=k, E_pred=Ep, E_true=Et)


# --------------------------------------------------------------------------- #
# 2. Fractions Skill Score (neighborhood family)
# --------------------------------------------------------------------------- #
def _fractions(binary, ocean, n):
    """Fractional coverage of `binary` in n x n neighborhoods, over ocean cells only
    (land must not dilute the fraction -- we divide by the ocean count in the window)."""
    from scipy.ndimage import uniform_filter
    if n <= 1:
        return binary.astype(np.float64)
    num = uniform_filter(np.where(ocean, binary, 0).astype(np.float64), size=n, mode="constant")
    den = uniform_filter(ocean.astype(np.float64), size=n, mode="constant")
    return np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)


def fss(pred, true, ocean, pctl=75.0, scales=(1, 3, 5, 9, 15, 21, 31, 41)):
    """Fractions Skill Score on SPEED, thresholded at the `pctl` percentile of the TRUE
    speed field (a percentile threshold rather than an absolute one keeps the event base
    rate fixed across frames and models, which is what makes FSS comparable -- an absolute
    m/s threshold would silently change the event frequency frame to frame).

        FSS(n) = 1 - sum (P_pred - P_true)^2 / (sum P_pred^2 + sum P_true^2)

    Returns {'fss_<n>': value, ..., 'fss_skilful_scale': smallest n with FSS >= FSS_useful},
    where FSS_useful = 0.5 + f0/2 with f0 the event base rate (Roberts & Lean 2008). The
    skilful scale is the headline number: "skill at scales >= X cells".
    """
    sp_p = np.hypot(pred[0], pred[1])
    sp_t = np.hypot(true[0], true[1])
    thr = np.percentile(sp_t[ocean], pctl)     # percentile (not absolute m/s): fixes the event
                                               # base rate across frames so FSS is comparable
    bp = (sp_p > thr) & ocean
    bt = (sp_t > thr) & ocean
    f0 = float(bt[ocean].mean())
    useful = 0.5 + f0 / 2.0
    out, skilful = {}, float("nan")
    for n in scales:
        Pp = _fractions(bp, ocean, n)[ocean]
        Pt = _fractions(bt, ocean, n)[ocean]
        den = np.sum(Pp ** 2) + np.sum(Pt ** 2)
        val = float(1.0 - np.sum((Pp - Pt) ** 2) / den) if den > 0 else float("nan")
        out[f"fss_{n}"] = val
        if np.isnan(skilful) and np.isfinite(val) and val >= useful:
            skilful = float(n)
    out["fss_skilful_scale"] = skilful          # NaN = no skilful scale within `scales`
    out["fss_base_rate"] = f0
    return out


# --------------------------------------------------------------------------- #
# 3. Supplementary image-similarity metrics (defensive; see METRICS_FINAL)
# --------------------------------------------------------------------------- #
def ssim_speed(pred, true, ocean, k1=0.01, k2=0.03, win=7):
    """SSIM computed on the SPEED field (scalar), not averaged over signed u,v. Uniform
    local statistics in a win x win window; dynamic range from the truth field. Reported
    for comparability with Asefi 2026 / GenDA 2026, which headline SSIM."""
    from scipy.ndimage import uniform_filter
    x = np.hypot(pred[0], pred[1]).astype(np.float64)
    y = np.hypot(true[0], true[1]).astype(np.float64)
    L = float(y[ocean].max() - y[ocean].min()) if ocean.any() else 1.0
    if L <= 0:
        return float("nan")
    C1, C2 = (k1 * L) ** 2, (k2 * L) ** 2
    mx = uniform_filter(x, win); my = uniform_filter(y, win)
    vx = uniform_filter(x * x, win) - mx * mx
    vy = uniform_filter(y * y, win) - my * my
    vxy = uniform_filter(x * y, win) - mx * my
    s = ((2 * mx * my + C1) * (2 * vxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (vx + vy + C2))
    return float(s[ocean].mean())


def anomaly_cc(pred, true, clim, ocean):
    """Pearson correlation of ANOMALIES from the catalog-mean field `clim` (2,H,W).
    Raw-field CC is inflated by the mean circulation (saturates ~0.95 for every method and
    cannot discriminate); the anomaly correlation is the informative version."""
    a = np.concatenate([(pred[0] - clim[0])[ocean], (pred[1] - clim[1])[ocean]])
    b = np.concatenate([(true[0] - clim[0])[ocean], (true[1] - clim[1])[ocean]])
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
