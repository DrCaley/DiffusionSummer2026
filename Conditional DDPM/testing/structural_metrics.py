"""
Evaluation/metrics.py

Flow-field similarity metrics for comparing reconstructed vs ground-truth
ocean current fields (u, v on a (94, 44) grid).

Includes, in order of increasing tolerance to small spatial displacement:
  - vector_correlation : pointwise baseline (Crosby-style), sensitive to displacement
  - hausdorff_distance  : modified Hausdorff distance between vorticity-ridge point sets
  - mode_score          : MODE-style object decomposition (Okubo-Weiss eddy core)
  - emd_distance        : optimal-transport distance between point-like flow features

All functions take raw (u, v) arrays of shape (X, Y) with NaNs already
replaced (e.g. via np.nan_to_num) and an `ocean` boolean mask of shape (X, Y)
(True = valid ocean cell). Build `ocean` as the UNION of NaN masks from both
channels -- see land_mask_bug memory: dataset.py's mask (u-channel only)
misses cells that are land only in the v-channel.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# 1. Vector correlation (pointwise baseline)
# ---------------------------------------------------------------------------

def vector_correlation(u1, v1, u2, v2, ocean):
    """Pearson correlation over concatenated (u, v) ocean-cell values.
    Sensitive to small spatial displacement -- fast baseline, not
    displacement-aware."""
    a = np.concatenate([u1[ocean], v1[ocean]])
    b = np.concatenate([u2[ocean], v2[ocean]])
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# 2. Modified Hausdorff distance between vorticity-ridge point sets
# ---------------------------------------------------------------------------

def _vorticity(u, v):
    dvdx = np.gradient(v, axis=0)
    dudy = np.gradient(u, axis=1)
    return dvdx - dudy


def _interior(ocean, coastal_buffer):
    """Ocean cells at least `coastal_buffer` cells from land. Fields are
    land-zeroed, so np.gradient across the coast injects a spurious ~v/2
    vorticity ridge along the entire coastline; that shared rim would otherwise
    dominate the top-|vorticity| point set and reward over-smoothed fields.
    Excluding it (as emd_distance already does) keeps the metric interior-driven."""
    if coastal_buffer <= 0:
        return ocean
    interior = ocean & (ndimage.distance_transform_edt(ocean) > coastal_buffer)
    return interior if interior.any() else ocean         # fallback: tiny domains


def _ridge_points(u, v, ocean, percentile=90, coastal_buffer=4):
    vort = _vorticity(u, v)                               # gradient on full array
    interior = _interior(ocean, coastal_buffer)           # but select interior only
    thresh = np.percentile(np.abs(vort[interior]), percentile)
    ridge = (np.abs(vort) > thresh) & interior
    return np.argwhere(ridge)


def hausdorff_distance(u1, v1, u2, v2, ocean, percentile=90, coastal_buffer=4):
    """Modified (mean nearest-neighbor, both directions) Hausdorff distance,
    in grid cells, between the top-(100-percentile)% |vorticity| point sets
    of each field. Requires the fields to be shifted with edge-fill, not
    cyclic wraparound (a fake seam otherwise dominates the vorticity signal
    -- see conversation / eddy_similarity_metrics memory). `coastal_buffer`
    excludes the land-adjacent ocean ring whose land-zeroed gradient is a
    coastline artifact, not a real vorticity feature."""
    ptsA = _ridge_points(u1, v1, ocean, percentile, coastal_buffer)
    ptsB = _ridge_points(u2, v2, ocean, percentile, coastal_buffer)
    if len(ptsA) == 0 or len(ptsB) == 0:
        return float("nan")
    D = cdist(ptsA, ptsB)
    return float(max(D.min(axis=1).mean(), D.min(axis=0).mean()))


# ---------------------------------------------------------------------------
# 3. MODE-style object decomposition
# ---------------------------------------------------------------------------

def _okubo_weiss(u, v):
    dudx = np.gradient(u, axis=0)
    dudy = np.gradient(u, axis=1)
    dvdx = np.gradient(v, axis=0)
    dvdy = np.gradient(v, axis=1)
    return (dudx - dvdy) ** 2 + (dvdx + dudy) ** 2 - (dvdx - dudy) ** 2


def _largest_object(u, v, ocean, percentile=20, coastal_buffer=4):
    ow = _okubo_weiss(u, v)
    interior = _interior(ocean, coastal_buffer)          # exclude coastal artifact
    thresh = np.percentile(ow[interior], percentile)
    core = (ow < thresh) & interior
    lbl, n = ndimage.label(core)
    if n == 0:
        return core, None, 0
    sizes = ndimage.sum(core, lbl, range(1, n + 1))
    biggest = np.argmax(sizes) + 1
    obj = lbl == biggest
    centroid = np.array(ndimage.center_of_mass(obj))
    return obj, centroid, int(obj.sum())


def mode_score(u1, v1, u2, v2, ocean, percentile=20, coastal_buffer=4):
    """MODE-style object comparison: threshold each field's Okubo-Weiss
    parameter into an eddy-core object (largest connected component),
    then decompose the difference into separate, interpretable terms
    instead of one blended pointwise error.

    Returns a dict with:
        iou           : intersection-over-union of the two core objects
        displacement  : centroid distance in grid cells
        size_ratio    : object2_area / object1_area
        area1, area2  : object pixel counts
    """
    obj1, cen1, area1 = _largest_object(u1, v1, ocean, percentile, coastal_buffer)
    obj2, cen2, area2 = _largest_object(u2, v2, ocean, percentile, coastal_buffer)

    inter = (obj1 & obj2).sum()
    union = (obj1 | obj2).sum()
    iou = inter / union if union > 0 else float("nan")
    displacement = float(np.linalg.norm(cen1 - cen2)) if cen1 is not None and cen2 is not None else float("nan")
    size_ratio = (area2 / area1) if area1 > 0 else float("nan")

    return {
        "iou": float(iou),
        "displacement": displacement,
        "size_ratio": float(size_ratio),
        "area1": area1,
        "area2": area2,
    }


# ---------------------------------------------------------------------------
# 4. EMD / optimal transport on point-like flow features
# ---------------------------------------------------------------------------

def _low_speed_centroids(u, v, mask, percentile=15, min_size=3):
    speed = np.sqrt(u ** 2 + v ** 2)
    thresh = np.percentile(speed[mask], percentile)
    low = (speed < thresh) & mask
    lbl, n = ndimage.label(low)
    pts = []
    for lab in range(1, n + 1):
        comp = lbl == lab
        if comp.sum() >= min_size:
            pts.append(np.array(ndimage.center_of_mass(comp)))
    return np.array(pts) if pts else np.zeros((0, 2))


def emd_distance(u1, v1, u2, v2, ocean, coastal_buffer=4, speed_percentile=15, seed=0):
    """Optimal-transport (Earth Mover's Distance) cost between the two
    fields' low-speed, vortex-center-like point sets. MUST exclude cells
    near the coast (coastal_buffer, in grid cells) or spurious near-land
    low-speed pockets get treated as fake features -- confirmed on this
    dataset's coastline (see eddy_similarity_metrics memory).

    Uses a minimum-cost one-to-one assignment (scipy linear_sum_assignment)
    over the smaller point set; unmatched points from the larger set are
    dropped (a full unequal-mass OT solver would be needed to score them).
    """
    if coastal_buffer > 0:
        dist_to_land = ndimage.distance_transform_edt(ocean)
        interior = ocean & (dist_to_land > coastal_buffer)
    else:
        interior = ocean

    ptsA = _low_speed_centroids(u1, v1, interior, speed_percentile)
    ptsB = _low_speed_centroids(u2, v2, interior, speed_percentile)
    if len(ptsA) == 0 or len(ptsB) == 0:
        return float("nan")

    n = min(len(ptsA), len(ptsB))
    rng = np.random.default_rng(seed)
    A = ptsA[rng.choice(len(ptsA), n, replace=False)] if len(ptsA) > n else ptsA
    B = ptsB[rng.choice(len(ptsB), n, replace=False)] if len(ptsB) > n else ptsB
    D = cdist(A, B)
    row, col = linear_sum_assignment(D)
    return float(D[row, col].mean())


# ---------------------------------------------------------------------------
# Demo / smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pickle
    import os

    path = os.path.join(os.path.dirname(__file__), "..", "data.pickle")
    with open(path, "rb") as f:
        data = pickle.load(f)
    test = data[2]
    land = np.isnan(test[:, :, 0, 0]) | np.isnan(test[:, :, 1, 0])
    ocean = ~land

    def get_uv(i):
        u = np.nan_to_num(test[:, :, 0, i], nan=0.0)
        v = np.nan_to_num(test[:, :, 1, i], nan=0.0)
        return u, v

    u1, v1 = get_uv(1001)
    u2, v2 = get_uv(80)

    print("idx1001 vs idx80:")
    print("  vector_correlation:", vector_correlation(u1, v1, u2, v2, ocean))
    print("  hausdorff_distance:", hausdorff_distance(u1, v1, u2, v2, ocean))
    print("  mode_score        :", mode_score(u1, v1, u2, v2, ocean))
    print("  emd_distance       :", emd_distance(u1, v1, u2, v2, ocean))


# ---------------------------------------------------------------------------
# 5. SAL — Structure / Amplitude / Location (Wernli et al. 2008, MWR)
# ---------------------------------------------------------------------------

def _sal_objects(field, valid, f_frac=1.0 / 15.0, pctl=95):
    """Contiguous objects of `field` (non-negative scalar) above the SAL
    threshold R* = f_frac * (pctl-th percentile of field over `valid`), the
    ICP convention (Wernli et al. 2009). Returns (labels, n, threshold)."""
    vals = field[valid]
    if vals.size == 0 or not np.isfinite(vals).any():
        return np.zeros_like(field, dtype=int), 0, float("nan")
    thr = f_frac * np.percentile(vals, pctl)
    labels, n = ndimage.label((field > thr) & valid)
    return labels, n, thr

def _sal_stats(field, valid, d):
    """Per-field SAL ingredients on scalar `field` over `valid` cells:
      dom_mean : domain mean (for A)
      com      : total center of mass (for L1)
      r        : mass-weighted mean object-to-COM distance, scaled ×2/d (for L2)
      V        : mass-weighted scaled volume  sum(Rn * Rn/Rn_max)/sum(Rn) (for S)
    Object decomposition per _sal_objects. Returns None where undefined."""
    dom_mean = float(field[valid].mean()) if valid.any() else float("nan")
    labels, n, _ = _sal_objects(field, valid)
    if n == 0:
        return dom_mean, None, None, None
    w = np.where(valid, field, 0.0)
    com = np.array(ndimage.center_of_mass(w))
    Rn, xn, Vn = [], [], []
    for k in range(1, n + 1):
        m = labels == k
        mass = float(w[m].sum())
        if mass <= 0:
            continue
        Rn.append(mass)
        xn.append(np.array(ndimage.center_of_mass(np.where(m, w, 0.0))))
        Vn.append(mass / float(w[m].max()))              # Rn / Rn_max
    if not Rn:
        return dom_mean, com, None, None
    Rn = np.asarray(Rn)
    r = float((Rn * np.array([np.linalg.norm(x - com) for x in xn])).sum() / Rn.sum())
    V = float((Rn * np.asarray(Vn)).sum() / Rn.sum())
    return dom_mean, com, 2.0 * r / d, V

def sal_score(u1, v1, u2, v2, ocean, coastal_buffer=4, d=None):
    """SAL (Wernli et al. 2008) between field 1 (model) and field 2 (truth),
    computed on |vorticity| so objects are vortical (eddy-like) structures —
    the displacement-tolerant answer to "is the eddy there, roughly?".

      S (structure) in [-2,2]: >0 = objects too large/flat (blurry),
                               <0 = too peaked/compact; 0 perfect.
      A (amplitude) in [-2,2]: signed domain-mean bias of |vorticity|.
      L = L1 + L2   in [0,2] : L1 = whole-field center-of-mass displacement,
                               L2 = spread of objects about the COM; 0 perfect.

    Uses the coastal-buffered interior (land-zeroed gradients otherwise create
    a fake coastline ridge — same rationale as hausdorff/mode above). `d` is
    the largest pairwise distance between interior cells (the SAL length
    scale); pass it precomputed when scoring many fields on one mask.
    Returns dict(S, A, L, L1, L2); components are NaN when either field has
    no objects (quiescent frame at this threshold).
    """
    interior = _interior(ocean, coastal_buffer)
    z1 = np.abs(_vorticity(u1, v1))
    z2 = np.abs(_vorticity(u2, v2))
    if d is None:                                        # SAL length scale: interior diameter
        pts = np.argwhere(interior)                      # (subsampled — exact diameter isn't
        d = float(cdist(pts[::7], pts[::7]).max()) if len(pts) > 1 else 1.0   # needed at 1/d scale)
    m1, com1, r1, V1 = _sal_stats(z1, interior, d)
    m2, com2, r2, V2 = _sal_stats(z2, interior, d)
    A = (m1 - m2) / (0.5 * (m1 + m2)) if (m1 + m2) > 0 else float("nan")
    if com1 is None or com2 is None:
        return {"S": float("nan"), "A": float(A), "L": float("nan"),
                "L1": float("nan"), "L2": float("nan")}
    L1 = float(np.linalg.norm(com1 - com2)) / d
    L2 = abs(r1 - r2) if (r1 is not None and r2 is not None) else float("nan")
    S = ((V1 - V2) / (0.5 * (V1 + V2))
         if (V1 is not None and V2 is not None and (V1 + V2) > 0) else float("nan"))
    return {"S": float(S), "A": float(A), "L": float(L1 + L2) if np.isfinite(L2) else float("nan"),
            "L1": L1, "L2": float(L2) if L2 is not None else float("nan")}
