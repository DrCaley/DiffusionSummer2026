"""
Deterministic / classical baseline adapters for the full model-comparison harness.

Both adapters speak the harness's native convention:
    grid  : research orientation (2, H=94, W=44), land cells = 0
    units : NORMALIZED (physical m/s divided by `data_std`, the same constant the
            diffusion pipeline trains with) — one unit system across all models.

VCNNAdapter wraps the *benchmarked* V-CNN shipped in DDPMLibrary (the one Seth's
team uses), NOT the older research-repo Voronoi nets — so the paper's baseline
numbers match the deliverable. Its checkpoint is self-contained (weights, config,
per-component norm stats, ocean mask) and lives on the lib's (44, 94) grid, which
is the research grid transposed (verified pure transpose, no flip).

GPAdapter is the classical IPP incumbent: two independent GaussianProcessRegressors
(Matern nu=2.5 + White), one per velocity component, fit per frame on the raw path
observations — mirroring the June GP baseline (`GP Baseline/gp_infer.py`, removed 2026-11-30). It returns cell-wise posterior
(mu, sigma), from which the harness draws cell-independent Gaussian samples so the
GP competes on the SAME per-cell uncertainty metrics (CRPS/coverage/spread) as the
generative models. (Cell-independent draws are exact for per-cell metrics; they
carry no spatial correlation, which is itself a talking point for the paper.)
"""
import os
import sys

import numpy as np
import torch

EPS = 1e-8


# --------------------------------------------------------------------------- #
# V-CNN (DDPMLibrary vendored)
# --------------------------------------------------------------------------- #
class VCNNAdapter:
    """predict(field_norm, path_mask) -> (2, 94, 44) normalized prediction."""

    def __init__(self, weights_path, vcnn_module_dir, data_std, device="cpu"):
        # Import the lib's vcnn.py directly from a copied file (no pip install
        # needed on the server; keeps the vendored code identical to the lib).
        sys.path.insert(0, vcnn_module_dir)
        from vcnn import VoronoiCNN, build_voronoi_input  # noqa: E402
        self._build_input = build_voronoi_input
        ck = torch.load(weights_path, map_location="cpu", weights_only=False)
        self.net = VoronoiCNN(**ck["model_config"]).to(device).eval()
        self.net.load_state_dict(ck["model_state"])
        self.norm_mean = np.asarray(ck["norm_mean"], np.float32).reshape(2, 1, 1)
        self.norm_std = np.asarray(ck["norm_std"], np.float32).reshape(2, 1, 1)
        self.ocean_lib = np.asarray(ck["ocean_mask"], np.float32)   # (44, 94)
        self.data_std = float(data_std)
        self.device = device

    @torch.no_grad()
    def predict(self, field_norm, path_mask, ocean_research):
        """
        field_norm : (2, 94, 44) normalized RAW field (observation source)
        path_mask  : (94, 44) bool robot path
        ocean_research : (94, 44) bool ocean mask (research orientation)
        Returns (2, 94, 44) normalized prediction, land = 0.
        """
        # research (2, 94, 44) -> lib (2, 44, 94): pure spatial transpose
        vel_ms = (field_norm * self.data_std).transpose(0, 2, 1)     # m/s, lib grid
        obs_mask_lib = path_mask.T.astype(np.float32)                 # (44, 94)
        # sparse field: values only at observed cells (lib convention)
        sparse = vel_ms * obs_mask_lib[None]
        vel_n = ((sparse - self.norm_mean) / self.norm_std) * self.ocean_lib[None]
        vi = self._build_input(vel_n, obs_mask_lib, self.ocean_lib)
        x = torch.from_numpy(vi).unsqueeze(0).to(self.device)
        pred = self.net(x).squeeze(0).cpu().numpy()                   # (2, 44, 94)
        pred_ms = (pred * self.norm_std + self.norm_mean) * self.ocean_lib[None]
        out = pred_ms.transpose(0, 2, 1) / self.data_std              # back to research
        out[:, ~ocean_research] = 0.0
        return out.astype(np.float32)


# --------------------------------------------------------------------------- #
# GP (Matern 2.5 per component — the classical IPP incumbent)
# --------------------------------------------------------------------------- #
class GPAdapter:
    """predict(field_norm, path_mask) -> (mu (2,94,44), sigma (2,94,44)) normalized."""

    def __init__(self, n_restarts=1, seed=0):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
        self._GPR = GaussianProcessRegressor
        self._kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                        * Matern(length_scale=0.2, length_scale_bounds=(1e-2, 1e1), nu=2.5)
                        + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-8, 1e-1)))
        self.n_restarts = n_restarts
        self.seed = seed

    def predict(self, field_norm, path_mask, ocean_research):
        H, W = path_mask.shape
        yy, xx = np.where(path_mask & ocean_research)
        X_obs = np.stack([yy / (H - 1), xx / (W - 1)], axis=1)
        gy, gx = np.where(ocean_research)
        X_all = np.stack([gy / (H - 1), gx / (W - 1)], axis=1)
        mu = np.zeros((2, H, W), np.float32)
        sig = np.zeros((2, H, W), np.float32)
        for c in (0, 1):
            y = field_norm[c][yy, xx]
            gp = self._GPR(kernel=self._kernel, normalize_y=True,
                           n_restarts_optimizer=self.n_restarts,
                           random_state=self.seed)
            gp.fit(X_obs, y)
            m, s = gp.predict(X_all, return_std=True)
            mu[c][gy, gx] = m
            sig[c][gy, gx] = s
        return mu, sig

    @staticmethod
    def sample(mu, sig, n_draws, seed, ocean_research):
        """Cell-independent Gaussian posterior draws (exact for per-cell metrics)."""
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_draws):
            d = mu + sig * rng.standard_normal(mu.shape).astype(np.float32)
            d[:, ~ocean_research] = 0.0
            draws.append(d.astype(np.float32))
        return draws


# --------------------------------------------------------------------------- #
# SOM (McCammon et al. 2024) — codebook + partial best-matching-unit
# --------------------------------------------------------------------------- #
class SOMAdapter:
    """predict(field_norm, path_mask, ocean) -> (2, 94, 44) normalized prediction.

    Deterministic: the observed path cells select the best-matching codebook node
    over the OBSERVED cells only; that node's full field is returned. The codebook
    is trained on RAW fields, so (unlike the div-free model) it can carry divergent
    structure. Normalized units throughout (nodes were trained on the same data_std).
    """

    def __init__(self, codebook_path):
        z = np.load(codebook_path)
        self.nodes = z["nodes"].astype(np.float64)        # (n_nodes, 2, H, W)

    def predict(self, field_norm, path_mask, ocean_research):
        obs = path_mask & ocean_research                  # (H, W) observed cells
        if obs.sum() == 0:                                # degenerate: no obs
            return np.zeros_like(field_norm, dtype=np.float32)
        w_obs = self.nodes[:, :, obs]                     # (n_nodes, 2, n_obs)
        x_obs = field_norm[:, obs]                        # (2, n_obs)
        d = ((w_obs - x_obs[None]) ** 2).sum(axis=(1, 2)) # (n_nodes,)
        bmu = int(np.argmin(d))
        out = self.nodes[bmu].astype(np.float32).copy()
        out[:, ~ocean_research] = 0.0
        return out
