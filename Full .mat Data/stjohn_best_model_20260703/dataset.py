import pickle
import numpy as np
import torch
from torch.utils.data import Dataset


class OceanCurrentDataset(Dataset):
    """
    Loads ocean current vector fields from the pickle file.
    Each sample is a (2, H, W) float32 tensor — channels are u and v.
    Land pixels (originally NaN) are set to 0.
    The land_mask attribute is a (H, W) bool tensor: True = land.

    Optional normalization: pass data_mean and data_std (scalars computed
    from the training split's ocean cells) to normalize fields to unit std.
    Land cells are re-zeroed after normalization.
    """

    def __init__(
        self,
        pickle_path: str,
        split:       int   = 0,
        data_mean:   float | None = None,
        data_std:    float | None = None,
    ):
        """
        Args:
            pickle_path: path to data.pickle
            split:       0 = train, 1 = val, 2 = test
            data_mean:   subtract this before dividing by data_std (optional)
            data_std:    divide by this to reach unit variance (optional)
        """
        with open(pickle_path, "rb") as f:
            data = pickle.load(f)

        # Support legacy list-of-3 arrays or new dict payload
        if isinstance(data, dict):
            key = ("train", "val", "test")[split]
            arr = data[key]
            # Optional per-split times
            times = None
            if "times" in data and key in data["times"]:
                times = data["times"][key]
            start_indices = data.get("start_indices", None)
            self._start_index = start_indices.get(key, 0) if start_indices is not None else 0
        else:
            arr = data[split]
            times = None
            self._start_index = 0

        H, W, _, N = arr.shape

        # Rearrange to (N, 2, H, W)
        arr_t = np.transpose(arr, (3, 2, 0, 1)).astype(np.float32)

        # Land mask: True where NaN (same for all timesteps)
        self.land_mask = torch.from_numpy(np.isnan(arr[:, :, 0, 0]))  # (H, W)

        # Replace NaN with 0 so tensors are finite
        self.data = torch.from_numpy(np.nan_to_num(arr_t, nan=0.0))  # (N, 2, H, W)

        # Store per-sample time values if available
        self.times = None
        if isinstance(data, dict) and "times" in data:
            key = ("train", "val", "test")[split]
            self.times = np.asarray(data["times"][key])
            assert self.times.shape[0] == N

        # Optional normalization to unit std
        self.data_mean: float | None = data_mean
        self.data_std:  float | None = data_std
        if data_mean is not None and data_std is not None:
            self.data = (self.data - data_mean) / max(float(data_std), 1e-8)
            # Re-zero land cells (they were 0, now would be -mean/std)
            self.data[:, :, self.land_mask] = 0.0

    @staticmethod
    def compute_stats(pickle_path: str, split: int = 0) -> tuple[float, float]:
        """Return (mean, std) of ocean-cell values from the given split."""
        with open(pickle_path, "rb") as f:
            raw = pickle.load(f)
        arr        = raw[split]                        # (H, W, 2, N)
        ocean_mask = ~np.isnan(arr[:, :, 0, 0])       # (H, W)
        vals       = arr[ocean_mask, :, :].flatten()   # all ocean u/v values
        vals       = vals[~np.isnan(vals)].astype(np.float64)
        return float(vals.mean()), float(vals.std())

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        x = self.data[idx]
        # Compute time features. If per-sample times are available, use them; otherwise use index-based heuristics.
        if self.times is not None:
            tval = float(self.times[idx])
            try:
                if tval > 1e6:
                    import datetime
                    dt = datetime.datetime.utcfromtimestamp(int(tval))
                    hour = dt.hour
                    day_of_year = dt.timetuple().tm_yday
                    days_since_start = (dt - datetime.datetime.utcfromtimestamp(int(self.times[0]))).days
                else:
                    frac_day = tval - int(tval)
                    hour = int(frac_day * 24)
                    abs_idx = self._start_index + idx
                    day_of_year = (abs_idx // 24) % 365
                    days_since_start = abs_idx // 24
            except Exception:
                abs_idx = self._start_index + idx
                hour = abs_idx % 24
                day_of_year = (abs_idx // 24) % 365
                days_since_start = abs_idx // 24
        else:
            abs_idx = self._start_index + idx
            hour = abs_idx % 24
            day_of_year = (abs_idx // 24) % 365
            days_since_start = abs_idx // 24

        # Features: sin/cos hour, sin/cos day_of_year, normalized days_since_start
        hf = 2 * np.pi * (hour / 24.0)
        df = 2 * np.pi * (day_of_year / 365.0)
        max_days = max(1.0, (len(self.data) + self._start_index) / 24.0)
        ds = days_since_start / max_days

        feat = np.array([np.sin(hf), np.cos(hf), np.sin(df), np.cos(df), ds], dtype=np.float32)
        return x, torch.from_numpy(feat)
