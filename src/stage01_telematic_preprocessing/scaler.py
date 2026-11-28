"""Adaptive Min-Max scaling and chronological sequence windowing."""

from typing import Tuple
import numpy as np


class AdaptiveMinMaxScaler:
    """Adaptive Min-Max normalizer mapping features into [xi_min, xi_max] per Eq. (6)."""

    def __init__(self, xi_min: float = 0.0, xi_max: float = 1.0) -> None:
        self.xi_min = xi_min
        self.xi_max = xi_max
        self.data_min_: np.ndarray | None = None
        self.data_max_: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> "AdaptiveMinMaxScaler":
        arr = np.asarray(data, dtype=np.float64)
        axes = tuple(range(arr.ndim - 1))
        self.data_min_ = arr.min(axis=axes)
        self.data_max_ = arr.max(axis=axes)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError("Scaler must be fitted before transform().")
        arr = np.asarray(data, dtype=np.float64)
        denom = np.where(self.data_max_ > self.data_min_, self.data_max_ - self.data_min_, 1.0)
        scaled = (arr - self.data_min_) / denom
        return scaled * (self.xi_max - self.xi_min) + self.xi_min

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        return self.fit(data).transform(data)

    def inverse_transform_feature(self, values: np.ndarray, feature_idx: int = 0) -> np.ndarray:
        if self.data_min_ is None or self.data_max_ is None:
            raise RuntimeError("Scaler must be fitted before inverse_transform_feature().")
        dmin = float(self.data_min_[feature_idx])
        dmax = float(self.data_max_[feature_idx])
        norm01 = (np.asarray(values, dtype=np.float64) - self.xi_min) / (self.xi_max - self.xi_min)
        return norm01 * (dmax - dmin) + dmin


def build_sequence_windows(
    telemetry: np.ndarray,
    lookback: int = 24,
    horizon: int = 1,
    target_feature_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice (T_steps, S, d) or (T_steps, d) telemetry into (X, y) supervised windows."""
    arr = np.asarray(telemetry, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    num_steps, num_sensors, num_features = arr.shape
    xs, ys = [], []
    max_start = num_steps - lookback - horizon + 1
    for s in range(num_sensors):
        for t in range(max_start):
            xs.append(arr[t : t + lookback, s, :])
            ys.append(arr[t + lookback + horizon - 1, s, target_feature_idx])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32).reshape(-1, 1)
