"""Discrete linear Kalman anomaly filtering and cubic Hermite spline imputation."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline


def impute_outages_hermite(series: np.ndarray, gap_threshold: int = 3) -> np.ndarray:
    """Impute missing (NaN) telemetry runs exceeding `gap_threshold` via cubic Hermite splines.

    Short gaps (<= gap_threshold) are linearly bridged before Kalman smoothing.
    """
    arr = np.asarray(series, dtype=np.float64).copy()
    n = arr.shape[0]
    valid_mask = ~np.isnan(arr)
    if valid_mask.all():
        return arr
    if valid_mask.sum() < 2:
        fill = float(arr[valid_mask][0]) if valid_mask.any() else 0.0
        return np.full_like(arr, fill)

    idx_valid = np.flatnonzero(valid_mask)
    vals_valid = arr[idx_valid]
    dydx = np.gradient(vals_valid, idx_valid)
    hermite = CubicHermiteSpline(idx_valid, vals_valid, dydx, extrapolate=True)

    # Identify contiguous NaN runs
    i = 0
    while i < n:
        if np.isnan(arr[i]):
            j = i
            while j < n and np.isnan(arr[j]):
                j += 1
            run_len = j - i
            if run_len > gap_threshold:
                arr[i:j] = np.clip(hermite(np.arange(i, j)), 0.0, None)
            else:
                arr[i:j] = np.interp(np.arange(i, j), idx_valid, vals_valid)
            i = j
        else:
            i += 1
    return arr


def kalman_denoise_1d(
    observations: np.ndarray,
    process_noise: float = 1e-2,
    measurement_noise: float = 2.5e-1,
    gap_threshold: int = 3,
) -> np.ndarray:
    """Apply the 1D discrete linear Kalman filter (A = C = 1) per Eqs. (4)-(5)."""
    clean_obs = impute_outages_hermite(observations, gap_threshold=gap_threshold)
    n = clean_obs.shape[0]
    q_hat = np.empty(n, dtype=np.float64)
    p_cov = 1.0
    q_prev = float(clean_obs[0])

    for t in range(n):
        q_pred = q_prev
        p_pred = p_cov + process_noise
        gain = p_pred / (p_pred + measurement_noise)
        q_curr = q_pred + gain * (float(clean_obs[t]) - q_pred)
        p_cov = (1.0 - gain) * p_pred
        q_hat[t] = q_curr
        q_prev = q_curr

    return q_hat
