"""
preprocessing.py
Implements scalar discrete Kalman filtering with cubic Hermite spline
imputation for multi-step outages (> 3 intervals) and Min-Max normalization.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator


def kalman_and_impute_channel(obs_series, q_proc=25.0, r_meas=225.0):
    """
    Apply a 1D discrete linear Kalman filter (A=C=1) with outage handling:
    - Outages > 3 consecutive steps are imputed via PCHIP (cubic Hermite spline).
    - Short dropouts (<= 3 steps) skip the measurement update and propagate state.
    """
    T = len(obs_series)
    series = obs_series.copy()
    nan_mask = np.isnan(series)

    # Identify contiguous outage runs > 3 steps
    valid_idx = np.where(~nan_mask)[0]
    if len(valid_idx) >= 2:
        pchip = PchipInterpolator(valid_idx, series[valid_idx], extrapolate=True)
        i = 0
        while i < T:
            if nan_mask[i]:
                j = i
                while j < T and nan_mask[j]:
                    j += 1
                if (j - i) > 3:
                    series[i:j] = pchip(np.arange(i, j))
                i = j
            else:
                i += 1

    # Recursive Kalman filter
    out = np.zeros(T, dtype=np.float64)
    first_valid = valid_idx[0] if len(valid_idx) > 0 else 0
    x_est = float(series[first_valid]) if not np.isnan(series[first_valid]) else 0.0
    P = 1.0

    for t in range(T):
        # Predict
        x_pred = x_est
        P_pred = P + q_proc
        if np.isnan(series[t]):
            x_est = x_pred
            P = P_pred
        else:
            K = P_pred / (P_pred + r_meas)
            x_est = x_pred + K * (series[t] - x_pred)
            P = (1.0 - K) * P_pred
        out[t] = x_est

    return out


def preprocess_telemetry(q_obs, v_obs, o_obs):
    """Apply Kalman + Hermite preprocessing across all edges and channels."""
    T, E = q_obs.shape
    q_clean = np.zeros((T, E), dtype=np.float32)
    v_clean = np.zeros((T, E), dtype=np.float32)
    o_clean = np.zeros((T, E), dtype=np.float32)

    for e in range(E):
        q_clean[:, e] = kalman_and_impute_channel(q_obs[:, e], q_proc=600.0, r_meas=256.0)
        v_clean[:, e] = kalman_and_impute_channel(v_obs[:, e], q_proc=4.0, r_meas=2.25)
        o_clean[:, e] = kalman_and_impute_channel(o_obs[:, e], q_proc=0.001, r_meas=0.000144)

    q_clean = np.maximum(q_clean, 0.0)
    v_clean = np.clip(v_clean, 5.0, 80.0)
    o_clean = np.clip(o_clean, 0.005, 0.99)
    return q_clean, v_clean, o_clean
