"""Forecasting accuracy metrics (MAE, RMSE, MAPE, R^2) per Eqs. (14)-(15)."""

from typing import Dict
import numpy as np


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R^2."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    safe_denom = np.where(np.abs(yt) > 1e-6, np.abs(yt), 1.0)
    mape = float(100.0 * np.mean(np.abs(err) / safe_denom))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}
