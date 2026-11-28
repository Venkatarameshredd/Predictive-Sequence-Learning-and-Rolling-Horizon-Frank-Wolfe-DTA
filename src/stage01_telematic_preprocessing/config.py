"""Configuration for Stage 01 telematic preprocessing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PreprocessingConfig:
    """Hyperparameters matching Sections 4.1 and 7 of the manuscript."""

    num_intersections: int = 10
    total_hours: int = 168  # 7 days at 60-min granularity
    lookback_window: int = 24  # T = 24 steps
    forecast_horizon: int = 2  # H in {1, 2, 4}
    train_ratio: float = 0.80
    kalman_process_noise: float = 1e-2  # Q
    kalman_measurement_noise: float = 2.5e-1  # R
    outage_gap_threshold: int = 3  # Delta t > 3 -> Hermite spline imputation
    scale_min: float = 0.0  # xi_min
    scale_max: float = 1.0  # xi_max
    seed: int = 42
