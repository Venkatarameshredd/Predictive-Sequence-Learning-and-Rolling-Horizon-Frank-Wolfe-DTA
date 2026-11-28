"""Simulated 7-day multi-sensor Urban Telematics Grid benchmark generator."""

import numpy as np
from .kalman_filter import kalman_denoise_1d


def generate_urban_telematics_grid(
    num_intersections: int = 10,
    total_hours: int = 168,
    seed: int = 42,
    inject_noise: bool = True,
) -> np.ndarray:
    """Generate (total_hours, num_intersections, 3) telemetry: [flow (veh/h), speed (km/h), occupancy]."""
    rng = np.random.default_rng(seed)
    t = np.arange(total_hours, dtype=np.float64)
    hod = t % 24.0

    # Bimodal morning (08:30) and evening (18:00) diurnal profile
    morning = np.exp(-0.5 * ((hod - 8.5) / 2.1) ** 2)
    evening = np.exp(-0.5 * ((hod - 18.0) / 2.3) ** 2)
    weekend_factor = np.where((t // 24) >= 5, 0.82, 1.0)

    data = np.empty((total_hours, num_intersections, 3), dtype=np.float64)
    for s in range(num_intersections):
        station_scale = 0.85 + 0.04 * s
        base_flow = 230.0 + 780.0 * (0.65 * morning + 0.58 * evening) * weekend_factor * station_scale
        flow = np.clip(base_flow + (rng.normal(0.0, 22.0, total_hours) if inject_noise else 0.0), 60.0, 1180.0)

        occ = np.clip(flow / 1450.0 + (rng.normal(0.0, 0.015, total_hours) if inject_noise else 0.0), 0.04, 0.96)
        speed = np.clip(64.0 - 26.0 * occ + (rng.normal(0.0, 1.2, total_hours) if inject_noise else 0.0), 18.0, 68.0)

        data[:, s, 0] = flow
        data[:, s, 1] = speed
        data[:, s, 2] = occ

    return data


def preprocess_telemetry_grid(
    raw_data: np.ndarray,
    process_noise: float = 1e-2,
    measurement_noise: float = 2.5e-1,
    gap_threshold: int = 3,
) -> np.ndarray:
    """Apply Kalman anomaly filtering per intersection and feature channel."""
    t_steps, num_sensors, num_features = raw_data.shape
    denoised = np.empty_like(raw_data, dtype=np.float64)
    for s in range(num_sensors):
        for f in range(num_features):
            denoised[:, s, f] = kalman_denoise_1d(
                raw_data[:, s, f],
                process_noise=process_noise,
                measurement_noise=measurement_noise,
                gap_threshold=gap_threshold,
            )
    return denoised
