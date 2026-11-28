"""Executable audit for Stage 01 telematic preprocessing."""

from .config import PreprocessingConfig
from .scaler import AdaptiveMinMaxScaler, build_sequence_windows
from .urban_grid_generator import generate_urban_telematics_grid, preprocess_telemetry_grid


def main() -> None:
    cfg = PreprocessingConfig()
    raw = generate_urban_telematics_grid(cfg.num_intersections, cfg.total_hours, seed=cfg.seed)
    denoised = preprocess_telemetry_grid(
        raw,
        process_noise=cfg.kalman_process_noise,
        measurement_noise=cfg.kalman_measurement_noise,
        gap_threshold=cfg.outage_gap_threshold,
    )
    split_idx = int(cfg.total_hours * cfg.train_ratio)
    scaler = AdaptiveMinMaxScaler(cfg.scale_min, cfg.scale_max).fit(denoised[:split_idx])
    normed = scaler.transform(denoised)
    x_tr, y_tr = build_sequence_windows(normed[:split_idx], cfg.lookback_window, cfg.forecast_horizon)
    x_te, y_te = build_sequence_windows(normed[split_idx - cfg.lookback_window :], cfg.lookback_window, cfg.forecast_horizon)
    print(f"[Stage 01] Raw grid shape: {raw.shape} | Flow mean={raw[..., 0].mean():.1f}, max={raw[..., 0].max():.1f}")
    print(f"[Stage 01] Train windows: X={x_tr.shape}, y={y_tr.shape} | Test windows: X={x_te.shape}, y={y_te.shape}")


if __name__ == "__main__":
    main()
