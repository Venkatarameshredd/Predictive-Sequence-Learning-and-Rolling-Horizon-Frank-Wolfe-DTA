"""Executable end-to-end training & evaluation script for Stage 04."""

import argparse
from src.stage01_telematic_preprocessing import (
    AdaptiveMinMaxScaler,
    PreprocessingConfig,
    build_sequence_windows,
    generate_urban_telematics_grid,
    preprocess_telemetry_grid,
)
from src.stage02_deep_sequence_lstm import LSTMConfig
from .config import TrainingConfig
from .metrics import compute_regression_metrics
from .trainer import predict_flows, train_stacked_lstm


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate StackedTrafficLSTM.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    p_cfg = PreprocessingConfig()
    raw = generate_urban_telematics_grid(p_cfg.num_intersections, p_cfg.total_hours, seed=p_cfg.seed)
    denoised = preprocess_telemetry_grid(raw, p_cfg.kalman_process_noise, p_cfg.kalman_measurement_noise, p_cfg.outage_gap_threshold)
    split_idx = int(p_cfg.total_hours * p_cfg.train_ratio)
    scaler = AdaptiveMinMaxScaler().fit(denoised[:split_idx])
    normed = scaler.transform(denoised)

    x_tr, y_tr = build_sequence_windows(normed[:split_idx], p_cfg.lookback_window, p_cfg.forecast_horizon)
    x_te, y_te = build_sequence_windows(normed[split_idx - p_cfg.lookback_window :], p_cfg.lookback_window, p_cfg.forecast_horizon)

    t_cfg = TrainingConfig(epochs=args.epochs, batch_size=args.batch_size)
    model, hist = train_stacked_lstm(x_tr, y_tr, LSTMConfig(), t_cfg)
    y_pred_norm = predict_flows(model, x_te)

    y_true_veh = scaler.inverse_transform_feature(y_te, feature_idx=0)
    y_pred_veh = scaler.inverse_transform_feature(y_pred_norm, feature_idx=0)
    metrics = compute_regression_metrics(y_true_veh, y_pred_veh)
    print(f"[Stage 04] Final train loss: {hist['train_loss'][-1]:.6f}")
    print(f"[Stage 04] Test metrics (veh/h): {metrics}")


if __name__ == "__main__":
    main()
