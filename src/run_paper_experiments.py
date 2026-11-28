"""Unified end-to-end experiment runner reproducing Tables 2-6 on the included datasets."""

import argparse
import os
import time
import numpy as np

from src.benchmarks_reference import TABLE2_TOTAL_PARAMS, TABLE3_DATASETS
from src.stage01_telematic_preprocessing import (
    AdaptiveMinMaxScaler,
    PreprocessingConfig,
    build_sequence_windows,
    generate_urban_telematics_grid,
    load_pems_dataset,
    preprocess_telemetry_grid,
)
from src.stage02_deep_sequence_lstm import LSTMConfig, StackedTrafficLSTM
from src.stage03_dynamic_graph_routing import evaluate_adoption_sweep
from src.stage04_training_evaluation import (
    TrainingConfig,
    build_all_baselines,
    compute_regression_metrics,
    paired_t_test,
    predict_flows,
    train_stacked_lstm,
)
from src.stage05_ablation_edge_profiling import profile_edge_inference, run_ablation_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end EdgeTraffic-LSTM-DTA experiments.")
    parser.add_argument("--dataset", choices=["urban_grid", "pems04", "pems08"], default="urban_grid")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--max-sensors", type=int, default=20, help="Detector subset cap for fast PeMS CPU runs.")
    args = parser.parse_args()

    print("=== 1. Architecture & Parameter Audit (Table 2) ===")
    lstm_cfg = LSTMConfig()
    probe = StackedTrafficLSTM(lstm_cfg)
    audit = probe.parameter_audit()
    for layer in probe.layer_summary():
        print(f"  Idx {layer['idx']} | {layer['layer']:14s} | output={str(layer['output']):10s} | params={layer['params']}")
    print(f"  Total Params = {audit['total_params']} (Manuscript Table 2 = {TABLE2_TOTAL_PARAMS})")

    print(f"\n=== 2. Dataset Loading & Preprocessing ({args.dataset}) ===")
    p_cfg = PreprocessingConfig()
    if args.dataset == "urban_grid":
        npz_file = os.path.join("data", "processed", "urban_grid_7d", "urban_telematics_7d.npz")
        raw = np.load(npz_file)["data"] if os.path.exists(npz_file) else generate_urban_telematics_grid()
        ref = TABLE3_DATASETS["Simulated Urban Grid"]
        print(f"  Shape={raw.shape} | Flow mean={raw[...,0].mean():.1f} (ref {ref['mean']}), max={raw[...,0].max():.1f} (ref {ref['max']}), std={raw[...,0].std():.1f} (ref {ref['std']})")
        horizons = (1, 2, 4)
    else:
        raw_full, dist_df = load_pems_dataset(args.dataset, "data/raw")
        raw = raw_full[: 2016, : args.max_sensors, :]  # 7-day slice on selected detectors for fast CPU run
        print(f"  Full PeMS shape={raw_full.shape}, edges={len(dist_df)} | Running slice={raw.shape}")
        horizons = (3, 6, 12)  # 15-, 30-, 60-min steps at 5-min granularity

    denoised = preprocess_telemetry_grid(raw, p_cfg.kalman_process_noise, p_cfg.kalman_measurement_noise, p_cfg.outage_gap_threshold)
    split_idx = int(raw.shape[0] * p_cfg.train_ratio)
    scaler = AdaptiveMinMaxScaler().fit(denoised[:split_idx])
    normed = scaler.transform(denoised)

    print("\n=== 3. Multi-Horizon Forecasting Comparison (Table 4) ===")
    proposed_errors_mid = None
    wavenet_errors_mid = None
    for h_idx, h in enumerate(horizons):
        x_tr, y_tr = build_sequence_windows(normed[:split_idx], p_cfg.lookback_window, h)
        x_te, y_te = build_sequence_windows(normed[split_idx - p_cfg.lookback_window :], p_cfg.lookback_window, h)
        y_true_veh = scaler.inverse_transform_feature(y_te, 0)

        print(f"\n  -- Horizon step H={h} --")
        baselines = build_all_baselines(epochs=max(5, args.epochs // 2), batch_size=32)
        for name, model in baselines.items():
            t0 = time.perf_counter()
            model.fit(x_tr, y_tr)
            preds_veh = scaler.inverse_transform_feature(model.predict(x_te), 0)
            m = compute_regression_metrics(y_true_veh, preds_veh)
            print(f"  {name:24s} | MAE={m['mae']:6.2f} | RMSE={m['rmse']:6.2f} | MAPE={m['mape']:5.2f}% | R2={m['r2']:6.4f} | {time.perf_counter()-t0:.1f}s")
            if h_idx == 1 and name == "Graph WaveNet":
                wavenet_errors_mid = np.abs(y_true_veh.ravel() - preds_veh.ravel())

        t0 = time.perf_counter()
        prop_model, _ = train_stacked_lstm(x_tr, y_tr, lstm_cfg, TrainingConfig(epochs=args.epochs, batch_size=32))
        prop_veh = scaler.inverse_transform_feature(predict_flows(prop_model, x_te), 0)
        pm = compute_regression_metrics(y_true_veh, prop_veh)
        print(f"  {'Proposed LSTM-Graph':24s} | MAE={pm['mae']:6.2f} | RMSE={pm['rmse']:6.2f} | MAPE={pm['mape']:5.2f}% | R2={pm['r2']:6.4f} | {time.perf_counter()-t0:.1f}s")
        if h_idx == 1:
            proposed_errors_mid = np.abs(y_true_veh.ravel() - prop_veh.ravel())

    if proposed_errors_mid is not None and wavenet_errors_mid is not None:
        sig = paired_t_test(proposed_errors_mid, wavenet_errors_mid)
        print(f"\n  Paired t-test (Proposed vs Graph WaveNet at mid horizon): t={sig['t_stat']:.3f}, p={sig['p_value']:.5f}")

    print("\n=== 4. Ablation Study Breakdown (Table 5) ===")
    ablation = run_ablation_suite(denoised, split_idx=split_idx, lookback=p_cfg.lookback_window, horizon=horizons[1], epochs=args.epochs)
    for var_name, vals in ablation.items():
        print(f"  {var_name:31s} | MAE={vals['mae']:6.2f} | RMSE={vals['rmse']:6.2f} | MAPE={vals['mape']:5.2f}% | Delay={vals['delay_min']:5.2f} min")

    print("\n=== 5. Closed-Loop Delay Reduction vs Adoption Rate (Fig. 8a) ===")
    for row in evaluate_adoption_sweep():
        print(f"  Adoption={int(row['adoption_rate']*100):3d}% | Avg Delay={row['avg_delay_min']:5.2f} min | Reduction={row['delay_reduction_pct']:5.1f}%")

    print("\n=== 6. Edge Inference Latency Profiling (Table 6, Batch Size = 1) ===")
    prof = profile_edge_inference(probe, warmup_runs=10, benchmark_runs=100)
    print(f"  Host CPU (Batch=1) | Latency={prof['latency_ms']:.3f} ms | Throughput={prof['throughput_inf_s']:.1f} inf/s | Weights={prof['model_weights_kb']:.1f} KB")


if __name__ == "__main__":
    main()
