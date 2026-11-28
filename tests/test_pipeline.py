"""Automated unit & integration tests across all 5 stages of EdgeTraffic-LSTM-DTA."""

import unittest
import numpy as np
import torch

from src.stage01_telematic_preprocessing import (
    AdaptiveMinMaxScaler,
    PreprocessingConfig,
    build_sequence_windows,
    generate_urban_telematics_grid,
    kalman_denoise_1d,
    load_pems_dataset,
    preprocess_telemetry_grid,
)
from src.stage02_deep_sequence_lstm import L2RegularizedMSELoss, LSTMConfig, StackedTrafficLSTM
from src.stage03_dynamic_graph_routing import (
    GraphRoutingConfig,
    bpr_latency,
    build_sample_road_network,
    composite_edge_cost,
    select_optimal_dynamic_route,
    update_graph_edge_costs,
)
from src.stage04_training_evaluation import (
    TrainingConfig,
    compute_regression_metrics,
    paired_t_test,
    predict_flows,
    train_stacked_lstm,
)
from src.stage05_ablation_edge_profiling import (
    build_ablation_model,
    evaluate_weight_sensitivity,
    profile_edge_inference,
)


class TestEdgeTrafficPipeline(unittest.TestCase):
    def test_stage01_kalman_imputation_and_windowing(self) -> None:
        cfg = PreprocessingConfig()
        raw = generate_urban_telematics_grid(cfg.num_intersections, cfg.total_hours, seed=cfg.seed)
        self.assertEqual(raw.shape, (168, 10, 3))

        # Inject a 5-step outage (> gap_threshold=3) and verify Kalman + Hermite recovery
        corrupted = raw[:, 0, 0].copy()
        corrupted[40:45] = np.nan
        cleaned = kalman_denoise_1d(corrupted, cfg.kalman_process_noise, cfg.kalman_measurement_noise, cfg.outage_gap_threshold)
        self.assertFalse(np.isnan(cleaned).any())

        denoised = preprocess_telemetry_grid(raw)
        scaler = AdaptiveMinMaxScaler(0.0, 1.0).fit(denoised[:134])
        normed = scaler.transform(denoised)
        x_tr, y_tr = build_sequence_windows(normed[:134], lookback=24, horizon=2)
        self.assertEqual(x_tr.shape[1:], (24, 3))
        self.assertEqual(y_tr.shape, (x_tr.shape[0], 1))

    def test_stage01_included_pems04_pems08_benchmarks(self) -> None:
        p04, d04 = load_pems_dataset("pems04", "data/raw")
        self.assertEqual(p04.shape, (16992, 307, 3))
        self.assertGreater(len(d04), 0)

        p08, d08 = load_pems_dataset("pems08", "data/raw")
        self.assertEqual(p08.shape, (17856, 170, 3))
        self.assertGreater(len(d08), 0)

    def test_stage02_stacked_lstm_shapes_and_loss(self) -> None:
        cfg = LSTMConfig()
        model = StackedTrafficLSTM(cfg)
        audit = model.parameter_audit()
        self.assertEqual(audit["lstm1"], 17664)
        self.assertEqual(audit["head"], 33)

        x = torch.randn(8, 24, 3)
        y = torch.randn(8, 1)
        out = model(x)
        self.assertEqual(tuple(out.shape), (8, 1))

        loss = L2RegularizedMSELoss(l2_lambda=1e-4)(out, y, model)
        loss.backward()
        self.assertIsNotNone(model.head.weight.grad)

    def test_stage03_bpr_and_acyclic_yen_pruning(self) -> None:
        tau_low = bpr_latency(500.0, 1000.0, 4.0)
        tau_high = bpr_latency(1000.0, 1000.0, 4.0)
        self.assertAlmostEqual(tau_low, 4.0 * (1.0 + 0.15 * (0.5 ** 4)), places=6)
        self.assertAlmostEqual(tau_high, 4.6, places=6)

        cost = composite_edge_cost(500.0, 0.35, 1000.0, 4.0, alpha=0.40, beta=0.35, gamma=0.25)
        self.assertGreater(cost, 0.25)

        g = build_sample_road_network()
        flows = {("V1", "V2"): 1080.0, ("V2", "V5"): 1180.0, ("V1", "V3"): 480.0, ("V3", "V5"): 520.0}
        occs = {("V1", "V2"): 0.90, ("V2", "V5"): 0.95, ("V1", "V3"): 0.35, ("V3", "V5"): 0.40}
        cfg = GraphRoutingConfig()
        update_graph_edge_costs(g, flows, occs, cfg)
        decision = select_optimal_dynamic_route(g, "V1", "V5", cfg)
        self.assertTrue(decision.is_acyclic)
        self.assertEqual(decision.optimal_path[0], "V1")
        self.assertEqual(decision.optimal_path[-1], "V5")

    def test_stage04_training_metrics_and_significance(self) -> None:
        raw = generate_urban_telematics_grid(num_intersections=4, total_hours=96, seed=7)
        scaler = AdaptiveMinMaxScaler().fit(raw[:76])
        normed = scaler.transform(raw)
        x_tr, y_tr = build_sequence_windows(normed[:76], lookback=24, horizon=1)
        x_te, y_te = build_sequence_windows(normed[52:], lookback=24, horizon=1)

        model, hist = train_stacked_lstm(x_tr, y_tr, LSTMConfig(), TrainingConfig(epochs=3, batch_size=16))
        self.assertEqual(len(hist["train_loss"]), 3)
        preds = predict_flows(model, x_te)
        metrics = compute_regression_metrics(
            scaler.inverse_transform_feature(y_te, 0),
            scaler.inverse_transform_feature(preds, 0),
        )
        self.assertGreaterEqual(metrics["mae"], 0.0)
        self.assertGreaterEqual(metrics["rmse"], metrics["mae"])

        sig = paired_t_test(np.full(30, 12.7), np.full(30, 14.2) + np.linspace(-0.3, 0.3, 30))
        self.assertLess(sig["p_value"], 0.001)

    def test_stage05_ablations_sensitivity_and_profiler(self) -> None:
        for var in ("full", "wo_dropout", "single_lstm"):
            m = build_ablation_model(var)
            prof = profile_edge_inference(m, warmup_runs=2, benchmark_runs=10)
            self.assertGreater(prof["throughput_inf_s"], 0.0)

        g = build_sample_road_network()
        flows = {("V1", "V2"): 900.0, ("V2", "V5"): 950.0, ("V1", "V3"): 500.0, ("V3", "V5"): 550.0}
        occs = {("V1", "V2"): 0.70, ("V2", "V5"): 0.75, ("V1", "V3"): 0.40, ("V3", "V5"): 0.42}
        surface = evaluate_weight_sensitivity(g, flows, occs, step=0.25)
        self.assertGreater(len(surface), 0)


if __name__ == "__main__":
    unittest.main()
