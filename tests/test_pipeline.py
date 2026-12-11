"""Unit tests for the Kalman-LSTM + Rolling-Horizon Frank-Wolfe DTA framework."""

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from src.models import (
    CNNLSTMModel,
    ProposedStackedLSTM,
    SpatioTemporalGCN,
    StandardGRUModel,
    count_parameters,
)
from src.network_sim import (
    bpr_travel_time,
    build_urban_grid,
    generate_telemetry_dataset,
    get_od_pairs,
    precompute_k_paths,
)
from src.pems_loader import load_pems_dataset
from src.preprocessing import kalman_and_impute_channel, preprocess_telemetry
from src.routing_dta import (
    marginal_link_costs,
    solve_frank_wolfe_dta,
    solve_greedy_shortest_path,
    system_objective,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestHybridSequenceFrankWolfeDTA(unittest.TestCase):
    def test_urban_grid_topology_and_od_pairs(self):
        G = build_urban_grid()
        self.assertEqual(G.number_of_nodes(), 16)
        self.assertEqual(G.number_of_edges(), 48)
        caps = {data["capacity"] for _, _, data in G.edges(data=True)}
        self.assertEqual(caps, {1000.0, 1200.0, 1400.0})

        od_pairs = get_od_pairs()
        self.assertEqual(len(od_pairs), 12)
        path_dict = precompute_k_paths(G, od_pairs, K=5)
        self.assertEqual(len(path_dict), 12)
        for paths in path_dict.values():
            self.assertEqual(len(paths), 5)

    def test_telemetry_generator_and_kalman_pchip_preprocessing(self):
        data = generate_telemetry_dataset(n_days=2, steps_per_day=96, seed=42)
        self.assertEqual(data["q_true"].shape, (192, 48))
        self.assertEqual(data["q_obs"].shape, (192, 48))
        self.assertGreater(int(data["missing_mask"].sum()), 0)

        # Verify PCHIP + Kalman on explicit multi-step outage (> 3 steps) and short dropout (<= 3)
        series = np.linspace(100.0, 200.0, 40)
        series[8:10] = np.nan   # short 2-step dropout
        series[20:26] = np.nan  # extended 6-step outage
        filtered = kalman_and_impute_channel(series, q_proc=25.0, r_meas=25.0)
        self.assertEqual(filtered.shape, (40,))
        self.assertFalse(np.isnan(filtered).any())

        q_clean, v_clean, o_clean = preprocess_telemetry(
            data["q_obs"], data["v_obs"], data["o_obs"]
        )
        self.assertEqual(q_clean.shape, (192, 48))
        self.assertFalse(np.isnan(q_clean).any())
        self.assertFalse(np.isnan(v_clean).any())
        self.assertFalse(np.isnan(o_clean).any())
        self.assertTrue(np.all(q_clean >= 0.0))
        self.assertTrue(np.all((v_clean >= 5.0) & (v_clean <= 80.0)))
        self.assertTrue(np.all((o_clean >= 0.005) & (o_clean <= 0.99)))

    def test_model_parameter_counts_and_shapes(self):
        prop = ProposedStackedLSTM(input_dim=5, hidden1=48, hidden2=24, out_dim=6, dropout_p=0.15)
        self.assertEqual(count_parameters(prop), 17814)
        self.assertEqual(sum(p.numel() for p in prop.lstm1.parameters()), 10560)
        self.assertEqual(sum(p.numel() for p in prop.lstm2.parameters()), 7104)
        self.assertEqual(sum(p.numel() for p in prop.fc.parameters()), 150)

        gru = StandardGRUModel(input_dim=5, hidden=48, out_dim=6)
        self.assertEqual(count_parameters(gru), 8214)

        cnn_lstm = CNNLSTMModel(input_dim=5, channels=32, hidden=32, out_dim=6)
        self.assertEqual(count_parameters(cnn_lstm), 9158)

        A_hat = torch.eye(48, dtype=torch.float32)
        stgcn = SpatioTemporalGCN(A_hat, input_dim=5, gcn_dim=24, hidden=32, out_dim=6)
        self.assertEqual(count_parameters(stgcn), 6510)

        x = torch.randn(8, 12, 5)
        self.assertEqual(prop(x).shape, (8, 6))
        self.assertEqual(gru(x).shape, (8, 6))
        self.assertEqual(cnn_lstm(x).shape, (8, 6))
        self.assertEqual(stgcn(torch.randn(2, 12, 48, 5)).shape, (2, 48, 6))

        # Ablation variants preserve expected architectural toggles
        no_drop = ProposedStackedLSTM(use_dropout=False)
        single = ProposedStackedLSTM(single_layer=True)
        self.assertEqual(count_parameters(no_drop), 17814)
        self.assertLess(count_parameters(single), 17814)

    def test_frank_wolfe_dta_convergence_and_cost_positivity(self):
        G = build_urban_grid()
        od_pairs = get_od_pairs()
        path_dict = precompute_k_paths(G, od_pairs, K=5)
        n_edges = G.number_of_edges()

        t0 = np.array([G[u][v]["t0"] for u, v in sorted(G.edges(), key=lambda e: G[e[0]][e[1]]["eid"])])
        cap = np.array([G[u][v]["capacity"] for u, v in sorted(G.edges(), key=lambda e: G[e[0]][e[1]]["eid"])])
        for u, v, d in G.edges(data=True):
            t0[d["eid"]] = d["t0"]
            cap[d["eid"]] = d["capacity"]

        f_bg = np.full(n_edges, 120.0)
        occ_hat = np.full(n_edges, 0.20)
        guided_demands = np.full(len(od_pairs), 300.0)

        costs = marginal_link_costs(f_bg, t0, cap, occ_hat)
        self.assertTrue(np.all(costs >= t0))

        tt = bpr_travel_time(f_bg, t0, cap)
        self.assertTrue(np.all(tt >= t0))

        guided_f, path_splits, history, elapsed_ms = solve_frank_wolfe_dta(
            guided_demands, f_bg, occ_hat, path_dict, t0, cap, n_edges, max_iter=25, tol=1e-4
        )
        self.assertEqual(guided_f.shape, (n_edges,))
        self.assertEqual(len(path_splits), len(od_pairs))
        for split in path_splits:
            self.assertAlmostEqual(float(split.sum()), 1.0, places=6)
            self.assertTrue(np.all(split >= -1e-9))

        # Monotonic decrease in system objective Phi(f) across FW iterations
        phis = [row[1] for row in history]
        for a, b in zip(phis[:-1], phis[1:]):
            self.assertLessEqual(b, a + 1e-6)
        self.assertLess(history[-1][3], history[0][3])
        self.assertGreater(elapsed_ms, 0.0)

        # Single-path greedy sanity check
        greedy_f = solve_greedy_shortest_path(guided_demands, f_bg, occ_hat, path_dict, t0, cap, n_edges)
        phi_fw = system_objective(f_bg + guided_f, t0, cap, occ_hat)
        phi_greedy = system_objective(f_bg + greedy_f, t0, cap, occ_hat)
        self.assertLessEqual(phi_fw, phi_greedy)

    def test_verified_results_json_and_optional_pems(self):
        res_path = REPO_ROOT / "results" / "results.json"
        self.assertTrue(res_path.exists())
        results = json.loads(res_path.read_text(encoding="utf-8"))

        self.assertEqual(results["dataset"]["n_nodes"], 16)
        self.assertEqual(results["dataset"]["n_edges"], 48)
        self.assertEqual(results["dataset"]["n_days"], 14)
        self.assertEqual(results["dataset"]["total_samples"], 64512)
        self.assertEqual(results["layer_params"]["total"], 17814)
        self.assertLess(
            results["routing"]["predictive_fw"]["avg_delay_min"],
            results["routing"]["myopic_greedy"]["avg_delay_min"],
        )

        pems04 = REPO_ROOT / "data" / "raw" / "pems04" / "pems04.npz"
        if pems04.exists():
            arr, _ = load_pems_dataset("pems04", data_root=str(REPO_ROOT / "data" / "raw"))
            self.assertEqual(arr.shape, (16992, 307, 3))


if __name__ == "__main__":
    unittest.main()
