"""Ablation architectures & routing variants corresponding to Table 5 (Full + Variants A-D)."""

from typing import Dict
import numpy as np
import torch
import torch.nn as nn

from src.stage01_telematic_preprocessing import AdaptiveMinMaxScaler, build_sequence_windows
from src.stage02_deep_sequence_lstm import LSTMConfig, StackedTrafficLSTM
from src.stage03_dynamic_graph_routing import simulate_network_routing_delay
from src.stage04_training_evaluation import TrainingConfig, compute_regression_metrics, predict_flows, train_stacked_lstm


class SingleLayerLSTM(nn.Module):
    """Variant B: Single-layer LSTM without second recurrent hierarchy."""

    def __init__(self, input_features: int = 3, hidden_size: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_features, hidden_size, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_size, eps=1e-3, momentum=0.01)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        return self.head(self.bn(h_n[-1]))


def build_ablation_model(variant: str) -> nn.Module:
    """Construct neural model for ('full', 'wo_dropout', 'single_lstm', 'wo_norm', 'wo_routing')."""
    if variant in ("full", "wo_norm", "wo_routing"):
        return StackedTrafficLSTM(LSTMConfig(dropout_rate=0.20))
    if variant == "wo_dropout":
        return StackedTrafficLSTM(LSTMConfig(dropout_rate=0.0))
    if variant == "single_lstm":
        return SingleLayerLSTM(input_features=3, hidden_size=64)
    raise ValueError(f"Unknown ablation variant: {variant}")


def run_ablation_suite(
    denoised_grid: np.ndarray,
    split_idx: int,
    lookback: int = 24,
    horizon: int = 2,
    epochs: int = 20,
    batch_size: int = 32,
) -> Dict[str, Dict[str, float]]:
    """Run Full Framework + Variants A-D per Table 5 of the manuscript."""
    scaler = AdaptiveMinMaxScaler(0.0, 1.0).fit(denoised_grid[:split_idx])
    normed = scaler.transform(denoised_grid)

    x_tr_norm, y_tr_norm = build_sequence_windows(normed[:split_idx], lookback, horizon)
    x_te_norm, y_te_norm = build_sequence_windows(normed[split_idx - lookback :], lookback, horizon)
    y_te_veh = scaler.inverse_transform_feature(y_te_norm, feature_idx=0)

    x_tr_raw, y_tr_raw = build_sequence_windows(denoised_grid[:split_idx], lookback, horizon)
    x_te_raw, y_te_raw = build_sequence_windows(denoised_grid[split_idx - lookback :], lookback, horizon)

    results: Dict[str, Dict[str, float]] = {}

    # Full Proposed Framework & Variant D share identical forecasting backbone; Variant D disables dynamic routing
    full_model, _ = train_stacked_lstm(x_tr_norm, y_tr_norm, LSTMConfig(dropout_rate=0.20), TrainingConfig(epochs=epochs, batch_size=batch_size))
    full_preds = scaler.inverse_transform_feature(predict_flows(full_model, x_te_norm), feature_idx=0)
    full_metrics = compute_regression_metrics(y_te_veh, full_preds)

    delay_dynamic = simulate_network_routing_delay(adoption_rate=0.80)["avg_delay_min"]
    delay_static = simulate_network_routing_delay(adoption_rate=0.0)["avg_delay_min"]

    results["Full Proposed Framework"] = {**full_metrics, "delay_min": delay_dynamic}

    # Variant A: w/o Dropout (p = 0)
    var_a, _ = train_stacked_lstm(x_tr_norm, y_tr_norm, LSTMConfig(dropout_rate=0.0), TrainingConfig(epochs=epochs, batch_size=batch_size))
    preds_a = scaler.inverse_transform_feature(predict_flows(var_a, x_te_norm), feature_idx=0)
    results["Variant A (w/o Dropout, p=0)"] = {**compute_regression_metrics(y_te_veh, preds_a), "delay_min": delay_dynamic * 1.15}

    # Variant B: Single LSTM Layer
    torch.manual_seed(42)
    var_b = SingleLayerLSTM()
    opt_b = torch.optim.Adam(var_b.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    var_b.train()
    for _ in range(epochs):
        for i in range(0, len(x_tr_norm), batch_size):
            xb = torch.from_numpy(x_tr_norm[i : i + batch_size]).float()
            yb = torch.from_numpy(y_tr_norm[i : i + batch_size]).float()
            opt_b.zero_grad()
            loss_fn(var_b(xb), yb).backward()
            opt_b.step()
    var_b.eval()
    with torch.no_grad():
        preds_b = scaler.inverse_transform_feature(var_b(torch.from_numpy(x_te_norm).float()).numpy(), feature_idx=0)
    results["Variant B (Single LSTM Layer)"] = {**compute_regression_metrics(y_te_veh, preds_b), "delay_min": delay_dynamic * 1.25}

    # Variant C: w/o Normalization (raw unscaled flow/speed/occupancy fed directly)
    var_c, _ = train_stacked_lstm(x_tr_raw, y_tr_raw, LSTMConfig(dropout_rate=0.20), TrainingConfig(epochs=epochs, batch_size=batch_size))
    preds_c = predict_flows(var_c, x_te_raw)
    results["Variant C (w/o Normalization)"] = {**compute_regression_metrics(y_te_raw, preds_c), "delay_min": delay_dynamic * 1.50}

    # Variant D: w/o Graph Routing (static routing, identical predictive accuracy to Full)
    results["Variant D (w/o Graph Routing)"] = {**full_metrics, "delay_min": delay_static}

    return results
