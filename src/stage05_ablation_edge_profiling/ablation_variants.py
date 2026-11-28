"""Ablation architectures corresponding to Variants A-D in Section 9 and Table 5."""

import torch
import torch.nn as nn

from src.stage02_deep_sequence_lstm import LSTMConfig, StackedTrafficLSTM


class SingleLayerLSTM(nn.Module):
    """Variant B: Single-layer LSTM without second recurrent hierarchy."""

    def __init__(self, input_features: int = 3, hidden_size: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_features, hidden_size, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        return self.head(self.bn(h_n[-1]))


def build_ablation_model(variant: str) -> nn.Module:
    """Construct full model or stripped ablation variant ('full', 'wo_dropout', 'single_lstm')."""
    if variant == "full":
        return StackedTrafficLSTM(LSTMConfig(dropout_rate=0.20))
    if variant == "wo_dropout":
        return StackedTrafficLSTM(LSTMConfig(dropout_rate=0.0))
    if variant == "single_lstm":
        return SingleLayerLSTM(input_features=3, hidden_size=64)
    raise ValueError(f"Unknown ablation variant: {variant}")
