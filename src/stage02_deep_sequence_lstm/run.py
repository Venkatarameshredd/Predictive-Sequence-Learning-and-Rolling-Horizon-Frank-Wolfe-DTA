"""Executable audit for Stage 02 StackedTrafficLSTM."""

import torch
from .config import LSTMConfig
from .stacked_lstm import StackedTrafficLSTM


def main() -> None:
    cfg = LSTMConfig()
    model = StackedTrafficLSTM(cfg)
    x = torch.randn(4, cfg.lookback_steps, cfg.input_features)
    y = model(x)
    print(f"[Stage 02] Input shape: {tuple(x.shape)} -> Output shape: {tuple(y.shape)}")
    print(f"[Stage 02] Parameter audit: {model.parameter_audit()}")


if __name__ == "__main__":
    main()
