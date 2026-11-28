"""Configuration for Stage 02 Deep Sequence Learning Engine."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LSTMConfig:
    """Hyperparameters matching Table 2 and Eq. (10) of the manuscript."""

    lookback_steps: int = 24
    input_features: int = 3
    hidden_layer1: int = 64
    hidden_layer2: int = 32
    dropout_rate: float = 0.20
    bn_momentum: float = 0.01  # PyTorch momentum = 1 - Keras momentum (0.99)
    bn_eps: float = 1e-3
    l2_weight_decay: float = 1e-4
    learning_rate: float = 1e-3
    batch_size: int = 32
