"""Configuration for Stage 04 Training and Evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 45
    batch_size: int = 32
    learning_rate: float = 2e-3
    l2_lambda: float = 1e-5
    seed: int = 42
