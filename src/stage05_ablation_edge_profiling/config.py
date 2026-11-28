"""Configuration for Stage 05 Ablation Study and Edge Profiling."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AblationConfig:
    warmup_runs: int = 10
    benchmark_runs: int = 100
    grid_step: float = 0.05
