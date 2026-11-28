"""Configuration for Stage 03 Dynamic Graph Cost Optimization."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GraphRoutingConfig:
    """Optimal BPR and composite cost weights from Section 6 and Section 9."""

    alpha: float = 0.40  # Predicted flow utilization weight
    beta: float = 0.35   # Predicted occupancy weight
    gamma: float = 0.25  # Dynamic BPR delay ratio weight
    kappa1: float = 0.15
    kappa2: float = 4.0
    k_candidates: int = 5
