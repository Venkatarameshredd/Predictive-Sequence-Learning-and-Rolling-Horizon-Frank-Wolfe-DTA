"""Bureau of Public Roads (BPR) latency and composite edge cost per Eqs. (11)-(12)."""

import math


def bpr_latency(
    predicted_flow: float,
    capacity: float,
    free_flow_time: float,
    kappa1: float = 0.15,
    kappa2: float = 4.0,
) -> float:
    """Compute non-linear BPR traversal duration tau_ij(t) per Eq. (12)."""
    if capacity <= 0.0:
        raise ValueError("Edge capacity must be strictly positive.")
    utilization = max(0.0, float(predicted_flow)) / float(capacity)
    return float(free_flow_time) * (1.0 + kappa1 * (utilization ** kappa2))


def composite_edge_cost(
    predicted_flow: float,
    predicted_occupancy: float,
    capacity: float,
    free_flow_time: float,
    alpha: float = 0.40,
    beta: float = 0.35,
    gamma: float = 0.25,
    kappa1: float = 0.15,
    kappa2: float = 4.0,
) -> float:
    """Compute composite dynamic edge cost Cost(e_ij, t) per Eq. (11)."""
    if not math.isclose(alpha + beta + gamma, 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(f"Convex weights must sum to 1.0, got {alpha + beta + gamma}.")
    if free_flow_time <= 0.0:
        raise ValueError("Free-flow travel time must be strictly positive.")

    util = max(0.0, float(predicted_flow)) / float(capacity)
    occ = max(0.0, float(predicted_occupancy))
    tau_t = bpr_latency(predicted_flow, capacity, free_flow_time, kappa1=kappa1, kappa2=kappa2)
    return alpha * util + beta * occ + gamma * (tau_t / free_flow_time)
