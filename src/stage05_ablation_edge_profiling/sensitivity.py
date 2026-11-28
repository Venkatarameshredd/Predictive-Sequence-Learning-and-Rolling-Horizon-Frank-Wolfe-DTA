"""Cost sensitivity profiling over convex weights (alpha, beta, gamma) per Section 9."""

from typing import Dict, List, Tuple
import networkx as nx

from src.stage03_dynamic_graph_routing import GraphRoutingConfig, select_optimal_dynamic_route, update_graph_edge_costs


def evaluate_weight_sensitivity(
    graph: nx.DiGraph,
    flows: Dict[Tuple[str, str], float],
    occupancies: Dict[Tuple[str, str], float],
    origin: str = "V1",
    destination: str = "V5",
    step: float = 0.10,
) -> List[Tuple[float, float, float, float]]:
    """Sweep simplex (alpha, beta, gamma = 1 - alpha - beta) and return (alpha, beta, gamma, delay_min)."""
    results: List[Tuple[float, float, float, float]] = []
    n_steps = int(round(1.0 / step))
    for i in range(1, n_steps):
        alpha = round(i * step, 4)
        for j in range(1, n_steps - i):
            beta = round(j * step, 4)
            gamma = round(1.0 - alpha - beta, 4)
            if gamma <= 0.0:
                continue
            cfg = GraphRoutingConfig(alpha=alpha, beta=beta, gamma=gamma)
            g_copy = graph.copy()
            update_graph_edge_costs(g_copy, flows, occupancies, cfg)
            dec = select_optimal_dynamic_route(g_copy, origin, destination, cfg)
            results.append((alpha, beta, gamma, dec.estimated_delay_min))
    return results
