"""Dynamic graph construction and capacity-constrained Yen K-shortest path pruning (Algorithm 1)."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import networkx as nx

from .bpr_cost import bpr_latency, composite_edge_cost
from .config import GraphRoutingConfig


@dataclass
class RouteDecision:
    """Result returned by Algorithm 1 dynamic path optimization."""

    optimal_path: List[str]
    composite_cost: float
    estimated_delay_min: float
    candidate_count: int
    is_acyclic: bool


def build_sample_road_network() -> nx.DiGraph:
    """Build directed roadway graph G=(V, E) matching Fig. 3 (V1..V5) with link attributes."""
    g = nx.DiGraph()
    # (u, v, length_km, free_speed_kmh, capacity_veh_h)
    edges = [
        ("V1", "V2", 1.8, 55.0, 1100.0),
        ("V1", "V3", 2.2, 50.0, 950.0),
        ("V2", "V3", 1.4, 48.0, 900.0),
        ("V2", "V5", 3.6, 60.0, 1200.0),
        ("V3", "V4", 1.5, 45.0, 850.0),
        ("V3", "V5", 2.8, 52.0, 1000.0),
        ("V4", "V5", 1.6, 50.0, 950.0),
    ]
    for u, v, length_km, v_free, cap in edges:
        tau_0 = 60.0 * (length_km / v_free)  # minutes
        g.add_edge(u, v, length_km=length_km, v_free=v_free, capacity=cap, tau_0=tau_0, pred_flow=0.5 * cap, pred_occ=0.35)
    return g


def update_graph_edge_costs(
    graph: nx.DiGraph,
    predicted_flows: Dict[Tuple[str, str], float],
    predicted_occupancies: Dict[Tuple[str, str], float],
    cfg: GraphRoutingConfig | None = None,
) -> nx.DiGraph:
    """Weight every directed link e_ij with BPR latency and composite cost per Eqs. (11)-(12)."""
    cfg = cfg or GraphRoutingConfig()
    for u, v, data in graph.edges(data=True):
        q_hat = float(predicted_flows.get((u, v), data.get("pred_flow", 0.0)))
        o_hat = float(predicted_occupancies.get((u, v), data.get("pred_occ", 0.0)))
        cap = float(data["capacity"])
        tau_0 = float(data["tau_0"])
        data["pred_flow"] = q_hat
        data["pred_occ"] = o_hat
        data["tau_t"] = bpr_latency(q_hat, cap, tau_0, cfg.kappa1, cfg.kappa2)
        data["weight"] = composite_edge_cost(
            q_hat, o_hat, cap, tau_0,
            alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma,
            kappa1=cfg.kappa1, kappa2=cfg.kappa2,
        )
    return graph


def select_optimal_dynamic_route(
    graph: nx.DiGraph,
    origin: str,
    destination: str,
    cfg: GraphRoutingConfig | None = None,
) -> RouteDecision:
    """Execute Algorithm 1: Yen's K-shortest loop-free path search with capacity pruning."""
    cfg = cfg or GraphRoutingConfig()
    gen = nx.shortest_simple_paths(graph, source=origin, target=destination, weight="weight")
    candidates: List[List[str]] = []
    for path in gen:
        candidates.append(path)
        if len(candidates) >= cfg.k_candidates:
            break

    valid_paths: List[Tuple[List[str], float, float]] = []
    for path in candidates:
        edges = list(zip(path[:-1], path[1:]))
        is_valid = all(graph[u][v]["pred_flow"] <= graph[u][v]["capacity"] for u, v in edges)
        if is_valid:
            total_cost = sum(float(graph[u][v]["weight"]) for u, v in edges)
            total_delay = sum(float(graph[u][v]["tau_t"]) for u, v in edges)
            valid_paths.append((path, total_cost, total_delay))

    if not valid_paths:
        # Fallback to lowest composite cost simple path if all candidates exceed nominal capacity
        best_path = candidates[0]
        edges = list(zip(best_path[:-1], best_path[1:]))
        best_cost = sum(float(graph[u][v]["weight"]) for u, v in edges)
        best_delay = sum(float(graph[u][v]["tau_t"]) for u, v in edges)
    else:
        best_path, best_cost, best_delay = min(valid_paths, key=lambda item: item[1])

    is_acyclic = len(best_path) == len(set(best_path))
    return RouteDecision(
        optimal_path=best_path,
        composite_cost=best_cost,
        estimated_delay_min=best_delay,
        candidate_count=len(candidates),
        is_acyclic=is_acyclic,
    )
