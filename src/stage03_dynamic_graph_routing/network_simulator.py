"""Closed-loop peak-hour routing simulator comparing static routing vs. dynamic BPR + Yen KSP."""

from typing import Dict, List
import networkx as nx
import numpy as np

from .bpr_cost import bpr_latency
from .config import GraphRoutingConfig
from .yen_pruning import build_sample_road_network, select_optimal_dynamic_route, update_graph_edge_costs


def simulate_network_routing_delay(
    adoption_rate: float = 1.0,
    total_demand_veh_h: float = 2800.0,
    batch_waves: int = 20,
    cfg: GraphRoutingConfig | None = None,
) -> Dict[str, float]:
    """Simulate closed-loop vehicle routing from V1 to V5 at smart-routing penetration `adoption_rate`.

    - Unrouted vehicles (1 - adoption_rate) follow the static free-flow shortest path (V1 -> V2 -> V5),
      matching Variant D (w/o Graph Routing) at adoption_rate = 0.0.
    - Smart-routed vehicles (adoption_rate) follow Algorithm 1 dynamically updated by BPR congestion.
    """
    cfg = cfg or GraphRoutingConfig()
    g = build_sample_road_network()
    for _, _, d in g.edges(data=True):
        d["sim_flow"] = 0.20 * d["capacity"]

    # Static free-flow shortest path (V1 -> V2 -> V5)
    static_path = nx.shortest_path(g, source="V1", target="V5", weight="tau_0")
    static_edges = list(zip(static_path[:-1], static_path[1:]))

    wave_veh = total_demand_veh_h / batch_waves
    trip_delays: List[float] = []

    for w in range(batch_waves):
        # Update live link costs based on current predicted congestion
        flows = {(u, v): float(d["sim_flow"]) for u, v, d in g.edges(data=True)}
        occs = {(u, v): min(0.98, float(d["sim_flow"]) / float(d["capacity"])) for u, v, d in g.edges(data=True)}
        update_graph_edge_costs(g, flows, occs, cfg)

        smart_decision = select_optimal_dynamic_route(g, "V1", "V5", cfg)
        smart_edges = list(zip(smart_decision.optimal_path[:-1], smart_decision.optimal_path[1:]))

        n_smart = adoption_rate
        n_static = 1.0 - adoption_rate

        # Accumulate incremental wave demand onto traversed links
        for u, v in static_edges:
            g[u][v]["sim_flow"] += wave_veh * n_static
        for u, v in smart_edges:
            g[u][v]["sim_flow"] += wave_veh * n_smart

        # Evaluate realized BPR travel times after wave assignment
        static_delay = sum(bpr_latency(g[u][v]["sim_flow"], g[u][v]["capacity"], g[u][v]["tau_0"], cfg.kappa1, cfg.kappa2) for u, v in static_edges)
        smart_delay = sum(bpr_latency(g[u][v]["sim_flow"], g[u][v]["capacity"], g[u][v]["tau_0"], cfg.kappa1, cfg.kappa2) for u, v in smart_edges)
        trip_delays.append(n_static * static_delay + n_smart * smart_delay)

    return {
        "adoption_rate": float(adoption_rate),
        "avg_delay_min": float(np.mean(trip_delays)),
        "final_delay_min": float(trip_delays[-1]),
    }


def evaluate_adoption_sweep(
    rates: tuple[float, ...] = (0.0, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0),
    total_demand_veh_h: float = 2800.0,
) -> List[Dict[str, float]]:
    """Measure average delay and percentage delay reduction across routing penetration rates."""
    baseline = simulate_network_routing_delay(0.0, total_demand_veh_h=total_demand_veh_h)["avg_delay_min"]
    rows: List[Dict[str, float]] = []
    for r in rates:
        res = simulate_network_routing_delay(r, total_demand_veh_h=total_demand_veh_h)
        reduction = ((baseline - res["avg_delay_min"]) / baseline) * 100.0 if baseline > 0 else 0.0
        res["delay_reduction_pct"] = float(reduction)
        rows.append(res)
    return rows
