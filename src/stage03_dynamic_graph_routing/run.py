"""Executable audit for Stage 03 dynamic graph path optimization."""

from .config import GraphRoutingConfig
from .yen_pruning import build_sample_road_network, select_optimal_dynamic_route, update_graph_edge_costs


def main() -> None:
    cfg = GraphRoutingConfig()
    graph = build_sample_road_network()
    # Simulate peak saturation on arterial (V1, V2) -> (V2, V5)
    flows = {("V1", "V2"): 1040.0, ("V2", "V5"): 1150.0, ("V1", "V3"): 510.0, ("V3", "V5"): 560.0}
    occs = {("V1", "V2"): 0.88, ("V2", "V5"): 0.91, ("V1", "V3"): 0.36, ("V3", "V5"): 0.41}
    update_graph_edge_costs(graph, flows, occs, cfg)
    decision = select_optimal_dynamic_route(graph, "V1", "V5", cfg)
    print(f"[Stage 03] Optimal path: {' -> '.join(decision.optimal_path)} | Acyclic={decision.is_acyclic}")
    print(f"[Stage 03] Composite cost={decision.composite_cost:.4f} | Delay={decision.estimated_delay_min:.2f} min")


if __name__ == "__main__":
    main()
