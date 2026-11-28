"""Executable audit for Stage 05 ablations, weight sensitivity, and edge profiling."""

from src.stage01_telematic_preprocessing import (
    PreprocessingConfig,
    generate_urban_telematics_grid,
    preprocess_telemetry_grid,
)
from src.stage03_dynamic_graph_routing import build_sample_road_network
from .ablation_variants import build_ablation_model, run_ablation_suite
from .config import AblationConfig
from .edge_profiler import profile_edge_inference
from .sensitivity import evaluate_weight_sensitivity


def main() -> None:
    cfg = AblationConfig()
    for name in ("full", "wo_dropout", "single_lstm"):
        m = build_ablation_model(name)
        prof = profile_edge_inference(m, warmup_runs=cfg.warmup_runs, benchmark_runs=cfg.benchmark_runs)
        print(f"[Stage 05] Variant={name:11s} | latency={prof['latency_ms']:.3f} ms | throughput={prof['throughput_inf_s']:.1f} inf/s")

    p_cfg = PreprocessingConfig()
    raw = generate_urban_telematics_grid(p_cfg.num_intersections, p_cfg.total_hours, seed=p_cfg.seed)
    denoised = preprocess_telemetry_grid(raw)
    ablation = run_ablation_suite(denoised, split_idx=int(p_cfg.total_hours * p_cfg.train_ratio), epochs=10)
    for k, v in ablation.items():
        print(f"[Stage 05] {k:31s} | MAE={v['mae']:.2f} | RMSE={v['rmse']:.2f} | MAPE={v['mape']:.2f}% | Delay={v['delay_min']:.2f} min")

    graph = build_sample_road_network()
    flows = {("V1", "V2"): 1040.0, ("V2", "V5"): 1150.0, ("V1", "V3"): 510.0, ("V3", "V5"): 560.0}
    occs = {("V1", "V2"): 0.88, ("V2", "V5"): 0.91, ("V1", "V3"): 0.36, ("V3", "V5"): 0.41}
    surface = evaluate_weight_sensitivity(graph, flows, occs, step=0.15)
    best = min(surface, key=lambda r: r[3])
    print(f"[Stage 05] Sensitivity grid points={len(surface)} | Best delay={best[3]:.2f} min at (alpha={best[0]}, beta={best[1]}, gamma={best[2]})")


if __name__ == "__main__":
    main()
