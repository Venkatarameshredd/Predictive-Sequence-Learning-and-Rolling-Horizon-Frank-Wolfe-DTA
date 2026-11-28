"""Single-sample edge inference latency & memory footprint profiler (Batch Size = 1)."""

import time
from typing import Dict
import torch


def profile_edge_inference(
    model: torch.nn.Module,
    lookback_steps: int = 24,
    input_features: int = 3,
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
) -> Dict[str, float]:
    """Measure batch=1 CPU inference latency (ms), throughput (inf/s), and model parameter footprint (MB)."""
    model.eval()
    sample = torch.randn(1, lookback_steps, input_features)
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(sample)
        t0 = time.perf_counter()
        for _ in range(benchmark_runs):
            _ = model(sample)
        elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / benchmark_runs) * 1000.0
    throughput = benchmark_runs / elapsed if elapsed > 0.0 else float("inf")
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "latency_ms": float(latency_ms),
        "throughput_inf_s": float(throughput),
        "model_weights_kb": float((param_bytes + buffer_bytes) / 1024.0),
    }
