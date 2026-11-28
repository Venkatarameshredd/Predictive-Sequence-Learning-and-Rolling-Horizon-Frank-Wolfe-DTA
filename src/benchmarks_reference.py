"""Exact benchmark values reported in Tables 2-6 of the manuscript for reference comparison."""

TABLE2_ARCHITECTURE = [
    {"idx": 0, "layer": "Input Layer", "output": (24, 3), "params": 0},
    {"idx": 1, "layer": "LSTM Layer 1", "output": (24, 64), "params": 17664},
    {"idx": 2, "layer": "Dropout Layer", "output": (24, 64), "params": 0},
    {"idx": 3, "layer": "LSTM Layer 2", "output": (32,), "params": 12416},
    {"idx": 4, "layer": "Batch Norm", "output": (32,), "params": 128},
    {"idx": 5, "layer": "Dense Output", "output": (1,), "params": 33},
]
TABLE2_TOTAL_PARAMS = 30241

TABLE3_DATASETS = {
    "Simulated Urban Grid": {"steps": 168, "nodes": 10, "samples": 1680, "mean": 542.4, "max": 1180.0, "std": 214.6},
    "Caltrans PeMS04": {"steps": 16992, "nodes": 307, "mean": 224.8, "max": 782.0, "std": 112.4},
}

TABLE4_HORIZONS = {
    "Historical Average (HA)": {"15": (38.40, 54.12, 14.80), "30": (41.20, 58.60, 16.20), "60": (46.80, 65.40, 18.90), "train_min": None},
    "ARIMA(2,1,2)": {"15": (28.60, 41.80, 10.45), "30": (33.10, 47.90, 12.10), "60": (39.40, 55.20, 15.30), "train_min": 4.2},
    "SVR (RBF)": {"15": (22.10, 32.40, 8.10), "30": (26.50, 38.20, 9.75), "60": (31.80, 44.60, 11.80), "train_min": 12.8},
    "Standard GRU": {"15": (15.20, 22.80, 5.60), "30": (17.80, 26.10, 6.45), "60": (22.40, 32.10, 8.20), "train_min": 3.1},
    "CNN-LSTM": {"15": (14.10, 20.90, 5.15), "30": (16.20, 24.30, 5.90), "60": (20.10, 29.80, 7.40), "train_min": 3.8},
    "STGCN": {"15": (13.50, 19.80, 4.90), "30": (15.10, 22.40, 5.50), "60": (18.20, 27.10, 6.65), "train_min": 8.5},
    "Graph WaveNet": {"15": (12.90, 18.90, 4.65), "30": (14.20, 21.10, 5.15), "60": (16.80, 24.90, 6.10), "train_min": 11.2},
    "Aqib et al.": {"15": (13.80, 20.40, 5.05), "30": (15.80, 23.50, 5.75), "60": (19.40, 28.60, 7.10), "train_min": 6.4},
    "Proposed LSTM-Graph": {"15": (11.40, 16.80, 3.95), "30": (12.70, 18.34, 4.30), "60": (14.80, 21.60, 5.10), "train_min": 1.8},
}

TABLE5_ABLATIONS = {
    "Full Proposed Framework": (12.70, 18.34, 4.30, 14.2),
    "Variant A (w/o Dropout, p=0)": (16.45, 23.80, 5.65, 17.8),
    "Variant B (Single LSTM Layer)": (18.20, 26.50, 6.20, 19.4),
    "Variant C (w/o Normalization)": (24.10, 35.60, 8.40, 25.6),
    "Variant D (w/o Graph Routing)": (12.70, 18.34, 4.30, 28.9),
}

TABLE6_HARDWARE = {
    "Raspberry Pi 4B": {"class": "Embedded ARM", "latency_ms": 8.5, "ram_mb": 142, "throughput": 118},
    "NVIDIA Jetson Nano": {"class": "Edge AI GPU", "latency_ms": 4.2, "ram_mb": 280, "throughput": 238},
    "Intel NUC 11 (Core i7)": {"class": "Industrial Edge", "latency_ms": 1.8, "ram_mb": 210, "throughput": 555},
    "NVIDIA Tesla T4": {"class": "Cloud Server", "latency_ms": 0.4, "ram_mb": 512, "throughput": 2500},
}
