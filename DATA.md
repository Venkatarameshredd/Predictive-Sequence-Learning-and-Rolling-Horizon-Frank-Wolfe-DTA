# 📊 EdgeTraffic-LSTM-DTA Benchmark Datasets & Data Organization

This document describes the simulated and empirical traffic telemetry benchmarks, directory structure, preprocessing protocol, and provenance evaluated in **EdgeTraffic-LSTM-DTA**.

---

# 📚 Supported Benchmarks

| Dataset | Source | Time Span / Granularity | Spatial Coverage / Samples | Mean / Max Flow | Split |
|---|---|---|---|---|---|
| **Simulated Urban Telematics Grid** | Synthetic diurnal generator (`src/stage01_telematic_preprocessing`) | 7 Days (168 h) / 60-min | 10 Intersections / 1,680 | 542.4 / 1,180.0 veh/h | 80:20 chronological |
| **Caltrans PeMS04** | Caltrans PeMS ([pems.dot.ca.gov](https://pems.dot.ca.gov/)) | 59 Days / 5-min | 307 Detectors / 16,992 | 224.8 / 782.0 veh/5min | 80:20 chronological |
| **Caltrans PeMS08** | Caltrans PeMS ([pems.dot.ca.gov](https://pems.dot.ca.gov/)) | 62 Days / 5-min | 170 Detectors / 17,856 | San Bernardino freeway corridor | 80:20 chronological |

---

# 🏗️ Expected Directory Hierarchy

Place optional external PeMS archives under `data/` (excluded from Git via `.gitignore`):

```text
data/
│
├── raw/
│   ├── pems04/
│   │   ├── pems04.npz
│   │   └── distance.csv
│   └── pems08/
│       ├── pems08.npz
│       └── distance.csv
│
└── processed/
    └── urban_grid_7d/
```

The **Simulated Urban Telematics Grid** can be generated deterministically without external downloads by running Stage 01 (`python -m src.stage01_telematic_preprocessing.run`).

---

# 🔄 Preprocessing Protocol (Stage 01)

Every multi-sensor telemetry channel $(q_t, v_t, o_t)$ passes through a deterministic pipeline prior to sequence windowing ($T = 24$):

1. **Discrete Linear Kalman Anomaly Filtering:** Suppresses Gaussian measurement noise and short packet drops ($A = C = 1$, process noise $Q$, measurement noise $R$).
2. **Cubic Hermite Spline Imputation:** Reconstructs sensor outages exceeding $\Delta t > 3$ intervals while preserving smooth first-order derivatives.
3. **Adaptive Min-Max Scaling:** Normalizes heterogeneous feature ranges (flow $[0, 1200]$ veh/h, speed, and lane occupancy $[0, 1]$) into $[\xi_{\min}, \xi_{\max}] = [0, 1]$ to avoid recurrent gate saturation.
4. **Chronological Sequence Windowing:** Constructs sliding lookback tensors $\mathbf{X}_t \in \mathbb{R}^{24 \times 3}$ and targets $\hat{y}_{t+h}$ for horizons $H \in \{1, 2, 4\}$ under a strict 80%/20% chronological train/test split.

---

# 📜 Dataset Provenance, Ownership & Licensing Clarity

> [!IMPORTANT]
> **Notice for Peer Reviewers & Editorial Checks:**
> - **No Proprietary Data Redistribution:** Raw Caltrans PeMS sensor archives are **not** stored or redistributed in this repository (`data/` is excluded via `.gitignore`).
> - **MIT License Scope:** The repository's [MIT License](LICENSE) covers **only the EdgeTraffic-LSTM-DTA source code and scripts** (`src/`, `tests/`), **not** third-party PeMS measurements.
> - **Third-Party Access:** Users wishing to evaluate on Caltrans PeMS04/PeMS08 should obtain them directly from the [Caltrans PeMS Data Clearinghouse](https://pems.dot.ca.gov/) under its original terms of use.
