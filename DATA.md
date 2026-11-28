# 📊 EdgeTraffic-LSTM-DTA Benchmark Datasets & Data Organization

This repository includes the exact benchmark datasets evaluated in **Section 7 / Table 3** of the manuscript:

1. **Simulated Urban Telematics Grid** (`data/processed/urban_grid_7d/`)
2. **Caltrans PeMS04 & PeMS08** (`data/raw/pems04/`, `data/raw/pems08/`)

---

# 📚 Included Benchmarks

| Dataset | Location in Repo | Time Span / Granularity | Spatial Coverage / Samples | Flow Statistics | Split |
|---|---|---|---|---|---|
| **Simulated Urban Telematics Grid** | `data/processed/urban_grid_7d/urban_telematics_7d.{csv,npz}` | 7 Days (168 h) / 60-min | 10 Intersections / 1,680 | Mean 542.4, Max 1,180.0, Std 214.6 veh/h | 80:20 chronological |
| **Caltrans PeMS04** | `data/raw/pems04/{pems04.npz,distance.csv}` | 59 Days / 5-min | 307 Detectors / 16,992 | Mean 211.7 veh/5min, Max 919.0 | 80:20 chronological |
| **Caltrans PeMS08** | `data/raw/pems08/{pems08.npz,distance.csv}` | 62 Days / 5-min | 170 Detectors / 17,856 | Mean 230.7 veh/5min, Max 1,147.0 | 80:20 chronological |

---

# 🏗️ Directory Hierarchy

```text
data/
│
├── raw/
│   ├── pems04/
│   │   ├── pems04.npz                  # (16992, 307, 3): [flow, occupancy, speed]
│   │   └── distance.csv                # Road sensor graph edge distances
│   └── pems08/
│       ├── pems08.npz                  # (17856, 170, 3): [flow, occupancy, speed]
│       └── distance.csv                # Road sensor graph edge distances
│
└── processed/
    └── urban_grid_7d/
        ├── urban_telematics_7d.csv     # 1,680 rows (168 h × 10 intersections)
        └── urban_telematics_7d.npz     # (168, 10, 3): [flow, speed, occupancy]
```

---

# 🔄 Loading & Preprocessing Protocol (Stage 01)

```python
from src.stage01_telematic_preprocessing import load_pems_dataset

pems04, dist04 = load_pems_dataset("pems04", data_root="data/raw")
# pems04.shape -> (16992, 307, 3) reordered to [flow, speed, occupancy]
```

1. **Discrete Linear Kalman Anomaly Filtering:** Suppresses Gaussian measurement noise and short packet drops ($A = C = 1$, $Q$, $R$).
2. **Cubic Hermite Spline Imputation:** Reconstructs sensor outages exceeding $\Delta t > 3$ intervals.
3. **Adaptive Min-Max Scaling:** Normalizes heterogeneous feature scales into $[\xi_{\min}, \xi_{\max}] = [0, 1]$.
4. **Chronological Sequence Windowing:** Constructs sliding lookback tensors $\mathbf{X}_t \in \mathbb{R}^{24 \times 3}$ under an 80%/20% chronological train/test split.

---

# 📜 Dataset Provenance & Licensing Notice

- **MIT License Scope:** The repository's [MIT License](LICENSE) covers **only the source code and scripts** (`src/`, `tests/`) authored by the manuscript authors.
- **Caltrans PeMS04 / PeMS08 Provenance:** The `pems04.npz`, `pems08.npz`, and `distance.csv` files are the standard public Caltrans Performance Measurement System ([PeMS](https://pems.dot.ca.gov/)) benchmark archives as packaged in the open traffic-forecasting literature (e.g., ASTGCN), included here for full experimental reproducibility under their original public benchmark terms.
