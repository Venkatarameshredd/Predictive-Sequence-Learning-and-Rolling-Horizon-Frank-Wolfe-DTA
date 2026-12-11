# A Hybrid Deep Sequence Learning and Rolling-Horizon Frank-Wolfe Optimization Framework for Real-Time Urban Traffic Management

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Complete, reproducible reference implementation, telemetry simulator, experimental outputs, and Springer Nature manuscript (`sn-article` format) for **A Hybrid Deep Sequence Learning and Rolling-Horizon Frank-Wolfe Optimization Framework for Real-Time Urban Traffic Management**.

---

## Architecture Overview

The framework tightly couples multi-sensor telematics filtering, multi-horizon sequence forecasting, and strictly convex path-based Dynamic Traffic Assignment (DTA) inside a rolling-horizon closed loop:

1. **Scalar Kalman Filtering & PCHIP Outage Imputation (`src/preprocessing.py`):** Denoises raw flow ($q$), speed ($v$), and occupancy ($o$) streams using a 1D linear Kalman filter ($A=C=1$), skips measurement updates on short dropouts ($\le 3$ steps), imputes extended outages ($> 3$ steps) via Piecewise Cubic Hermite Interpolating Polynomial (PCHIP), and applies train-fitted per-link Min-Max normalization.
2. **Compact Residual Stacked LSTM Forecaster (`src/models.py`):** Processes sliding windows ($T=12$ steps = 3 hours, $d=5$ features: $[\tilde{q}, \tilde{v}, \tilde{o}, \sin(\omega t), \cos(\omega t)]$) through **17,814 trainable parameters** (`LSTM(5 -> 48)` = 10,560 -> `Dropout(0.15)` -> `LSTM(48 -> 24)` = 7,104 -> `Linear(24 -> 6)` + persistence skip = 150) to jointly predict flow and occupancy across **15-, 30-, and 60-minute** horizons.
3. **Rolling-Horizon Simplicial Frank-Wolfe DTA (`src/routing_dta.py`):** Evaluates exact marginal costs over Bureau of Public Roads (BPR) link latencies, quadratic capacity-balance penalties ($\mu=2.0$), and predicted occupancy weights ($\beta=0.10$), solving a coupled path-based Frank-Wolfe (Simplicial Decomposition with 18-step golden-section line search over $K=5$ Yen loop-free paths per OD pair) with verified monotonicity, $\mathcal{O}(1/m)$ suboptimality convergence, and Lipschitz forecast-perturbation bounds.

---

## Repository Structure

```text
Predictive-Sequence-Learning-and-Rolling-Horizon-Frank-Wolfe-DTA/
├── paper/                              # Updated Springer Nature sn-article manuscript & 9 figures
│   ├── sn-article.tex                  # Main manuscript (anonymous submission format)
│   ├── sn-article.pdf                  # Compiled 16-page Springer Nature PDF
│   ├── sn-jnl.cls                      # Springer Nature LaTeX document class
│   ├── sn-mathphys-num.bst             # Bibliography style
│   ├── references.bib                  # BibTeX bibliography (25 references)
│   └── figures/                        # Publication-grade 300-DPI figures (fig1..fig9.jpg)
├── src/                                # Core simulation, forecasting, DTA, & plotting modules
│   ├── network_sim.py                  # 16-node, 48-link urban arterial grid & 14-day telemetry
│   ├── preprocessing.py                # Scalar Kalman filter + PCHIP outage imputation
│   ├── models.py                       # ProposedStackedLSTM (17,814 params) & neural baselines
│   ├── routing_dta.py                  # Coupled Frank-Wolfe RH-DTA & closed-loop evaluator
│   ├── run_experiments.py              # End-to-end training, DTA evaluation, ablations & profiling
│   ├── generate_figures.py             # Generates figures/fig1..fig9.jpg from results/
│   └── pems_loader.py                  # Optional Caltrans PeMS04 / PeMS08 benchmark archive loader
├── results/
│   └── results.json                    # Verified benchmark metrics, ablations, & CPU profiling
├── data/
│   └── raw/                            # Optional Caltrans PeMS04 & PeMS08 archives (see DATA.md)
├── tests/
│   └── test_pipeline.py                # Unit tests for topology, Kalman/PCHIP, models, & FW DTA
├── DATA.md                             # Dataset & simulation protocol specification
├── requirements.txt                    # Python package dependencies
└── LICENSE                             # MIT License
```

---

## Key Verified Results

All numbers below are recorded directly in [`results/results.json`](results/results.json) and match Tables 2–7 of [`paper/sn-article.tex`](paper/sn-article.tex) on the chronological test split (Days 12–14, 16-node / 48-link urban arterial grid).

### Multi-Horizon Flow Forecasting (Test Split: Days 12–14)

| Model | Params | 15m MAE | 30m MAE | 30m RMSE | 30m MAPE | 30m $R^2$ | 60m MAE | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical Average (HA) | --- | 35.54 | 35.57 | 56.24 | 16.67% | 0.9575 | 35.61 | 0.002 s |
| AR-Ridge | 366 | 22.81 | 33.58 | 52.23 | 17.19% | 0.9634 | 56.33 | 0.01 s |
| SVR (RBF) | --- | 14.94 | 17.86 | 28.61 | 9.62% | 0.9890 | 21.90 | 30.55 s |
| Standard GRU | 8,214 | 20.07 | 26.63 | 41.72 | 13.88% | 0.9766 | 39.82 | 7.99 s |
| CNN-LSTM | 9,158 | 20.55 | 23.60 | 37.64 | 13.01% | 0.9810 | 28.72 | 6.48 s |
| STGCN-lite | 6,510 | 28.72 | 29.97 | 49.85 | 15.60% | 0.9666 | 50.38 | 6.41 s |
| **Kalman-LSTM (Proposed)** | **17,814** | **16.93** | **20.79** | **32.31** | **11.17%** | **0.9860** | **28.60** | **12.69 s** |

### Closed-Loop Dynamic Traffic Assignment ($\eta = 70\%$ Adoption, $\mu = 2.0, \beta = 0.10$)

| Routing Policy | Avg Delay (min) | Avg TT (min) | Total Delay (veh-h) | Peak V/C | V/C Std | Solve Time |
|---|---:|---:|---:|---:|---:|---:|
| Unguided Logit-SUE | 0.1667 | 5.740 | 1,949.6 | 1.536 | 0.126 | --- |
| Static Shortest Path | 0.3303 | 5.832 | 3,863.5 | 1.703 | 0.167 | --- |
| Myopic Greedy SP | 0.4337 | 5.935 | 5,072.4 | 2.143 | 0.159 | --- |
| Reactive Frank-Wolfe | 0.1317 | 5.647 | 1,540.8 | 1.503 | 0.130 | 17.34 ms |
| **Predictive FW (Proposed)** | **0.1312** | **5.647** | **1,534.6** | **1.515** | **0.128** | **17.36 ms** |
| Oracle FW (Upper Bound) | 0.1303 | 5.646 | 1,524.5 | 1.510 | 0.126 | 17.70 ms |

### CPU Latency Profiling (8-Core AMD64 CPU, 2 Threads)

- **Kalman-LSTM Inference (batch=1 link):** 0.69 ms mean (1.19 ms p95)
- **Kalman-LSTM Inference (full 48-link step):** 1.53–2.02 ms mean (2.64 ms p95)
- **Rolling-Horizon Frank-Wolfe Solve:** 17.36 ms mean -> **19.38 ms combined loop**, within a 50 ms real-time municipal actuation budget.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests (topology, Kalman/PCHIP, models, Frank-Wolfe convergence, results check)
python -m unittest discover -s tests -v

# 3. Re-run the full end-to-end experiment pipeline (writes results/results.json & results/arrays.npz)
python src/run_experiments.py

# 4. Regenerate publication figures in paper/figures/ (after running experiments)
python src/generate_figures.py
```

---

## License

Released under the [MIT License](LICENSE).
