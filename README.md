# 🚦 EdgeTraffic-LSTM-DTA
# Hybrid Deep Sequence Learning and Dynamic Graph Cost-Optimization for Real-Time Edge Traffic Management

<p align="center">
<img src="https://img.shields.io/badge/Intelligent%20Transport-Smart%20Cities-blue?style=for-the-badge">
<img src="https://img.shields.io/badge/Sequence%20Model-Stacked%20LSTM-red?style=for-the-badge">
<img src="https://img.shields.io/badge/Dynamic%20Routing-BPR%20%2B%20Yen%20KSP-green?style=for-the-badge">
<img src="https://img.shields.io/badge/PyTorch-2.x-orange?style=for-the-badge">
<img src="https://img.shields.io/badge/Edge%20Latency-%3C10ms-teal?style=for-the-badge">
</p>

<p align="center">
<b>
Official code and manuscript repository for <i>"A Hybrid Deep Sequence Learning and Dynamic Graph Cost-Optimization Framework for Real-Time Traffic Management in Edge-Enabled Smart Cities"</i>
</b>
</p>

---

# 🌟 Overview

**EdgeTraffic-LSTM-DTA** is an end-to-end, edge-enabled cyber-physical framework that couples regularized deep sequence forecasting with closed-loop dynamic graph path optimization for metropolitan roadway networks.

The framework resolves four bottlenecks in real-time Intelligent Transportation Systems (ITS) — non-linear incident shockwaves, predictive-operational disconnect, roadside unit (RSU) latency constraints, and dynamic Braess paradox — through four coordinated modules:

- **Telematic Denoising & Adaptive Scaling:** Applies a discrete linear Kalman filter ($A=C=1$) with cubic Hermite spline outage imputation ($\Delta t > 3$) and adaptive Min-Max normalization to $[0, 1]$ over multi-sensor flow, speed, and occupancy streams $(q_t, v_t, o_t)$.
- **Compact Regularized Stacked LSTM:** A lightweight two-layer LSTM (`64 -> Dropout(p=0.20) -> 32 -> BatchNorm -> Linear`) with **30,241 parameters** (`17,664 + 12,416 + 128 + 33`) trained under $\ell_2$-regularized MSE loss ($\lambda = 10^{-4}$), capturing multi-horizon dynamics without GPU cluster overhead.
- **BPR-Penalized Dynamic Graph Optimization:** Converts multi-horizon forecasts into composite directed edge costs $Cost(e_{ij}, t)$ combining predicted volume utilization, occupancy, and quartic Bureau of Public Roads (BPR) latency ($\kappa_1=0.15, \kappa_2=4.0$), driving capacity-constrained Yen's $K$-shortest path selection.
- **Theoretical Guarantees & Edge Profiling:** Formally guarantees strictly simple (acyclic) routes (Proposition 1) and bounded System Optimum sub-optimality (Theorem 2), while achieving sub-10 ms single-sample inference latency on embedded edge hardware.

```text
Multi-Sensor IoT Telemetry (Flow q_t, Speed v_t, Occupancy o_t)
        │
        ▼
Stage 01: Kalman Filter + Hermite Imputation + Adaptive Min-Max [0,1]
        │  Lookback Tensor X_t ∈ R^(24 × 3)
        ▼
Stage 02: Stacked LSTM (64 units -> Spatial-Temporal Dropout p=0.20 -> 32 units -> BN -> Linear)
        │  Multi-Horizon Forecasts Ŷ_(t+1:t+H)
        ▼
Stage 03: BPR Latency τ_ij(t) & Composite Cost Cost(e_ij, t) -> Yen's K-Shortest Path Pruning
        │  Optimal Loop-Free Route P* ⊆ E (f_e ≤ C_e)
        ▼
Stage 04/05: Multi-Horizon Evaluation, Paired t-Tests, Ablations (A–D) & Edge Latency Profiling
```

---

# 🏗️ Repository Architecture

```text
EdgeTraffic-LSTM-DTA/
│
├── README.md
├── DATA.md
├── LICENSE
├── requirements.txt
├── paper/                                      # Springer Nature manuscript LaTeX source & figures
│   ├── main.tex
│   ├── sn-jnl.cls
│   ├── sn-mathphys.bst
│   └── figures/
│
├── data/                                       # Included paper benchmark datasets
│   ├── raw/pems04/                             # Caltrans PeMS04 (16992 x 307 x 3) + distance.csv
│   ├── raw/pems08/                             # Caltrans PeMS08 (17856 x 170 x 3) + distance.csv
│   └── processed/urban_grid_7d/                # 7-day 10-intersection Urban Grid CSV & NPZ
│
├── src/
│   ├── stage01_telematic_preprocessing/        # 7-day urban grid simulator, Kalman filter, Hermite splines, scaler
│   ├── stage02_deep_sequence_lstm/             # Stacked LSTM (64->Dropout->32->BN->Linear), L2-MSE loss
│   ├── stage03_dynamic_graph_routing/          # Directed graph G=(V,E,W), BPR impedance, Yen's K-shortest path pruning
│   ├── stage04_training_evaluation/            # BPTT Adam trainer, MAE/RMSE/MAPE/R^2 metrics, paired t-tests
│   └── stage05_ablation_edge_profiling/        # Ablation variants (A–D), (alpha,beta,gamma) grid, edge latency profiler
│
└── tests/
    └── test_pipeline.py                        # Automated unit & integration tests across all 5 stages
```

---

# 🔬 Pipeline Stages

## Stage 01 — Telematic Preprocessing (`src/stage01_telematic_preprocessing`)
- Generates the 7-day (168 h) 10-intersection **Simulated Urban Telematics Grid** with diurnal morning/evening surges (`urban_grid_generator.py`).
- Performs recursive discrete linear Kalman denoising (`kalman_filter.py`), cubic Hermite spline imputation for outages $\Delta t > 3$, and adaptive Min-Max scaling (`scaler.py`).

## Stage 02 — Deep Sequence Learning Engine (`src/stage02_deep_sequence_lstm`)
- Implements the two-layer stacked LSTM architecture (`stacked_lstm.py`): `Input(24, 3) -> LSTM(64, return_sequences=True) -> Dropout(0.20) -> LSTM(32) -> BatchNorm(momentum=0.99, eps=1e-3) -> Linear(1)`.
- Trains with $\ell_2$-regularized MSE loss (`losses.py`, $\lambda = 10^{-4}$) and Adam ($\eta = 10^{-3}$, batch size 32).

## Stage 03 — Graph-Theoretic Dynamic Path Optimization (`src/stage03_dynamic_graph_routing`)
- Computes BPR non-linear latency $\tau_{ij}(t) = \tau_{ij}^0 [1 + 0.15 (\hat{q}_{ij}(t)/C_{ij})^4]$ and convex composite cost $Cost(e_{ij},t)$ with default optimum $(\alpha^*, \beta^*, \gamma^*) = (0.40, 0.35, 0.25)$ (`bpr_cost.py`).
- Runs Algorithm 1 (`yen_pruning.py`) via Yen's loop-free $K$-shortest path search with capacity filtering ($f_e \le C_e$), verifying acyclic path feasibility (Proposition 1).

## Stage 04 — Training & Empirical Evaluation (`src/stage04_training_evaluation`)
- Implements BPTT training (`trainer.py`), multi-horizon forecasting metrics (`metrics.py`: MAE, RMSE, MAPE, $R^2$), and two-tailed paired Student's $t$-tests (`statistical_tests.py`).

## Stage 05 — Ablation Study & Edge Profiling (`src/stage05_ablation_edge_profiling`)
- Evaluates stripped Variants A–D (`ablation_variants.py`: w/o Dropout, Single LSTM, w/o Normalization, w/o Graph Routing), weight sensitivity over $(\alpha, \beta)$ (`sensitivity.py`), and single-sample inference latency & memory footprint (`edge_profiler.py`).

---

# 📊 Reported Benchmark Summary (Manuscript Table 4)

| Model Architecture | 15-Min MAE | 15-Min RMSE | 30-Min MAE | 30-Min RMSE | 60-Min MAE | 60-Min RMSE | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical Average (HA) | 38.40 | 54.12 | 41.20 | 58.60 | 46.80 | 65.40 | — |
| ARIMA $(2,1,2)$ | 28.60 | 41.80 | 33.10 | 47.90 | 39.40 | 55.20 | 4.2 min |
| SVR (RBF) | 22.10 | 32.40 | 26.50 | 38.20 | 31.80 | 44.60 | 12.8 min |
| Standard GRU | 15.20 | 22.80 | 17.80 | 26.10 | 22.40 | 32.10 | 3.1 min |
| CNN-LSTM | 14.10 | 20.90 | 16.20 | 24.30 | 20.10 | 29.80 | 3.8 min |
| STGCN | 13.50 | 19.80 | 15.10 | 22.40 | 18.20 | 27.10 | 8.5 min |
| Graph WaveNet | 12.90 | 18.90 | 14.20 | 21.10 | 16.80 | 24.90 | 11.2 min |
| Aqib *et al.* | 13.80 | 20.40 | 15.80 | 23.50 | 19.40 | 28.60 | 6.4 min |
| **Proposed LSTM-Graph** | **11.40** | **16.80** | **12.70** | **18.34** | **14.80** | **21.60** | **1.8 min** |

---

# 📂 Installation

```bash
git clone https://github.com/Venkatarameshredd/EdgeTraffic-LSTM-DTA.git
cd EdgeTraffic-LSTM-DTA
conda create -n edgetraffic python=3.10 -y
conda activate edgetraffic
pip install -r requirements.txt
```

See [DATA.md](DATA.md) for benchmark dataset details and optional Caltrans PeMS placement.

---

# ▶️ Running the Pipeline

```bash
# Stage 01: Generate 7-day urban telemetry, Kalman filter & Min-Max windowing
python -m src.stage01_telematic_preprocessing.run

# Stage 02: Stacked LSTM architecture & parameter audit
python -m src.stage02_deep_sequence_lstm.run

# Stage 03: BPR dynamic edge costing & Yen's K-shortest path pruning
python -m src.stage03_dynamic_graph_routing.run

# Stage 04: End-to-end training & multi-horizon evaluation on simulated grid
python -m src.stage04_training_evaluation.run --epochs 30 --batch-size 32

# Stage 05: Ablations (Variants A–D), weight sensitivity & edge latency profiling
python -m src.stage05_ablation_edge_profiling.run

# Run full paper benchmark suite (Tables 2-6) on Urban Grid or PeMS04/PeMS08
python -m src.run_paper_experiments --dataset urban_grid --epochs 20
python -m src.run_paper_experiments --dataset pems04 --epochs 15 --max-sensors 20

# Run full unit & integration test suite
python -m unittest discover -s tests -v
```

---

# 📜 License, Dataset Ownership & Data Availability

- **Code License (MIT):** The [MIT License](LICENSE) in this repository applies **strictly to the source code and scripts** (`src/`, `tests/`), authored by the manuscript authors.
- **Included Benchmark Datasets:** Both the **Simulated Urban Telematics Grid** (`data/processed/urban_grid_7d/`) and the public **Caltrans PeMS04 / PeMS08** archives (`data/raw/pems04/`, `data/raw/pems08/`, sourced from the [Caltrans PeMS Data Clearinghouse](https://pems.dot.ca.gov/) / ASTGCN benchmark distribution) are included for full reproducibility under their respective public benchmark terms. See [DATA.md](DATA.md) for schemas and provenance.

---

# 📚 Citation

This repository accompanies a manuscript prepared for Springer Nature (**under peer review**). Citation and DOI details will be updated upon publication.
