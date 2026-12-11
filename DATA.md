# Datasets & Simulation Specification

This repository evaluates the **Kalman-LSTM + Rolling-Horizon Frank-Wolfe DTA** pipeline primarily on a reproducible 14-day multi-sensor urban arterial grid simulation generated deterministically by `src/network_sim.py`, while retaining optional real-world Caltrans PeMS archives under `data/raw/`.

---

## 1. Simulated 14-Day Urban Arterial Grid (`src/network_sim.py`)

Generated deterministically via `generate_telemetry_dataset(n_days=14, steps_per_day=96, seed=42)`:

| Attribute | Specification |
|---|---|
| **Network Topology** | 16 junctions (4x4 signalized grid), 48 directed links, 12 cross-network OD pairs |
| **Link Hierarchy** | Inner CBD ring (`1,400 veh/h`, `50 km/h`, `0.90 km`), secondary arterials (`1,200 veh/h`, `55 km/h`, `1.15 km`), outer feeders (`1,000 veh/h`, `60 km/h`, `1.40 km`) |
| **Time Span & Resolution** | 14 days at $\Delta t = 15$-minute resolution (`1,344` steps x `48` links = **64,512 observations**) |
| **Demand & Perturbations** | Bimodal morning (`08:00–09:30`) and evening (`17:30–19:00`) surges, weekend scaling (`78%`), AR(1) fluctuations, Day 12 morning `+22%` demand surge, Day 12 afternoon `-40%` capacity incident on Links 18–19 |
| **Flow Statistics** | Mean flow `252.08 veh/h`, Max `2,103.70 veh/h`, Std `290.25 veh/h` |
| **Sensor Noise & Dropouts** | Gaussian flow noise ($\sigma_q = 16$) + `4.06%` missing telemetry rate (short dropouts & multi-step outages) |
| **Chronological Split** | Train: Days 1–9 (`864` steps) \| Validation: Days 10–11 (`192` steps) \| Test: Days 12–14 (`288` steps) |
| **Input Window & Targets** | Lookback $T = 12$ steps (3 hours), $d = 5$ channels $[\tilde{q}, \tilde{v}, \tilde{o}, \sin(\omega t), \cos(\omega t)]$ -> joint $(q, o)$ at 15-, 30-, and 60-min horizons |

---

## 2. Optional External Benchmark Archives (`data/raw/`)

Standard Caltrans Performance Measurement System (PeMS) archives are preserved under `data/raw/` for optional multi-sensor sequence loading via `src/pems_loader.py`:

| Archive | Location | Shape | Channels |
|---|---|---|---|
| **PeMS04** | `data/raw/pems04/pems04.npz`, `distance.csv` | `(16992, 307, 3)` | Reordered by `load_pems_dataset()` to `[flow, speed, occupancy]` |
| **PeMS08** | `data/raw/pems08/pems08.npz`, `distance.csv` | `(17856, 170, 3)` | Reordered by `load_pems_dataset()` to `[flow, speed, occupancy]` |

---

## 3. Experimental Outputs (`results/`)

Running `python src/run_experiments.py` reproduces [`results/results.json`](results/results.json) (committed in this repository) and writes full tensor traces (`results/arrays.npz`) consumed by `src/generate_figures.py` to render `paper/figures/fig1..fig9.jpg`.
