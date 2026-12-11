"""
run_experiments.py
End-to-end reproducible experimental pipeline:
1. Generates 14-day 15-min urban arterial telemetry (1,344 steps x 48 directed links).
2. Runs Kalman + PCHIP spline preprocessing and train-fitted per-link Min-Max scaling.
3. Trains & benchmarks 7 forecasting models + 4 LSTM ablations on chronological split.
4. Runs closed-loop rolling-horizon Frank-Wolfe DTA vs. Static SP, Myopic Greedy,
   Reactive FW, and Oracle FW across penetration rates and (mu, beta) sensitivity grid.
5. Measures exact CPU inference/DTA latency and saves all outputs to results.json / arrays.npz.
"""
import json
import time
import tracemalloc
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

try:
    from .network_sim import generate_telemetry_dataset
    from .preprocessing import preprocess_telemetry
    from .models import (
        ProposedStackedLSTM,
        StandardGRUModel,
        CNNLSTMModel,
        SpatioTemporalGCN,
        count_parameters,
    )
    from .routing_dta import evaluate_closed_loop_routing, precompute_bg_flows
except ImportError:
    from network_sim import generate_telemetry_dataset
    from preprocessing import preprocess_telemetry
    from models import (
        ProposedStackedLSTM,
        StandardGRUModel,
        CNNLSTMModel,
        SpatioTemporalGCN,
        count_parameters,
    )
    from routing_dta import evaluate_closed_loop_routing, precompute_bg_flows

torch.set_num_threads(2)

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 2, 4]  # 15-min, 30-min, 60-min at 15-min intervals
LOOKBACK = 12         # 3-hour lookback window (12 x 15 min)


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true, y_pred):
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    # Active-link MAPE (y >= 50 veh/h) to prevent near-zero overnight division blowup
    active = y_true >= 50.0
    mape = float(np.mean(np.abs(err[active] / y_true[active])) * 100.0) if np.any(active) else 0.0
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def build_line_graph_adj(G):
    n_e = G.number_of_edges()
    edges_list = [None] * n_e
    for u, v, d in G.edges(data=True):
        edges_list[d["eid"]] = (u, v)

    A = np.eye(n_e, dtype=np.float32)
    for i, (u1, v1) in enumerate(edges_list):
        for j, (u2, v2) in enumerate(edges_list):
            if v1 == u2 or u1 == v2 or u1 == u2 or v1 == v2:
                A[i, j] = 1.0
    deg = np.sum(A, axis=1)
    d_inv_sqrt = np.power(deg, -0.5)
    A_hat = (d_inv_sqrt[:, None] * A) * d_inv_sqrt[None, :]
    return torch.tensor(A_hat, dtype=torch.float32)


def make_windows(q_norm, v_norm, o_norm, sin_t, cos_t, start_t, end_t, lookback=12, horizons=(1, 2, 4), stride=1):
    max_h = max(horizons)
    T_len = q_norm.shape[0]
    t_indices, X_list, Y_list = [], [], []
    feats = np.stack([q_norm, v_norm, o_norm, sin_t, cos_t], axis=-1)  # (T_len, E, 5)

    for t in range(max(start_t, lookback - 1), min(end_t, T_len - max_h), stride):
        x_win = feats[t - lookback + 1:t + 1]
        y_q = np.stack([q_norm[t + h] for h in horizons], axis=-1)
        y_o = np.stack([o_norm[t + h] for h in horizons], axis=-1)
        y_vec = np.concatenate([y_q, y_o], axis=-1)
        X_list.append(np.transpose(x_win, (1, 0, 2)))
        Y_list.append(y_vec)
        t_indices.append(t)

    return (
        np.array(X_list, dtype=np.float32),
        np.array(Y_list, dtype=np.float32),
        np.array(t_indices, dtype=np.int64),
    )


def train_torch_edge_model(model, X_tr, Y_tr, X_val, Y_val, epochs=22, batch_size=512, lr=4e-3, weight_decay=1e-5):
    N_tr, E, T, d = X_tr.shape
    N_val = X_val.shape[0]
    x_tr_f = torch.from_numpy(X_tr.reshape(N_tr * E, T, d))
    y_tr_f = torch.from_numpy(Y_tr.reshape(N_tr * E, -1))
    x_val_f = torch.from_numpy(X_val.reshape(N_val * E, T, d))
    y_val_f = torch.from_numpy(Y_val.reshape(N_val * E, -1))

    n_samples = x_tr_f.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []
    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            pred = model(x_tr_f[idx])
            loss = criterion(pred, y_tr_f[idx])
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(idx)
        sched.step()
        train_losses.append(ep_loss / n_samples)

        model.eval()
        with torch.no_grad():
            vloss = float(criterion(model(x_val_f), y_val_f).item())
        val_losses.append(vloss)
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    train_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return train_sec, train_losses, val_losses


def train_stgcn_model(model, X_tr, Y_tr, X_val, Y_val, epochs=22, batch_size=32, lr=4e-3, weight_decay=1e-5):
    x_tr_g = torch.from_numpy(np.transpose(X_tr, (0, 2, 1, 3)))
    y_tr_g = torch.from_numpy(Y_tr)
    x_val_g = torch.from_numpy(np.transpose(X_val, (0, 2, 1, 3)))
    y_val_g = torch.from_numpy(Y_val)

    n_samples = x_tr_g.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []
    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            pred = model(x_tr_g[idx])
            loss = criterion(pred, y_tr_g[idx])
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(idx)
        sched.step()
        train_losses.append(ep_loss / n_samples)

        model.eval()
        with torch.no_grad():
            vloss = float(criterion(model(x_val_g), y_val_g).item())
        val_losses.append(vloss)
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    train_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return train_sec, train_losses, val_losses


def main():
    set_seed(42)
    print("[1/5] Generating 14-day urban grid telemetry (1,344 x 48)...", flush=True)
    data = generate_telemetry_dataset(n_days=14, steps_per_day=96, seed=42)
    q_true, v_true, o_true = data["q_true"], data["v_true"], data["o_true"]
    q_obs, v_obs, o_obs = data["q_obs"], data["v_obs"], data["o_obs"]
    n_steps, n_edges = q_true.shape
    steps_per_day = data["steps_per_day"]

    tr_end = 9 * steps_per_day    # 864
    val_end = 11 * steps_per_day  # 1056

    print("[2/5] Running Kalman filter + PCHIP outage imputation...", flush=True)
    q_clean, v_clean, o_clean = preprocess_telemetry(q_obs, v_obs, o_obs)

    # Per-link Min-Max fitted strictly on training window [0:tr_end]
    q_min = q_clean[:tr_end].min(axis=0)
    q_max = q_clean[:tr_end].max(axis=0)
    q_rng = np.maximum(q_max - q_min, 10.0)

    v_min = v_clean[:tr_end].min(axis=0)
    v_max = v_clean[:tr_end].max(axis=0)
    v_rng = np.maximum(v_max - v_min, 1.0)

    o_min = o_clean[:tr_end].min(axis=0)
    o_max = o_clean[:tr_end].max(axis=0)
    o_rng = np.maximum(o_max - o_min, 0.05)

    def norm_q(x): return (x - q_min) / q_rng
    def denorm_q(xn): return xn * q_rng[None, :, None] + q_min[None, :, None]
    def norm_v(x): return (x - v_min) / v_rng
    def norm_o(x): return (x - o_min) / o_rng
    def denorm_o(xn): return xn * o_rng[None, :, None] + o_min[None, :, None]

    q_n, v_n, o_n = norm_q(q_clean), norm_v(v_clean), norm_o(o_clean)
    t_idx = np.arange(n_steps)
    ang = 2.0 * np.pi * (t_idx % steps_per_day) / float(steps_per_day)
    sin_t = np.broadcast_to(np.sin(ang)[:, None], q_n.shape).astype(np.float32)
    cos_t = np.broadcast_to(np.cos(ang)[:, None], q_n.shape).astype(np.float32)

    X_tr, Y_tr, t_tr = make_windows(q_n, v_n, o_n, sin_t, cos_t, 0, tr_end, LOOKBACK, HORIZONS, stride=6)
    X_val, Y_val, t_val = make_windows(q_n, v_n, o_n, sin_t, cos_t, tr_end, val_end, LOOKBACK, HORIZONS, stride=2)
    X_te, Y_te, t_te = make_windows(q_n, v_n, o_n, sin_t, cos_t, val_end, n_steps, LOOKBACK, HORIZONS, stride=1)
    print(f"    Windows -> Train: {X_tr.shape[0]} (x48={X_tr.shape[0]*48}), Val: {X_val.shape[0]}, Test: {X_te.shape[0]}", flush=True)

    Y_te_q_true = np.stack([q_true[t_te + h] for h in HORIZONS], axis=-1)
    Y_te_o_true = np.stack([o_true[t_te + h] for h in HORIZONS], axis=-1)

    results = {
        "dataset": {
            "n_nodes": data["G"].number_of_nodes(),
            "n_edges": n_edges,
            "n_days": 14,
            "steps_per_day": steps_per_day,
            "n_steps": n_steps,
            "total_samples": int(n_steps * n_edges),
            "train_steps": int(tr_end),
            "val_steps": int(val_end - tr_end),
            "test_steps": int(n_steps - val_end),
            "mean_flow": float(q_true.mean()),
            "max_flow": float(q_true.max()),
            "std_flow": float(q_true.std()),
            "missing_pct": float(data["missing_mask"].mean() * 100.0),
        },
        "models": {},
        "ablations": {},
        "routing": {},
        "penetration_sweep": [],
        "sensitivity": [],
        "profiling": {},
    }

    preds_q_test = {}
    preds_o_test = {}

    # 1. Historical Average (HA)
    t0 = time.perf_counter()
    ha_table_q = np.zeros((steps_per_day, n_edges))
    ha_table_o = np.zeros((steps_per_day, n_edges))
    for tod in range(steps_per_day):
        ha_table_q[tod] = q_clean[:tr_end][tod::steps_per_day].mean(axis=0)
        ha_table_o[tod] = o_clean[:tr_end][tod::steps_per_day].mean(axis=0)
    ha_time = time.perf_counter() - t0
    ha_q = np.stack([ha_table_q[(t_te + h) % steps_per_day] for h in HORIZONS], axis=-1)
    ha_o = np.stack([ha_table_o[(t_te + h) % steps_per_day] for h in HORIZONS], axis=-1)
    preds_q_test["HA"] = ha_q
    preds_o_test["HA"] = ha_o
    results["models"]["HA"] = {
        "params": 0,
        "train_sec": ha_time,
        "15m": compute_metrics(Y_te_q_true[:, :, 0], ha_q[:, :, 0]),
        "30m": compute_metrics(Y_te_q_true[:, :, 1], ha_q[:, :, 1]),
        "60m": compute_metrics(Y_te_q_true[:, :, 2], ha_q[:, :, 2]),
    }
    print(f"    HA done ({ha_time:.2f}s) | 30m MAE={results['models']['HA']['30m']['MAE']:.2f}", flush=True)

    # 2. AR-Ridge
    print("[3/5] Training baselines and Proposed Kalman-LSTM...", flush=True)
    t0 = time.perf_counter()
    X_tr_flat = X_tr.reshape(-1, LOOKBACK * 5)
    Y_tr_flat = Y_tr.reshape(-1, 6)
    X_te_flat = X_te.reshape(-1, LOOKBACK * 5)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_tr_flat, Y_tr_flat)
    ridge_time = time.perf_counter() - t0
    p_ridge = ridge.predict(X_te_flat).reshape(len(t_te), n_edges, 6)
    ridge_q = np.maximum(0.0, denorm_q(p_ridge[:, :, :3]))
    ridge_o = np.clip(denorm_o(p_ridge[:, :, 3:]), 0.0, 1.0)
    preds_q_test["AR-Ridge"] = ridge_q
    preds_o_test["AR-Ridge"] = ridge_o
    results["models"]["AR-Ridge"] = {
        "params": int(ridge.coef_.size + ridge.intercept_.size),
        "train_sec": ridge_time,
        "15m": compute_metrics(Y_te_q_true[:, :, 0], ridge_q[:, :, 0]),
        "30m": compute_metrics(Y_te_q_true[:, :, 1], ridge_q[:, :, 1]),
        "60m": compute_metrics(Y_te_q_true[:, :, 2], ridge_q[:, :, 2]),
    }
    print(f"    AR-Ridge done ({ridge_time:.2f}s) | 30m MAE={results['models']['AR-Ridge']['30m']['MAE']:.2f}", flush=True)

    # 3. SVR (RBF)
    t0 = time.perf_counter()
    rng_sub = np.random.default_rng(7)
    sub_idx = rng_sub.choice(len(X_tr_flat), size=min(4000, len(X_tr_flat)), replace=False)
    X_tr_svr = X_tr.reshape(-1, LOOKBACK, 5)[:, -6:, :].reshape(-1, 30)
    X_te_svr = X_te.reshape(-1, LOOKBACK, 5)[:, -6:, :].reshape(-1, 30)
    svr_preds = np.zeros((len(X_te_svr), 6), dtype=np.float32)
    for col in range(6):
        svr = SVR(kernel="rbf", C=3.0, epsilon=0.02)
        svr.fit(X_tr_svr[sub_idx], Y_tr_flat[sub_idx, col])
        svr_preds[:, col] = svr.predict(X_te_svr)
    svr_time = time.perf_counter() - t0
    svr_preds = svr_preds.reshape(len(t_te), n_edges, 6)
    svr_q = np.maximum(0.0, denorm_q(svr_preds[:, :, :3]))
    svr_o = np.clip(denorm_o(svr_preds[:, :, 3:]), 0.0, 1.0)
    preds_q_test["SVR (RBF)"] = svr_q
    preds_o_test["SVR (RBF)"] = svr_o
    results["models"]["SVR (RBF)"] = {
        "params": 0,
        "train_sec": svr_time,
        "15m": compute_metrics(Y_te_q_true[:, :, 0], svr_q[:, :, 0]),
        "30m": compute_metrics(Y_te_q_true[:, :, 1], svr_q[:, :, 1]),
        "60m": compute_metrics(Y_te_q_true[:, :, 2], svr_q[:, :, 2]),
    }
    print(f"    SVR (RBF) done ({svr_time:.2f}s) | 30m MAE={results['models']['SVR (RBF)']['30m']['MAE']:.2f}", flush=True)

    def eval_torch_edge(name, model, X_te_arr, epochs=22):
        t_sec, tr_l, val_l = train_torch_edge_model(model, X_tr, Y_tr, X_val, Y_val, epochs=epochs)
        model.eval()
        with torch.no_grad():
            N_t, E_t, T_t, d_t = X_te_arr.shape
            out = model(torch.from_numpy(X_te_arr.reshape(N_t * E_t, T_t, d_t))).numpy()
        out = out.reshape(N_t, E_t, 6)
        pq = np.maximum(0.0, denorm_q(out[:, :, :3]))
        po = np.clip(denorm_o(out[:, :, 3:]), 0.0, 1.0)
        preds_q_test[name] = pq
        preds_o_test[name] = po
        m15 = compute_metrics(Y_te_q_true[:, :, 0], pq[:, :, 0])
        m30 = compute_metrics(Y_te_q_true[:, :, 1], pq[:, :, 1])
        m60 = compute_metrics(Y_te_q_true[:, :, 2], pq[:, :, 2])
        results["models"][name] = {
            "params": count_parameters(model),
            "train_sec": t_sec,
            "15m": m15,
            "30m": m30,
            "60m": m60,
        }
        print(f"    {name} done ({t_sec:.2f}s) | 30m MAE={m30['MAE']:.2f} R2={m30['R2']:.4f}", flush=True)
        return model, tr_l, val_l, pq, po

    # 4. Standard GRU
    gru_m = StandardGRUModel(input_dim=5, hidden=48, out_dim=6)
    eval_torch_edge("Standard GRU", gru_m, X_te, epochs=22)

    # 5. CNN-LSTM
    cnn_m = CNNLSTMModel(input_dim=5, channels=32, hidden=32, out_dim=6)
    eval_torch_edge("CNN-LSTM", cnn_m, X_te, epochs=22)

    # 6. STGCN-lite
    A_hat = build_line_graph_adj(data["G"])
    stgcn_m = SpatioTemporalGCN(A_hat, input_dim=5, gcn_dim=24, hidden=32, out_dim=6)
    t_sec_gcn, _, _ = train_stgcn_model(stgcn_m, X_tr, Y_tr, X_val, Y_val, epochs=22)
    stgcn_m.eval()
    with torch.no_grad():
        x_te_g = torch.from_numpy(np.transpose(X_te, (0, 2, 1, 3)))
        out_g = stgcn_m(x_te_g).numpy()
    gcn_q = np.maximum(0.0, denorm_q(out_g[:, :, :3]))
    gcn_o = np.clip(denorm_o(out_g[:, :, 3:]), 0.0, 1.0)
    preds_q_test["STGCN-lite"] = gcn_q
    preds_o_test["STGCN-lite"] = gcn_o
    results["models"]["STGCN-lite"] = {
        "params": count_parameters(stgcn_m),
        "train_sec": t_sec_gcn,
        "15m": compute_metrics(Y_te_q_true[:, :, 0], gcn_q[:, :, 0]),
        "30m": compute_metrics(Y_te_q_true[:, :, 1], gcn_q[:, :, 1]),
        "60m": compute_metrics(Y_te_q_true[:, :, 2], gcn_q[:, :, 2]),
    }
    print(f"    STGCN-lite done ({t_sec_gcn:.2f}s) | 30m MAE={results['models']['STGCN-lite']['30m']['MAE']:.2f} R2={results['models']['STGCN-lite']['30m']['R2']:.4f}", flush=True)

    # 7. Proposed Kalman-LSTM
    prop_m = ProposedStackedLSTM(input_dim=5, hidden1=48, hidden2=24, out_dim=6, dropout_p=0.15, use_dropout=True, single_layer=False)
    prop_m, prop_tr_loss, prop_val_loss, prop_q, prop_o = eval_torch_edge("Proposed Kalman-LSTM", prop_m, X_te, epochs=22)

    layer_params = {
        "lstm1": sum(p.numel() for p in prop_m.lstm1.parameters()),
        "lstm2": sum(p.numel() for p in prop_m.lstm2.parameters()),
        "fc": sum(p.numel() for p in prop_m.fc.parameters()),
        "total": count_parameters(prop_m),
    }
    results["layer_params"] = layer_params

    prop_ae30 = np.abs(Y_te_q_true[:, :, 1] - prop_q[:, :, 1]).ravel()
    t_tests = {}
    for b_name in ["HA", "AR-Ridge", "SVR (RBF)", "Standard GRU", "CNN-LSTM", "STGCN-lite"]:
        b_ae30 = np.abs(Y_te_q_true[:, :, 1] - preds_q_test[b_name][:, :, 1]).ravel()
        t_stat, p_val = stats.ttest_rel(prop_ae30, b_ae30)
        t_tests[b_name] = {"t": float(t_stat), "p": float(p_val)}
    results["t_tests_30m"] = t_tests

    print("[4/5] Running forecasting ablations & closed-loop Frank-Wolfe DTA...", flush=True)
    varA = ProposedStackedLSTM(5, 48, 24, 6, dropout_p=0.0, use_dropout=False, single_layer=False)
    _, _, _, varA_q, varA_o = eval_torch_edge("Variant A (w/o Dropout)", varA, X_te, epochs=22)

    varB = ProposedStackedLSTM(5, 48, 24, 6, dropout_p=0.0, use_dropout=False, single_layer=True)
    _, _, _, varB_q, varB_o = eval_torch_edge("Variant B (Single Layer)", varB, X_te, epochs=22)

    # Variant C: Global scalar Min-Max instead of per-link Min-Max
    qg_min, qg_max = float(q_clean[:tr_end].min()), float(q_clean[:tr_end].max())
    vg_min, vg_max = float(v_clean[:tr_end].min()), float(v_clean[:tr_end].max())
    og_min, og_max = float(o_clean[:tr_end].min()), float(o_clean[:tr_end].max())
    q_ng = (q_clean - qg_min) / max(qg_max - qg_min, 1e-6)
    v_ng = (v_clean - vg_min) / max(vg_max - vg_min, 1e-6)
    o_ng = (o_clean - og_min) / max(og_max - og_min, 1e-6)
    X_tr_g, Y_tr_g, _ = make_windows(q_ng, v_ng, o_ng, sin_t, cos_t, 0, tr_end, LOOKBACK, HORIZONS, stride=6)
    X_val_g, Y_val_g, _ = make_windows(q_ng, v_ng, o_ng, sin_t, cos_t, tr_end, val_end, LOOKBACK, HORIZONS, stride=2)
    X_te_g, _, _ = make_windows(q_ng, v_ng, o_ng, sin_t, cos_t, val_end, n_steps, LOOKBACK, HORIZONS, stride=1)
    varC = ProposedStackedLSTM(5, 48, 24, 6, dropout_p=0.15, use_dropout=True, single_layer=False)
    t_c, _, _ = train_torch_edge_model(varC, X_tr_g, Y_tr_g, X_val_g, Y_val_g, epochs=22)
    varC.eval()
    with torch.no_grad():
        N_t, E_t, T_t, d_t = X_te_g.shape
        out_c = varC(torch.from_numpy(X_te_g.reshape(N_t * E_t, T_t, d_t))).numpy().reshape(N_t, E_t, 6)
    varC_q = np.maximum(0.0, out_c[:, :, :3] * (qg_max - qg_min) + qg_min)
    varC_o = np.clip(out_c[:, :, 3:] * (og_max - og_min) + og_min, 0.0, 1.0)
    print(f"    Variant C (Global Norm) done ({t_c:.2f}s)", flush=True)

    # Variant D: w/o Kalman Filter (raw noisy + forward fill)
    def ffill_arr(arr):
        out = arr.copy()
        for e in range(out.shape[1]):
            last = np.nanmean(out[:tr_end, e])
            for t in range(out.shape[0]):
                if np.isnan(out[t, e]):
                    out[t, e] = last
                else:
                    last = out[t, e]
        return out.astype(np.float32)

    q_ff, v_ff, o_ff = ffill_arr(q_obs), ffill_arr(v_obs), ffill_arr(o_obs)
    X_tr_nk, Y_tr_nk, _ = make_windows(norm_q(q_ff), norm_v(v_ff), norm_o(o_ff), sin_t, cos_t, 0, tr_end, LOOKBACK, HORIZONS, stride=6)
    X_val_nk, Y_val_nk, _ = make_windows(norm_q(q_ff), norm_v(v_ff), norm_o(o_ff), sin_t, cos_t, tr_end, val_end, LOOKBACK, HORIZONS, stride=2)
    X_te_nk, _, _ = make_windows(norm_q(q_ff), norm_v(v_ff), norm_o(o_ff), sin_t, cos_t, val_end, n_steps, LOOKBACK, HORIZONS, stride=1)
    varD = ProposedStackedLSTM(5, 48, 24, 6, dropout_p=0.15, use_dropout=True, single_layer=False)
    t_d, _, _ = train_torch_edge_model(varD, X_tr_nk, Y_tr_nk, X_val_nk, Y_val_nk, epochs=22)
    varD.eval()
    with torch.no_grad():
        N_t, E_t, T_t, d_t = X_te_nk.shape
        out_d = varD(torch.from_numpy(X_te_nk.reshape(N_t * E_t, T_t, d_t))).numpy().reshape(N_t, E_t, 6)
    varD_q = np.maximum(0.0, denorm_q(out_d[:, :, :3]))
    varD_o = np.clip(denorm_o(out_d[:, :, 3:]), 0.0, 1.0)
    print(f"    Variant D (w/o Kalman) done ({t_d:.2f}s)", flush=True)

    demands_test = data["all_demands"][t_te + 1]
    q_true_test = q_true[t_te + 1]
    q_curr_obs_test = q_clean[t_te]
    o_curr_obs_test = o_clean[t_te]

    cap_overrides = {}
    for idx_t, t_step in enumerate(t_te + 1):
        day = t_step // steps_per_day
        tod = t_step % steps_per_day
        if day == 12 and 68 <= tod <= 74:
            c_ov = data["cap"].copy()
            c_ov[18] *= 0.60
            c_ov[19] *= 0.60
            cap_overrides[idx_t] = c_ov

    f_bg_70 = precompute_bg_flows(demands_test, data["path_dict"], data["t0"], data["cap"], n_edges, 0.70, cap_overrides)

    routing_modes = ["unguided_sue", "static_sp", "myopic_greedy", "reactive_fw", "predictive_fw", "oracle_fw"]
    for m_name in routing_modes:
        res_m = evaluate_closed_loop_routing(
            demands_test, q_true_test,
            prop_q[:, :, 0], prop_o[:, :, 0],
            q_curr_obs_test, o_curr_obs_test,
            data["path_dict"], data["t0"], data["cap"], n_edges,
            penetration=0.70, mode=m_name, mu=2.0, beta=0.10,
            cap_overrides=cap_overrides, f_bg_real_seq=f_bg_70,
        )
        results["routing"][m_name] = res_m
    print("    Closed-loop routing modes done.", flush=True)

    ablation_defs = [
        ("Full Framework (Proposed)", prop_q, prop_o, "predictive_fw"),
        ("Variant A (w/o Dropout, p=0)", varA_q, varA_o, "predictive_fw"),
        ("Variant B (Single LSTM Layer)", varB_q, varB_o, "predictive_fw"),
        ("Variant C (Global Scaling)", varC_q, varC_o, "predictive_fw"),
        ("Variant D (w/o Kalman Filter)", varD_q, varD_o, "predictive_fw"),
        ("Variant E (Myopic Shortest Path)", prop_q, prop_o, "myopic_greedy"),
        ("Variant F (Unguided SUE Baseline)", prop_q, prop_o, "unguided_sue"),
    ]
    for ab_name, aq, ao, r_mode in ablation_defs:
        r_res = evaluate_closed_loop_routing(
            demands_test, q_true_test, aq[:, :, 0], ao[:, :, 0],
            q_curr_obs_test, o_curr_obs_test,
            data["path_dict"], data["t0"], data["cap"], n_edges,
            penetration=0.70, mode=r_mode, mu=2.0, beta=0.10,
            cap_overrides=cap_overrides, f_bg_real_seq=f_bg_70,
        )
        m30 = compute_metrics(Y_te_q_true[:, :, 1], aq[:, :, 1])
        results["ablations"][ab_name] = {
            "MAE_30m": m30["MAE"],
            "RMSE_30m": m30["RMSE"],
            "MAPE_30m": m30["MAPE"],
            "avg_delay_min": r_res["avg_delay_min"],
            "peak_max_vc": r_res["peak_max_vc"],
            "mean_vc_std": r_res["mean_vc_std"],
        }
    print("    Ablation routing table done.", flush=True)

    tods_test = (t_te + 1) % steps_per_day
    peak_mask = ((tods_test >= 30) & (tods_test <= 40)) | ((tods_test >= 68) & (tods_test <= 78))
    mid_mask = (tods_test > 40) & (tods_test < 68)
    off_mask = ~(peak_mask | mid_mask)

    def regime_delay(mask_bool, pen_val, mode_val, f_bg_full):
        idx = np.where(mask_bool)[0]
        cov = {k_new: cap_overrides[k_old] for k_new, k_old in enumerate(idx) if k_old in cap_overrides}
        r = evaluate_closed_loop_routing(
            demands_test[idx], q_true_test[idx],
            prop_q[idx, :, 0], prop_o[idx, :, 0],
            q_curr_obs_test[idx], o_curr_obs_test[idx],
            data["path_dict"], data["t0"], data["cap"], n_edges,
            penetration=pen_val, mode=mode_val, mu=2.0, beta=0.10,
            cap_overrides=cov, f_bg_real_seq=f_bg_full[idx],
        )
        return r["avg_delay_min"]

    f_bg_0 = precompute_bg_flows(demands_test, data["path_dict"], data["t0"], data["cap"], n_edges, 0.0, cap_overrides)
    d0_peak = regime_delay(peak_mask, 0.0, "unguided_sue", f_bg_0)
    d0_mid = regime_delay(mid_mask, 0.0, "unguided_sue", f_bg_0)
    d0_off = regime_delay(off_mask, 0.0, "unguided_sue", f_bg_0)

    for pen in np.linspace(0.0, 1.0, 11):
        f_bg_p = precompute_bg_flows(demands_test, data["path_dict"], data["t0"], data["cap"], n_edges, float(pen), cap_overrides)
        dp = regime_delay(peak_mask, float(pen), "predictive_fw", f_bg_p)
        dm = regime_delay(mid_mask, float(pen), "predictive_fw", f_bg_p)
        do = regime_delay(off_mask, float(pen), "predictive_fw", f_bg_p)
        dall = evaluate_closed_loop_routing(
            demands_test, q_true_test, prop_q[:, :, 0], prop_o[:, :, 0],
            q_curr_obs_test, o_curr_obs_test,
            data["path_dict"], data["t0"], data["cap"], n_edges,
            penetration=float(pen), mode="predictive_fw", mu=2.0, beta=0.10,
            cap_overrides=cap_overrides, f_bg_real_seq=f_bg_p,
        )
        results["penetration_sweep"].append({
            "penetration_pct": round(float(pen) * 100.0, 1),
            "peak_delay_min": dp,
            "peak_reduction_pct": (d0_peak - dp) / max(d0_peak, 1e-9) * 100.0,
            "mid_reduction_pct": (d0_mid - dm) / max(d0_mid, 1e-9) * 100.0,
            "off_reduction_pct": (d0_off - do) / max(d0_off, 1e-9) * 100.0,
            "all_delay_min": dall["avg_delay_min"],
            "mean_vc_std": dall["mean_vc_std"],
        })
    print("    Penetration sweep done.", flush=True)

    mu_vals = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    beta_vals = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    for mu_v in mu_vals:
        for beta_v in beta_vals:
            rs = evaluate_closed_loop_routing(
                demands_test, q_true_test, prop_q[:, :, 0], prop_o[:, :, 0],
                q_curr_obs_test, o_curr_obs_test,
                data["path_dict"], data["t0"], data["cap"], n_edges,
                penetration=0.70, mode="predictive_fw", mu=mu_v, beta=beta_v,
                cap_overrides=cap_overrides, f_bg_real_seq=f_bg_70,
            )
            results["sensitivity"].append({
                "mu": mu_v,
                "beta": beta_v,
                "avg_delay_min": rs["avg_delay_min"],
                "mean_vc_std": rs["mean_vc_std"],
            })
    print("    Sensitivity grid done.", flush=True)

    print("[5/5] Profiling inference & solver latency on CPU...", flush=True)
    prop_m.eval()
    batch_lat = {}
    for bsz in [1, 4, 8, 16, 32, 48]:
        dummy = torch.randn(bsz, LOOKBACK, 5)
        with torch.no_grad():
            for _ in range(20):
                _ = prop_m(dummy)
            times_ms = []
            for _ in range(150):
                t_a = time.perf_counter()
                _ = prop_m(dummy)
                times_ms.append((time.perf_counter() - t_a) * 1000.0)
        batch_lat[str(bsz)] = {
            "mean_ms": float(np.mean(times_ms)),
            "p95_ms": float(np.percentile(times_ms, 95)),
            "throughput_inf_s": float(bsz * 1000.0 / np.mean(times_ms)),
        }

    arch_prof = {}
    for m_label, mod_obj, is_gcn in [
        ("Proposed Kalman-LSTM", prop_m, False),
        ("Standard GRU", gru_m, False),
        ("CNN-LSTM", cnn_m, False),
        ("STGCN-lite", stgcn_m, True),
    ]:
        mod_obj.eval()
        tracemalloc.start()
        if is_gcn:
            x_in = torch.randn(1, LOOKBACK, n_edges, 5)
        else:
            x_in = torch.randn(n_edges, LOOKBACK, 5)
        with torch.no_grad():
            for _ in range(15):
                _ = mod_obj(x_in)
            ts = []
            for _ in range(100):
                t_a = time.perf_counter()
                _ = mod_obj(x_in)
                ts.append((time.perf_counter() - t_a) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        arch_prof[m_label] = {
            "params": count_parameters(mod_obj),
            "network_step_ms": float(np.mean(ts)),
            "p95_ms": float(np.percentile(ts, 95)),
            "peak_py_kb": float(peak_bytes / 1024.0),
        }

    results["profiling"] = {
        "batch_latency_lstm": batch_lat,
        "arch_comparison": arch_prof,
        "fw_mean_solve_ms": results["routing"]["predictive_fw"]["mean_solve_ms"],
    }

    with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    np.savez_compressed(
        OUT_DIR / "arrays.npz",
        q_true=q_true,
        q_obs=q_obs,
        q_clean=q_clean,
        v_true=v_true,
        o_true=o_true,
        t_te=t_te,
        Y_te_q_true=Y_te_q_true,
        prop_q=prop_q,
        prop_tr_loss=np.array(prop_tr_loss),
        prop_val_loss=np.array(prop_val_loss),
    )

    print("\n=== FORECASTING SUMMARY ===", flush=True)
    for k, v in results["models"].items():
        print(f"{k:22s} | 30m MAE={v['30m']['MAE']:6.2f} RMSE={v['30m']['RMSE']:6.2f} MAPE={v['30m']['MAPE']:5.2f}% R2={v['30m']['R2']:.4f} | train={v['train_sec']:.1f}s", flush=True)
    print("\n=== CLOSED-LOOP ROUTING (70% penetration) ===", flush=True)
    for k, v in results["routing"].items():
        print(f"{k:16s} | avg_delay={v['avg_delay_min']:6.3f} min | peak_VC={v['peak_max_vc']:.3f} | VC_std={v['mean_vc_std']:.3f} | solve={v['mean_solve_ms']:.2f}ms", flush=True)


if __name__ == "__main__":
    main()
