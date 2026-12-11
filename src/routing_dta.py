"""
routing_dta.py
Implements the coupled Rolling-Horizon Multi-Trip Dynamic Traffic Assignment (RH-DTA)
solvers:
1. Predictive Path-Based Frank-Wolfe (Proposed): solves the strictly convex
   system-optimal BPR + load-balancing + occupancy objective over K loop-free
   candidate paths per OD pair, returning continuous path-split proportions and
   verifying the Frank-Wolfe duality gap G^(m) at every iteration.
2. Myopic Greedy Shortest-Path: assigns 100% of guided OD demand to the single
   minimum-cost predicted path (reproducing Dynamic Braess / herding instability).
3. Static Free-Flow Shortest-Path: unguided baseline.
4. Reactive Frank-Wolfe: Frank-Wolfe using only current observed flow (no LSTM forecast).
5. Oracle Frank-Wolfe: Frank-Wolfe with exact future background flows (upper bound).
"""
import time
import numpy as np
try:
    from .network_sim import bpr_travel_time, logit_sue_flows
except ImportError:
    from network_sim import bpr_travel_time, logit_sue_flows


def system_objective(flows, t0, cap, occ_hat, kappa1=0.15, kappa2=4.0, mu=2.0, beta=0.10):
    """
    Convex system-level objective Phi(f):
      Phi(f) = sum_e f_e * tau_e(f_e) + (mu/2) * sum_e (f_e / C_e)^2 + beta * sum_e tau_e^0 * o_hat_e * f_e
    """
    f = np.maximum(flows, 0.0)
    tt = bpr_travel_time(f, t0, cap, kappa1, kappa2)
    total_tt = float(np.sum(f * tt))
    imbalance_pen = 0.5 * mu * float(np.sum((f / cap) ** 2))
    occ_pen = beta * float(np.sum(t0 * occ_hat * f))
    return total_tt + imbalance_pen + occ_pen


def marginal_link_costs(flows, t0, cap, occ_hat, kappa1=0.15, kappa2=4.0, mu=2.0, beta=0.10):
    """
    Exact gradient dPhi/df_e:
      m_e(f_e) = tau_e^0 * [1 + kappa1*(1 + kappa2)*(f_e/C_e)^kappa2 + beta*o_hat_e] + (mu / C_e^2) * f_e
    Strictly positive (>= tau_e^0 > 0) for all f_e >= 0.
    """
    f = np.maximum(flows, 0.0)
    ratio = f / cap
    return t0 * (1.0 + kappa1 * (1.0 + kappa2) * (ratio ** kappa2) + beta * occ_hat) + (mu / (cap ** 2)) * f


def solve_frank_wolfe_dta(
    guided_demands,
    f_bg,
    occ_hat,
    path_dict,
    t0,
    cap,
    n_edges,
    kappa1=0.15,
    kappa2=4.0,
    mu=2.0,
    beta=0.10,
    max_iter=25,
    tol=1e-4,
):
    """
    Path-based Frank-Wolfe (Simplicial Decomposition) over K loop-free candidate paths.
    Returns:
      - guided_link_flows: assigned guided flow per link
      - path_splits: list of probability arrays (one per OD pair)
      - history: list of (iter, phi, rel_gap) for convergence verification
      - elapsed_ms: solve time in milliseconds
    """
    t_start = time.perf_counter()
    n_od = len(guided_demands)

    # Initialize path splits on free-flow shortest path (path 0)
    path_flows = []
    guided_f = np.zeros(n_edges, dtype=np.float64)
    for r in range(n_od):
        K_r = len(path_dict[r])
        h_r = np.zeros(K_r, dtype=np.float64)
        h_r[0] = guided_demands[r]
        path_flows.append(h_r)
        if guided_demands[r] > 0:
            guided_f[path_dict[r][0]] += guided_demands[r]

    history = []
    for m in range(max_iter):
        total_f = f_bg + guided_f
        phi_curr = system_objective(total_f, t0, cap, occ_hat, kappa1, kappa2, mu, beta)
        grad = marginal_link_costs(total_f, t0, cap, occ_hat, kappa1, kappa2, mu, beta)

        # All-or-nothing (AON) subproblem over K loop-free candidate paths
        y_path_flows = []
        aux_guided_f = np.zeros(n_edges, dtype=np.float64)
        for r in range(n_od):
            paths = path_dict[r]
            p_costs = [float(grad[eids].sum()) for eids in paths]
            best_p = int(np.argmin(p_costs))
            y_r = np.zeros(len(paths), dtype=np.float64)
            y_r[best_p] = guided_demands[r]
            y_path_flows.append(y_r)
            if guided_demands[r] > 0:
                aux_guided_f[paths[best_p]] += guided_demands[r]

        # Exact Frank-Wolfe duality gap: <grad, f - f_aux> = <grad, guided_f - aux_guided_f>
        gap = float(np.dot(grad, guided_f - aux_guided_f))
        rel_gap = max(0.0, gap) / max(phi_curr, 1e-9)
        history.append((m, phi_curr, gap, rel_gap))

        if rel_gap <= tol and m >= 2:
            break

        # Exact 1D golden-section line search on lambda in [0, 1]
        d_f = aux_guided_f - guided_f
        a, b = 0.0, 1.0
        inv_phi = (np.sqrt(5.0) - 1.0) / 2.0
        c1 = b - inv_phi * (b - a)
        c2 = a + inv_phi * (b - a)
        f1 = system_objective(total_f + c1 * d_f, t0, cap, occ_hat, kappa1, kappa2, mu, beta)
        f2 = system_objective(total_f + c2 * d_f, t0, cap, occ_hat, kappa1, kappa2, mu, beta)
        for _ in range(18):
            if f1 < f2:
                b = c2
                c2 = c1
                f2 = f1
                c1 = b - inv_phi * (b - a)
                f1 = system_objective(total_f + c1 * d_f, t0, cap, occ_hat, kappa1, kappa2, mu, beta)
            else:
                a = c1
                c1 = c2
                f1 = f2
                c2 = a + inv_phi * (b - a)
                f2 = system_objective(total_f + c2 * d_f, t0, cap, occ_hat, kappa1, kappa2, mu, beta)
        lam = 0.5 * (a + b)

        guided_f = guided_f + lam * d_f
        for r in range(n_od):
            path_flows[r] = (1.0 - lam) * path_flows[r] + lam * y_path_flows[r]

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    path_splits = []
    for r in range(n_od):
        D_r = guided_demands[r]
        if D_r > 1e-9:
            path_splits.append(path_flows[r] / D_r)
        else:
            s = np.zeros_like(path_flows[r])
            s[0] = 1.0
            path_splits.append(s)

    return guided_f, path_splits, history, elapsed_ms


def solve_greedy_shortest_path(guided_demands, f_bg, occ_hat, path_dict, t0, cap, n_edges, mu=2.0, beta=0.10):
    """
    Single-path greedy selection (mimics uncoupled/myopic K-shortest path routing):
    evaluates static predicted link costs once and assigns 100% of each OD's guided
    demand to a single shortest path without flow-splitting or iterative coupling.
    """
    costs = marginal_link_costs(f_bg, t0, cap, occ_hat, mu=mu, beta=beta)
    guided_f = np.zeros(n_edges, dtype=np.float64)
    for r, D_r in enumerate(guided_demands):
        paths = path_dict[r]
        p_costs = [float(costs[eids].sum()) for eids in paths]
        best_p = int(np.argmin(p_costs))
        guided_f[paths[best_p]] += D_r
    return guided_f


def precompute_bg_flows(demands_test, path_dict, t0, cap, n_edges, penetration, cap_overrides=None):
    """Precompute unguided background SUE flows once per penetration level."""
    T_test = len(demands_test)
    f_bg_seq = np.zeros((T_test, n_edges), dtype=np.float64)
    for t in range(T_test):
        D_unguided = (1.0 - penetration) * demands_test[t]
        cap_real = cap if (cap_overrides is None or t not in cap_overrides) else cap_overrides[t]
        f_bg_seq[t] = logit_sue_flows(D_unguided, path_dict, t0, cap_real, n_edges)
    return f_bg_seq


def evaluate_closed_loop_routing(
    demands_test,
    q_true_test,
    q_pred_test,
    o_pred_test,
    q_curr_obs_test,
    o_curr_obs_test,
    path_dict,
    t0,
    cap,
    n_edges,
    penetration=0.70,
    mode="predictive_fw",
    mu=2.0,
    beta=0.10,
    cap_overrides=None,
    f_bg_real_seq=None,
):
    """
    Simulate closed-loop routing across all test steps T_test.
    At each interval t:
      - Uncontrolled vehicles (1 - penetration) follow unguided Logit-SUE flows.
      - Guided vehicles (penetration) follow the selected routing policy.
      - Realized link flows f_real(t) determine actual BPR travel time and delay.
    Returns summary metrics and step-level traces.
    """
    T_test = len(demands_test)
    total_delay_veh_min = 0.0
    total_tt_veh_min = 0.0
    total_ff_veh_min = 0.0
    max_vc_per_step = []
    vc_std_per_step = []
    solve_times_ms = []
    sample_fw_history = None

    for t in range(T_test):
        D_total = demands_test[t]
        D_guided = penetration * D_total
        D_unguided = (1.0 - penetration) * D_total

        cap_real = cap if (cap_overrides is None or t not in cap_overrides) else cap_overrides[t]

        # True background flow from unguided drivers (using cached or computed SUE loading)
        if f_bg_real_seq is not None:
            f_bg_real = f_bg_real_seq[t]
        else:
            f_bg_real = logit_sue_flows(D_unguided, path_dict, t0, cap_real, n_edges)

        if mode == "unguided_sue":
            f_guided = logit_sue_flows(D_guided, path_dict, t0, cap_real, n_edges)
        elif mode == "static_sp":
            # All guided vehicles take free-flow shortest path
            f_guided = np.zeros(n_edges, dtype=np.float64)
            for r, d_val in enumerate(D_guided):
                f_guided[path_dict[r][0]] += d_val
        elif mode == "myopic_greedy":
            f_bg_est = (1.0 - penetration) * q_pred_test[t]
            f_guided = solve_greedy_shortest_path(
                D_guided, f_bg_est, o_pred_test[t], path_dict, t0, cap, n_edges, mu=mu, beta=beta
            )
        elif mode == "reactive_fw":
            f_bg_est = (1.0 - penetration) * q_curr_obs_test[t]
            f_guided, _, hist, ms = solve_frank_wolfe_dta(
                D_guided, f_bg_est, o_curr_obs_test[t], path_dict, t0, cap, n_edges, mu=mu, beta=beta
            )
            solve_times_ms.append(ms)
        elif mode == "predictive_fw":
            f_bg_est = (1.0 - penetration) * q_pred_test[t]
            f_guided, _, hist, ms = solve_frank_wolfe_dta(
                D_guided, f_bg_est, o_pred_test[t], path_dict, t0, cap, n_edges, mu=mu, beta=beta
            )
            solve_times_ms.append(ms)
            if sample_fw_history is None or t == 34:  # Peak morning hour sample
                sample_fw_history = hist
        elif mode == "oracle_fw":
            # Oracle knows exact f_bg_real and actual capacity
            occ_oracle = np.clip(f_bg_real / np.maximum(cap_real, 1.0), 0.0, 1.0)
            f_guided, _, hist, ms = solve_frank_wolfe_dta(
                D_guided, f_bg_real, occ_oracle, path_dict, t0, cap_real, n_edges, mu=mu, beta=beta
            )
            solve_times_ms.append(ms)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        f_real = f_bg_real + f_guided
        tt_real = bpr_travel_time(f_real, t0, cap_real)
        step_tt = float(np.sum(f_real * tt_real))
        step_ff = float(np.sum(f_real * t0))
        step_delay = step_tt - step_ff

        total_tt_veh_min += step_tt
        total_ff_veh_min += step_ff
        total_delay_veh_min += step_delay

        vc = f_real / cap_real
        max_vc_per_step.append(float(np.max(vc)))
        vc_std_per_step.append(float(np.std(vc)))

    total_trips = float(np.sum(demands_test))
    avg_delay_per_trip = total_delay_veh_min / max(total_trips, 1e-9)
    avg_tt_per_trip = total_tt_veh_min / max(total_trips, 1e-9)

    return {
        "mode": mode,
        "penetration": penetration,
        "avg_delay_min": avg_delay_per_trip,
        "avg_tt_min": avg_tt_per_trip,
        "total_delay_veh_h": total_delay_veh_min / 60.0,
        "mean_max_vc": float(np.mean(max_vc_per_step)),
        "peak_max_vc": float(np.max(max_vc_per_step)),
        "mean_vc_std": float(np.mean(vc_std_per_step)),
        "mean_solve_ms": float(np.mean(solve_times_ms)) if solve_times_ms else 0.0,
        "fw_history": sample_fw_history,
    }
