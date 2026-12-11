"""
network_sim.py
Defines the 16-node, 48-directed-link urban arterial grid network,
multi-OD time-varying demand, BPR latency physics, and 14-day telemetry generation
with Gaussian sensor noise and packet-drop outages.
"""
import numpy as np
import networkx as nx


def build_urban_grid():
    """
    Construct a 4x4 signalized urban arterial grid (16 nodes, 48 directed links).
    Inner 2x2 ring links represent high-demand CBD corridors; outer links are
    secondary arterials and feeder connectors with distinct lengths and capacities.
    """
    G = nx.DiGraph()
    coords = {}
    for idx in range(16):
        r, c = divmod(idx, 4)
        coords[idx] = (float(c), float(3 - r))
        G.add_node(idx, pos=coords[idx], row=r, col=c)

    edges = []
    # Horizontal links
    for r in range(4):
        for c in range(3):
            u = r * 4 + c
            v = r * 4 + (c + 1)
            is_inner = (r in (1, 2) and c == 1)
            is_mid = (r in (1, 2) or c == 1)
            if is_inner:
                cap, v_free, length = 1400.0, 50.0, 0.90
            elif is_mid:
                cap, v_free, length = 1200.0, 55.0, 1.15
            else:
                cap, v_free, length = 1000.0, 60.0, 1.40
            edges.append((u, v, length, v_free, cap))
            edges.append((v, u, length, v_free, cap))

    # Vertical links
    for r in range(3):
        for c in range(4):
            u = r * 4 + c
            v = (r + 1) * 4 + c
            is_inner = (c in (1, 2) and r == 1)
            is_mid = (c in (1, 2) or r == 1)
            if is_inner:
                cap, v_free, length = 1400.0, 50.0, 0.90
            elif is_mid:
                cap, v_free, length = 1200.0, 55.0, 1.15
            else:
                cap, v_free, length = 1000.0, 60.0, 1.40
            edges.append((u, v, length, v_free, cap))
            edges.append((v, u, length, v_free, cap))

    for eid, (u, v, length, v_free, cap) in enumerate(edges):
        t0 = 60.0 * length / v_free  # free-flow travel time in minutes
        G.add_edge(
            u, v,
            eid=eid,
            length=length,
            v_free=v_free,
            capacity=cap,
            t0=t0,
        )
    return G


def bpr_travel_time(flow, t0, cap, kappa1=0.15, kappa2=4.0):
    """Standard Bureau of Public Roads (BPR) link travel time (minutes)."""
    ratio = np.maximum(flow, 0.0) / cap
    return t0 * (1.0 + kappa1 * (ratio ** kappa2))


def get_od_pairs():
    """
    Define 12 cross-network Origin-Destination (OD) pairs capturing morning
    inbound (outer -> CBD/east) and evening outbound/cross-town flows.
    """
    return [
        (0, 10), (0, 15), (3, 9), (3, 12),
        (12, 5), (12, 3), (15, 0), (15, 6),
        (1, 14), (2, 13), (4, 11), (8, 7),
    ]


def compute_od_demands(step_idx, steps_per_day=96, rng=None, noise_state=None):
    """
    Compute OD demand rates D_r(t) in veh/h for a 15-min interval step_idx.
    Features realistic morning (08:00-09:30) and evening (17:30-19:00) surges,
    weekday vs. weekend scaling, and smooth AR(1) stochastic demand fluctuations.
    """
    day = step_idx // steps_per_day
    tod_step = step_idx % steps_per_day
    hour = tod_step * 0.25  # 15-min steps

    # Weekend moderation (days 5, 6, 12, 13 in 0-indexed 14-day span)
    is_weekend = (day % 7) in (5, 6)
    day_factor = 0.78 if is_weekend else 1.0

    # Diurnal bimodal profile
    morning_peak = np.exp(-0.5 * ((hour - 8.5) / 1.15) ** 2)
    evening_peak = np.exp(-0.5 * ((hour - 18.0) / 1.30) ** 2)
    midday_base = 0.38 * np.exp(-0.5 * ((hour - 13.0) / 3.2) ** 2)
    night_floor = 0.14

    base_intensity = day_factor * (night_floor + midday_base + 0.92 * morning_peak + 0.86 * evening_peak)

    od_pairs = get_od_pairs()
    n_od = len(od_pairs)
    # Directional asymmetry: morning favors first 6 ODs, evening favors next 6
    weights = np.ones(n_od)
    weights[:6] *= (1.0 + 0.28 * morning_peak - 0.12 * evening_peak)
    weights[6:] *= (1.0 - 0.10 * morning_peak + 0.30 * evening_peak)

    if rng is not None:
        if noise_state is None:
            noise_state = np.zeros(n_od)
        noise_state = 0.75 * noise_state + rng.normal(0.0, 0.06, size=n_od)
        stoch = np.clip(1.0 + noise_state, 0.72, 1.35)
    else:
        stoch = np.ones(n_od)

    # Nominal peak per OD ~ 460 veh/h -> creates realistic congested V/C ~ 0.85-1.25 on central corridors
    demands = 460.0 * base_intensity * weights * stoch

    # Simulated transient demand surge / event on Day 12 (test day) morning & Day 3 afternoon
    if day == 12 and 32 <= tod_step <= 38:
        demands[:6] *= 1.22
    if day == 3 and 50 <= tod_step <= 56:
        demands[4:10] *= 1.20

    return demands, noise_state


def precompute_k_paths(G, od_pairs, K=5):
    """Extract K loop-free shortest paths (by free-flow time) per OD pair."""
    path_dict = {}
    for r_idx, (s, d) in enumerate(od_pairs):
        gen = nx.shortest_simple_paths(G, s, d, weight="t0")
        paths = []
        for p in gen:
            edge_ids = [G[p[i]][p[i + 1]]["eid"] for i in range(len(p) - 1)]
            paths.append(edge_ids)
            if len(paths) >= K:
                break
        path_dict[r_idx] = paths
    return path_dict


def logit_sue_flows(demands, path_dict, t0, cap, num_edges, kappa1=0.15, kappa2=4.0, theta=0.85, n_msa=12):
    """
    Compute baseline unguided Stochastic User Equilibrium (Logit-SUE) link flows
    using Method of Successive Averages (MSA) to simulate real driver routing
    without predictive central coordination.
    """
    flows = np.zeros(num_edges, dtype=np.float64)
    for m in range(n_msa):
        tt = bpr_travel_time(flows, t0, cap, kappa1, kappa2)
        aux_flows = np.zeros(num_edges, dtype=np.float64)
        for r_idx, D_r in enumerate(demands):
            paths = path_dict[r_idx]
            p_costs = np.array([tt[eids].sum() for eids in paths])
            # Logit choice probabilities
            scaled = -theta * (p_costs - p_costs.min())
            exp_c = np.exp(np.clip(scaled, -30.0, 0.0))
            probs = exp_c / exp_c.sum()
            for p_prob, eids in zip(probs, paths):
                aux_flows[eids] += D_r * p_prob
        step = 1.0 / (m + 1)
        flows = (1.0 - step) * flows + step * aux_flows
    return flows


def generate_telemetry_dataset(n_days=14, steps_per_day=96, seed=42):
    """
    Generate 14 days of 15-minute multi-sensor telemetry (1,344 steps x 48 links x 3 features:
    flow q, speed v, occupancy o) with realistic noise and packet-drop outages.
    Returns true arrays, noisy observed arrays, missing mask, graph metadata, and OD demands.
    """
    rng = np.random.default_rng(seed)
    G = build_urban_grid()
    od_pairs = get_od_pairs()
    path_dict = precompute_k_paths(G, od_pairs, K=5)

    n_steps = n_days * steps_per_day
    n_edges = G.number_of_edges()

    t0 = np.zeros(n_edges)
    cap = np.zeros(n_edges)
    length = np.zeros(n_edges)
    v_free = np.zeros(n_edges)
    for u, v, data in G.edges(data=True):
        eid = data["eid"]
        t0[eid] = data["t0"]
        cap[eid] = data["capacity"]
        length[eid] = data["length"]
        v_free[eid] = data["v_free"]

    q_true = np.zeros((n_steps, n_edges))
    v_true = np.zeros((n_steps, n_edges))
    o_true = np.zeros((n_steps, n_edges))
    all_demands = np.zeros((n_steps, len(od_pairs)))

    noise_state = None
    for t in range(n_steps):
        demands, noise_state = compute_od_demands(t, steps_per_day, rng, noise_state)
        all_demands[t] = demands

        # Capacity disruption incident on link 18 & 19 (central corridor) on Day 12 afternoon
        day = t // steps_per_day
        tod = t % steps_per_day
        cap_eff = cap.copy()
        if day == 12 and 68 <= tod <= 74:
            cap_eff[18] *= 0.60
            cap_eff[19] *= 0.60

        flows = logit_sue_flows(demands, path_dict, t0, cap_eff, n_edges)
        # Temporal inertia (residual queue carryover ~10%)
        if t > 0:
            flows = 0.88 * flows + 0.12 * q_true[t - 1]
        tt = bpr_travel_time(flows, t0, cap_eff)
        speeds = 60.0 * length / tt
        # Jam density k_jam ~ 115 veh/km (2 lanes) -> occupancy o in [0, 1]
        k_density = flows / np.maximum(speeds, 5.0)
        occ = np.clip(k_density / 115.0, 0.01, 0.98)

        q_true[t] = flows
        v_true[t] = speeds
        o_true[t] = occ

    # Add realistic Gaussian sensor noise
    q_obs = np.maximum(0.0, q_true + rng.normal(0.0, 16.0, size=q_true.shape))
    v_obs = np.clip(v_true + rng.normal(0.0, 1.5, size=v_true.shape), 5.0, 75.0)
    o_obs = np.clip(o_true + rng.normal(0.0, 0.012, size=o_true.shape), 0.005, 0.99)

    # Simulate packet drops (4% isolated) + 3 bursts of 4-step outages
    missing_mask = rng.random(q_obs.shape) < 0.04
    for _ in range(12):
        e_id = rng.integers(0, n_edges)
        t_start = rng.integers(10, n_steps - 10)
        missing_mask[t_start:t_start + 4, e_id] = True

    q_obs[missing_mask] = np.nan
    v_obs[missing_mask] = np.nan
    o_obs[missing_mask] = np.nan

    return {
        "G": G,
        "od_pairs": od_pairs,
        "path_dict": path_dict,
        "t0": t0,
        "cap": cap,
        "length": length,
        "v_free": v_free,
        "q_true": q_true,
        "v_true": v_true,
        "o_true": o_true,
        "q_obs": q_obs,
        "v_obs": v_obs,
        "o_obs": o_obs,
        "missing_mask": missing_mask,
        "all_demands": all_demands,
        "n_days": n_days,
        "steps_per_day": steps_per_day,
    }


if __name__ == "__main__":
    data = generate_telemetry_dataset()
    print("Steps:", data["q_true"].shape[0], "Edges:", data["q_true"].shape[1])
    print("Mean/Max/Std Flow (veh/h):",
          round(data["q_true"].mean(), 2),
          round(data["q_true"].max(), 2),
          round(data["q_true"].std(), 2))
    print("Missing rate:", round(data["missing_mask"].mean() * 100, 2), "%")
