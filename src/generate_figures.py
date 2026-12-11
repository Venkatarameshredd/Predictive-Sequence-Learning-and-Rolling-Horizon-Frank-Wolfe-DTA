"""
generate_figures.py
Generates 9 clean, publication-grade 300-DPI figures directly from verified
experimental outputs (results.json, arrays.npz) and exact network topology.
Zero overlapping labels, zero AI-garbled diagrams, exact metric consistency.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

try:
    from .network_sim import build_urban_grid
except ImportError:
    from network_sim import build_urban_grid

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

with open(RES_DIR / "results.json", "r", encoding="utf-8") as f:
    res = json.load(f)
arr = np.load(RES_DIR / "arrays.npz")


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 3.75))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    ax.text(5.25, 3.92, "Closed-Loop Predictive Dynamic Traffic Management Architecture",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1a2634")

    boxes = [
        (0.25, 1.55, 1.75, 1.65, "#e8f1fa", "#2b6cb0", "1. Telemetry Ingestion",
         "IoT Loop / Probe Feeds\n(q_e, v_e, o_e) at 15-min\ninterval; packet-drop\nflags & Kafka buffer"),
        (2.30, 1.55, 1.85, 1.65, "#edf7ed", "#2f855a", "2. Filter & Scaling",
         "1D Kalman Denoising\n+ PCHIP Spline (>3 steps)\nTrain-fitted per-link\nMin-Max + (sin t, cos t)"),
        (4.45, 1.55, 1.90, 1.65, "#fff7e6", "#c05621", "3. Stacked Kalman-LSTM",
         "LSTM(5->48) + Dropout\n+ LSTM(48->24) + Skip\n17,814 params; outputs\n[q_hat, o_hat] at 15/30/60m"),
        (6.65, 1.55, 1.90, 1.65, "#f5effa", "#6b46c1", "4. Frank-Wolfe DTA",
         "Convex BPR + Balance\n+ Occupancy Objective\nSimplicial AON over K=5\nloop-free Yen paths"),
        (8.85, 1.55, 1.45, 1.65, "#fdeeee", "#c53030", "5. Actuation",
         "Multi-path splits\ntheta*_rp via RSU\ngRPC/REST API\nto eta% guided fleet"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                               facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center",
                fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center",
                fontsize=7.6, color="#222222", linespacing=1.35)

    arrow_xs = [(2.03, 2.27), (4.18, 4.42), (6.38, 6.62), (8.58, 8.82)]
    for x1, x2 in arrow_xs:
        ax.annotate("", xy=(x2, 2.38), xytext=(x1, 2.38),
                    arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#334155"))

    # Closed-loop feedback path (explicit polyline around the outside of fb_box)
    fb_box = FancyBboxPatch((2.35, 0.25), 5.80, 0.72, boxstyle="round,pad=0.04,rounding_size=0.08",
                            facecolor="#f8fafc", edgecolor="#475569", linewidth=1.2, linestyle="--", zorder=2)
    ax.add_patch(fb_box)
    ax.text(5.25, 0.61,
            "Closed-Loop Urban Road Network G(V, E)\nRealized BPR flows f_real = f_bg + f_guided -> Next-epoch state (q, v, o)",
            ha="center", va="center", fontsize=7.8, color="#1e293b", fontweight="bold", linespacing=1.35, zorder=4)

    # Right box -> down to y=0.61 -> left to fb_box right edge (x=8.20)
    ax.plot([9.58, 9.58], [1.50, 0.61], color="#475569", lw=1.5, zorder=1)
    ax.annotate("", xy=(8.20, 0.61), xytext=(9.58, 0.61),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#475569"), zorder=1)
    # fb_box left edge (x=2.30) -> left to x=1.12 -> up into Box 1
    ax.plot([2.30, 1.12], [0.61, 0.61], color="#475569", lw=1.5, zorder=1)
    ax.annotate("", xy=(1.12, 1.50), xytext=(1.12, 0.61),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#475569"), zorder=1)

    plt.tight_layout(pad=0.3)
    plt.savefig(FIG_DIR / "fig1_system_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_lstm_anatomy():
    fig, ax = plt.subplots(figsize=(9.6, 3.85))
    ax.set_xlim(0, 9.6)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    ax.text(4.8, 4.02, "Compact Residual Stacked LSTM Architecture (17,814 Parameters)",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1a2634")

    # Left panel: LSTM cell equations
    cell_box = FancyBboxPatch((0.25, 0.35), 4.45, 3.35, boxstyle="round,pad=0.06,rounding_size=0.10",
                              facecolor="#f8fafc", edgecolor="#334155", linewidth=1.4)
    ax.add_patch(cell_box)
    ax.text(2.47, 3.45, "Recurrent Cell Gate Pathways (Step t)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#1e3a8a")

    # Cell state line
    ax.plot([0.55, 4.40], [2.95, 2.95], color="#0f172a", lw=2.0)
    ax.text(0.42, 2.95, r"$C_{t-1}$", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(4.53, 2.95, r"$C_t$", ha="center", va="center", fontsize=9, fontweight="bold")

    # Gates
    gate_specs = [
        (1.05, 1.70, "#dbeafe", "#2563eb", "Forget\n" + r"$\sigma(f_t)$"),
        (2.05, 1.70, "#fef3c7", "#d97706", "Input\n" + r"$\sigma(i_t)$"),
        (3.00, 1.70, "#dcfce7", "#16a34a", "Cand.\n" + r"$\tanh(\tilde{C}_t)$"),
        (3.95, 1.70, "#f3e8ff", "#7c3aed", "Output\n" + r"$\sigma(o_t)$"),
    ]
    for gx, gy, fc, ec, lbl in gate_specs:
        b = FancyBboxPatch((gx - 0.38, gy - 0.32), 0.76, 0.64, boxstyle="round,pad=0.03,rounding_size=0.06",
                           facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax.add_patch(b)
        ax.text(gx, gy, lbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111827")
        ax.annotate("", xy=(gx, 2.86), xytext=(gx, gy + 0.34),
                    arrowprops=dict(arrowstyle="->", lw=1.2, color=ec))

    # Input bar
    ax.plot([0.55, 4.40], [0.92, 0.92], color="#475569", lw=1.5)
    for gx in [1.05, 2.05, 3.00, 3.95]:
        ax.annotate("", xy=(gx, 1.36), xytext=(gx, 0.92),
                    arrowprops=dict(arrowstyle="->", lw=1.1, color="#475569"))
    ax.text(2.47, 0.62, r"Input $x_t = [q_t, v_t, o_t, \sin(\omega t), \cos(\omega t)]^T \in \mathbb{R}^5$ & $h_{t-1}$",
            ha="center", va="center", fontsize=8.0, color="#1e293b")

    # Right panel: Stacked pipeline with residual skip
    stack_box = FancyBboxPatch((5.00, 0.35), 4.35, 3.35, boxstyle="round,pad=0.06,rounding_size=0.10",
                               facecolor="#ffffff", edgecolor="#334155", linewidth=1.4)
    ax.add_patch(stack_box)
    ax.text(7.17, 3.45, "Two-Layer Stacked Residual Pipeline", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#9a3412")

    layers = [
        (5.78, 2.82, 3.12, 0.36, "#f1f5f9", "#475569", "Input Window (T=12, d=5)"),
        (5.78, 2.30, 3.12, 0.38, "#e0f2fe", "#0369a1", "LSTM Layer 1 (48 units, 10,560 params)"),
        (5.78, 1.80, 3.12, 0.34, "#fef9c3", "#a16207", "Interleaved Dropout (p = 0.15)"),
        (5.78, 1.28, 3.12, 0.38, "#e0f2fe", "#0369a1", "LSTM Layer 2 (24 units, 7,104 params)"),
        (5.78, 0.76, 3.12, 0.38, "#dcfce7", "#15803d", "Linear Head (24->6, 150 params) + Skip"),
    ]
    for lx, ly, lw, lh, fc, ec, txt in layers:
        b = FancyBboxPatch((lx, ly), lw, lh, boxstyle="round,pad=0.02,rounding_size=0.05",
                           facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(b)
        ax.text(lx + lw / 2, ly + lh / 2, txt, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0f172a")

    for ly_top, ly_bot in [(2.82, 2.68), (2.30, 2.14), (1.80, 1.66), (1.28, 1.14)]:
        ax.annotate("", xy=(7.34, ly_bot), xytext=(7.34, ly_top),
                    arrowprops=dict(arrowstyle="->", lw=1.3, color="#334155"))

    # Residual skip arrow
    ax.annotate("", xy=(5.74, 0.95), xytext=(5.74, 3.00),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#dc2626",
                                connectionstyle="arc3,rad=0.14", linestyle="--"))
    ax.text(5.28, 1.98, "Residual\nSkip\n" + r"$(q_t, o_t)$", ha="center", va="center",
            fontsize=7.2, color="#dc2626", fontweight="bold")
    ax.text(7.34, 0.50, r"Output: $[\hat{q}(t+1,2,4),\; \hat{o}(t+1,2,4)] \in \mathbb{R}^6$",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color="#15803d")

    plt.tight_layout(pad=0.3)
    plt.savefig(FIG_DIR / "fig2_lstm_cell_anatomy.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_road_network():
    G = build_urban_grid()
    fig, ax = plt.subplots(figsize=(6.6, 4.75))

    pos = {n: G.nodes[n]["pos"] for n in G.nodes()}
    cap_colors = {1400.0: "#dc2626", 1200.0: "#2563eb", 1000.0: "#64748b"}
    cap_widths = {1400.0: 2.3, 1200.0: 1.7, 1000.0: 1.2}

    for u, v, d in G.edges(data=True):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        # Offset slightly to show bidirectional one-way links cleanly
        dx, dy = x2 - x1, y2 - y1
        norm = np.hypot(dx, dy)
        ox, oy = -dy / norm * 0.045, dx / norm * 0.045
        arr_patch = FancyArrowPatch(
            (x1 + ox + 0.14 * dx, y1 + oy + 0.14 * dy),
            (x2 + ox - 0.14 * dx, y2 + oy - 0.14 * dy),
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=cap_colors[d["capacity"]],
            linewidth=cap_widths[d["capacity"]],
            alpha=0.85,
        )
        ax.add_patch(arr_patch)

    for n, (x, y) in pos.items():
        r, c = G.nodes[n]["row"], G.nodes[n]["col"]
        is_cbd = (r in (1, 2) and c in (1, 2))
        fc = "#fef08a" if is_cbd else "#e2e8f0"
        ec = "#b45309" if is_cbd else "#334155"
        circ = plt.Circle((x, y), 0.145, facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=4)
        ax.add_patch(circ)
        ax.text(x, y, f"$V_{{{n}}}$", ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=5)

    legend_handles = [
        mpatches.Patch(color="#dc2626", label="CBD Core Corridor (C = 1,400 veh/h, L = 0.90 km)"),
        mpatches.Patch(color="#2563eb", label="Secondary Arterial (C = 1,200 veh/h, L = 1.15 km)"),
        mpatches.Patch(color="#64748b", label="Outer Feeder Link (C = 1,000 veh/h, L = 1.40 km)"),
        mpatches.Patch(facecolor="#fef08a", edgecolor="#b45309", label="Central Business District (CBD) Junction"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.04),
              ncol=2, frameon=True, fontsize=7.8)
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(-0.35, 3.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("16-Intersection, 48-Directed-Link Urban Arterial Grid G = (V, E)", pad=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_road_network.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_telematics():
    q_true = arr["q_true"]
    q_obs = arr["q_obs"]
    q_clean = arr["q_clean"]
    v_true = arr["v_true"]
    o_true = arr["o_true"]

    # Show 7 days (672 steps = 168 hours) across 3 representative link classes
    hours = np.arange(672) * 0.25
    # Pick high-flow CBD link (eid 18), secondary arterial (eid 12), outer feeder (eid 0)
    fig, axes = plt.subplots(3, 1, figsize=(9.4, 4.45), sharex=True)

    axes[0].plot(hours, q_true[:672, 18], label="Outer-CBD Link 18", color="#dc2626", lw=1.3)
    axes[0].plot(hours, q_true[:672, 12], label="Secondary Arterial Link 12", color="#2563eb", lw=1.2)
    axes[0].plot(hours, q_true[:672, 0], label="Outer Feeder Link 0", color="#059669", lw=1.1)
    axes[0].set_ylabel("Flow (veh/h)")
    axes[0].set_title("Seven-Day Multi-Sensor Urban Telemetry Dynamics (15-Min Resolution)", pad=24)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=8.0)
    axes[0].grid(alpha=0.25)

    axes[1].plot(hours, v_true[:672, 18], label="CBD Speed", color="#dc2626", lw=1.2)
    axes[1].plot(hours, v_true[:672, 12], label="Arterial Speed", color="#2563eb", lw=1.2)
    axes[1].set_ylabel("Speed (km/h)")
    axes[1].legend(loc="lower right", ncol=2, frameon=True)
    axes[1].grid(alpha=0.25)

    # Panel 3: Kalman + PCHIP denoising on raw noisy Link 18 (Day 2 zoom: hours 24-48)
    sl = slice(96, 192)
    h_zoom = np.arange(96, 192) * 0.25
    axes[2].plot(hours, o_true[:672, 18] * 100.0, label="CBD Occupancy (%)", color="#7c3aed", lw=1.2)
    axes[2].set_ylabel("Occupancy (%)")
    axes[2].set_xlabel("Elapsed Time (Hours from Day 1, 00:00)")
    axes[2].legend(loc="upper right", frameon=True)
    axes[2].grid(alpha=0.25)

    # Inset showing Kalman + PCHIP denoising on noisy/missing observations
    ax_in = axes[0].inset_axes([0.05, 0.50, 0.27, 0.44])
    ax_in.plot(h_zoom[:32], q_true[96:128, 18], "k-", lw=1.2, label="True")
    ax_in.scatter(h_zoom[:32], q_obs[96:128, 18], s=8, color="#94a3b8", label="Noisy")
    ax_in.plot(h_zoom[:32], q_clean[96:128, 18], color="#dc2626", lw=1.1, ls="--", label="Kalman")
    ax_in.set_title("Kalman + PCHIP Denoise", fontsize=7.2, pad=2)
    ax_in.tick_params(labelsize=6.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_telematics_profiles.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_conv_and_fit():
    tr_loss = arr["prop_tr_loss"]
    val_loss = arr["prop_val_loss"]
    y_true = arr["Y_te_q_true"][:, :, 1].ravel()
    y_pred = arr["prop_q"][:, :, 1].ravel()
    r2_val = res["models"]["Proposed Kalman-LSTM"]["30m"]["R2"]
    mae_val = res["models"]["Proposed Kalman-LSTM"]["30m"]["MAE"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.55))

    epochs = np.arange(1, len(tr_loss) + 1)
    ax1.plot(epochs, tr_loss, "-o", markersize=3, color="#2563eb", lw=1.6, label="Training MSE")
    ax1.plot(epochs, val_loss, "--s", markersize=3, color="#dc2626", lw=1.6, label="Validation MSE")
    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Normalized MSE Loss (Log Scale)")
    ax1.set_title("(a) Stacked Kalman-LSTM Convergence")
    ax1.legend(frameon=True)
    ax1.grid(alpha=0.25)

    # Subsample 2,500 test points cleanly for readable scatter
    rng = np.random.default_rng(1)
    idx = rng.choice(len(y_true), size=min(2500, len(y_true)), replace=False)
    ax2.scatter(y_true[idx], y_pred[idx], s=7, alpha=0.35, color="#0284c7", edgecolors="none", label="Test Predictions")
    lim_max = max(float(y_true.max()), float(y_pred.max())) * 1.03
    ax2.plot([0, lim_max], [0, lim_max], "r--", lw=1.5, label="Ideal Fit (y = x)")
    slope, intercept = np.polyfit(y_true, y_pred, 1)
    xs = np.linspace(0, lim_max, 100)
    ax2.plot(xs, slope * xs + intercept, "g-", lw=1.3, label=f"OLS Fit (m={slope:.3f}, R²={r2_val:.4f})")
    ax2.set_xlabel("Observed Ground-Truth Flow (veh/h)")
    ax2.set_ylabel("30-Min Forecasted Flow (veh/h)")
    ax2.set_title(f"(b) Regression Alignment (MAE = {mae_val:.2f} veh/h)")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_convergence_and_fit.png", bbox_inches="tight")
    plt.close(fig)


def make_fig6_tracking_and_residuals():
    t_te = arr["t_te"]
    y_true = arr["Y_te_q_true"][:, 18, 1]  # Link 18 (CBD corridor), 30-min horizon
    y_pred = arr["prop_q"][:, 18, 1]

    # Take first 96 test steps (24 hours of Day 12)
    steps = min(96, len(y_true))
    hours = np.arange(steps) * 0.25
    all_err = (arr["Y_te_q_true"][:, :, 1] - arr["prop_q"][:, :, 1]).ravel()
    sigma_link = float(np.std(arr["Y_te_q_true"][:, 18, 1] - arr["prop_q"][:, 18, 1]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.55))

    ax1.plot(hours, y_true[:steps], "k-", lw=1.6, label="Ground Truth (Link 18)")
    ax1.plot(hours, y_pred[:steps], color="#ea580c", lw=1.4, ls="--", label="Kalman-LSTM 30-Min Forecast")
    ax1.fill_between(hours, np.maximum(0, y_pred[:steps] - 1.96 * sigma_link),
                     y_pred[:steps] + 1.96 * sigma_link, color="#fdba74", alpha=0.35, label="95% Empirical Band")
    ax1.set_ylim(0, float(max(y_true[:steps].max(), y_pred[:steps].max())) * 1.18)
    ax1.set_xlabel("Test Day Elapsed Hours (00:00 - 24:00)")
    ax1.set_ylabel("Traffic Flow (veh/h)")
    ax1.set_title("(a) 24-Hour Corridor Surge Tracking (Link 18)")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(alpha=0.25)

    # Residual histogram across all 48 test links (30-min)
    mu_e = float(np.mean(all_err))
    sd_e = float(np.std(all_err))
    clipped = all_err[(all_err >= -120) & (all_err <= 120)]
    ax2.hist(clipped, bins=45, density=True, color="#3b82f6", alpha=0.65, edgecolor="white", label="Residuals")
    xs = np.linspace(-120, 120, 200)
    gauss = (1.0 / (sd_e * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - mu_e) / sd_e) ** 2)
    ax2.plot(xs, gauss, "r-", lw=1.6, label=f"Normal Fit ($\\mu$={mu_e:+.2f}, $\\sigma$={sd_e:.1f})")
    ax2.axvline(0.0, color="#0f172a", ls=":", lw=1.1)
    ax2.set_xlabel("Forecast Error $y - \\hat{y}$ (veh/h)")
    ax2.set_ylabel("Density")
    ax2.set_title("(b) 30-Min Test Residual Distribution (All 48 Links)")
    ax2.legend(frameon=True)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_tracking_and_residuals.png", bbox_inches="tight")
    plt.close(fig)


def make_fig7_fw_and_routing():
    fw_hist = np.array(res["routing"]["predictive_fw"]["fw_history"])
    iters = fw_hist[:, 0]
    phi_vals = fw_hist[:, 1]
    rel_gaps = fw_hist[:, 3] * 100.0  # percent

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.55))

    ax1.plot(iters, rel_gaps, "-o", markersize=3.5, color="#6b46c1", lw=1.7, label="Relative Duality Gap (%)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Frank-Wolfe Iteration $m$")
    ax1.set_ylabel("Relative Duality Gap $G^{(m)}/\\Phi$ (%)")
    ax1.set_title("(a) Frank-Wolfe Duality Gap Convergence (Peak Hour)")
    ax1.grid(alpha=0.25)
    ax1_r = ax1.twinx()
    ax1_r.plot(iters, phi_vals / 1000.0, "--s", markersize=3.0, color="#0f766e", lw=1.3, label="Objective $\\Phi$ ($\\times 10^3$)")
    ax1_r.set_ylabel("System Objective $\\Phi$ ($\\times 10^3$)", color="#0f766e")
    ax1_r.spines["top"].set_visible(False)

    modes = [
        ("unguided_sue", "Unguided\nSUE", "#64748b"),
        ("static_sp", "Static\nShortest", "#f59e0b"),
        ("myopic_greedy", "Myopic\nGreedy", "#dc2626"),
        ("reactive_fw", "Reactive\nFW", "#0284c7"),
        ("predictive_fw", "Predictive\nFW (Prop.)", "#16a34a"),
        ("oracle_fw", "Oracle\nFW", "#1e3a8a"),
    ]
    labels = [m[1] for m in modes]
    delays = [res["routing"][m[0]]["avg_delay_min"] for m in modes]
    peak_vcs = [res["routing"][m[0]]["peak_max_vc"] for m in modes]
    colors = [m[2] for m in modes]

    x = np.arange(len(modes))
    bars = ax2.bar(x, delays, width=0.55, color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.7)
    for b, d_val, vc_val in zip(bars, delays, peak_vcs):
        ax2.text(b.get_x() + b.get_width() / 2, d_val + 0.012, f"{d_val:.3f}m\n(V/C {vc_val:.2f})",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylim(0, max(delays) * 1.25)
    ax2.set_ylabel("Average Congestion Delay per Trip (min)")
    ax2.set_title("(b) Closed-Loop Policy Comparison (70% Adoption)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_fw_and_routing.png", bbox_inches="tight")
    plt.close(fig)


def make_fig8_penetration_and_ablation():
    sweep = res["penetration_sweep"]
    pens = [p["penetration_pct"] for p in sweep]
    peak_red = [p["peak_reduction_pct"] for p in sweep]
    mid_red = [p["mid_reduction_pct"] for p in sweep]
    all_delay = [p["all_delay_min"] for p in sweep]
    base_all = all_delay[0]
    all_red = [(base_all - d) / base_all * 100.0 for d in all_delay]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.55))

    ax1.plot(pens, peak_red, "-o", markersize=4, color="#dc2626", lw=1.8, label="Peak Congestion Windows")
    ax1.plot(pens, all_red, "-s", markersize=4, color="#2563eb", lw=1.7, label="24h Network Average")
    ax1.plot(pens, mid_red, "--^", markersize=4, color="#16a34a", lw=1.4, label="Midday Regime")
    ax1.axhline(0, color="#64748b", lw=0.9, ls=":")
    ax1.set_xlabel("Connected Routing Penetration Rate $\\eta$ (%)")
    ax1.set_ylabel("Delay Reduction vs. Unguided SUE (%)")
    ax1.set_title("(a) Congestion Reduction vs. Fleet Adoption")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(alpha=0.25)

    ab_keys = [
        ("Full Framework (Proposed)", "Proposed"),
        ("Variant A (w/o Dropout, p=0)", "No Dropout"),
        ("Variant B (Single Layer)", "1-Layer LSTM"),
        ("Variant C (Global Scaling)", "Global Norm"),
        ("Variant D (w/o Kalman Filter)", "No Kalman"),
        ("Variant E (Myopic Shortest Path)", "Myopic SP"),
        ("Variant F (Unguided SUE Baseline)", "Unguided SUE"),
    ]
    # Handle exact key lookup safely
    key_map = {
        "Full Framework (Proposed)": "Full Framework (Proposed)",
        "No Dropout": "Variant A (w/o Dropout, p=0)",
        "1-Layer LSTM": "Variant B (Single LSTM Layer)",
        "Global Norm": "Variant C (Global Scaling)",
        "No Kalman": "Variant D (w/o Kalman Filter)",
        "Myopic SP": "Variant E (Myopic Shortest Path)",
        "Unguided": "Variant F (Unguided SUE Baseline)",
    }
    lbls = ["Proposed", "No Dropout", "1-Layer", "Global Norm", "No Kalman", "Myopic SP", "Unguided"]
    full_keys = [
        "Full Framework (Proposed)",
        "Variant A (w/o Dropout, p=0)",
        "Variant B (Single LSTM Layer)",
        "Variant C (Global Scaling)",
        "Variant D (w/o Kalman Filter)",
        "Variant E (Myopic Shortest Path)",
        "Variant F (Unguided SUE Baseline)",
    ]
    maes = [res["ablations"][k]["MAE_30m"] for k in full_keys]
    dels = [res["ablations"][k]["avg_delay_min"] for k in full_keys]

    x = np.arange(len(lbls))
    w = 0.36
    h1 = ax2.bar(x - w / 2, maes, width=w, color="#2563eb", alpha=0.88, label="30-Min MAE (veh/h)")
    ax2.set_ylabel("30-Min Forecast MAE (veh/h)", color="#2563eb")
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, rotation=22, ha="right", fontsize=7.8)
    ax2.set_ylim(0, max(maes) * 1.28)
    ax2.grid(axis="y", alpha=0.25)

    ax2_r = ax2.twinx()
    h2 = ax2_r.bar(x + w / 2, dels, width=w, color="#ea580c", alpha=0.88, label="Avg Delay (min)")
    ax2_r.set_ylabel("Avg Congestion Delay (min)", color="#ea580c")
    ax2_r.set_ylim(0, max(dels) * 1.28)
    ax2_r.spines["top"].set_visible(False)
    ax2.legend([h1, h2], ["30-Min MAE (veh/h)", "Avg Delay (min)"], loc="upper left", ncol=2, frameon=True, fontsize=7.6)
    ax2.set_title("(b) Component Ablation: Forecast vs. Routing Delay")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig8_penetration_and_ablation.png", bbox_inches="tight")
    plt.close(fig)


def make_fig9_sensitivity_and_latency():
    sens = res["sensitivity"]
    mu_vals = sorted(list({s["mu"] for s in sens}))
    beta_vals = sorted(list({s["beta"] for s in sens}))
    mat = np.zeros((len(beta_vals), len(mu_vals)))
    for s in sens:
        i = beta_vals.index(s["beta"])
        j = mu_vals.index(s["mu"])
        mat[i, j] = s["avg_delay_min"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.55))

    im = ax1.imshow(mat, cmap="viridis_r", aspect="auto", origin="lower")
    ax1.set_xticks(np.arange(len(mu_vals)))
    ax1.set_xticklabels([str(m) for m in mu_vals])
    ax1.set_yticks(np.arange(len(beta_vals)))
    ax1.set_yticklabels([str(b) for b in beta_vals])
    ax1.set_xlabel("Load-Balancing Penalty $\\mu$")
    ax1.set_ylabel("Occupancy Penalty $\\beta$")
    ax1.set_title("(a) Avg Delay (min) Sensitivity over $(\\mu, \\beta)$")
    for i in range(len(beta_vals)):
        for j in range(len(mu_vals)):
            ax1.text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center",
                     color="white" if mat[i, j] > mat.mean() else "black", fontsize=6.6)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Avg Delay (min)")

    # Latency & actuator budget breakdown
    blat = res["profiling"]["batch_latency_lstm"]
    bszs = [int(k) for k in blat.keys()]
    means = [blat[k]["mean_ms"] for k in blat.keys()]
    p95s = [blat[k]["p95_ms"] for k in blat.keys()]
    fw_ms = res["profiling"]["fw_mean_solve_ms"]

    ax2.plot(bszs, means, "-o", color="#2563eb", lw=1.7, label="LSTM Mean Latency (ms)")
    ax2.plot(bszs, p95s, "--s", color="#7c3aed", lw=1.4, label="LSTM P95 Latency (ms)")
    ax2.axhline(fw_ms, color="#ea580c", ls="-.", lw=1.5, label=f"Frank-Wolfe DTA Step ({fw_ms:.2f} ms)")
    ax2.axhline(50.0, color="#16a34a", ls=":", lw=1.7, label="Real-Time Actuation Budget (50.0 ms)")
    ax2.set_yscale("log")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(bszs)
    ax2.set_xticklabels([str(b) for b in bszs])
    ax2.set_ylim(0.3, 100.0)
    ax2.set_xlabel("Batch Size (Number of Road Links)")
    ax2.set_ylabel("Execution Latency (ms, Log Scale)")
    ax2.set_title("(b) CPU Inference & DTA Solver Latency Scaling")
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.52), frameon=True, fontsize=7.5)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig9_sensitivity_and_latency.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_lstm_anatomy()
    make_fig3_road_network()
    make_fig4_telematics()
    make_fig5_conv_and_fit()
    make_fig6_tracking_and_residuals()
    make_fig7_fw_and_routing()
    make_fig8_penetration_and_ablation()
    make_fig9_sensitivity_and_latency()
    print("Generated all 9 figures in:", FIG_DIR)
