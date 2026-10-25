#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
APS-style Figure 1 for the manuscript
Physically consistent with:
    U(x; h) = J2 x^2 + J4 x^4 - h x
with J2 = J4 = 1 (strictly convex single-well potential)

Panel (a): symmetric and driven single-well potentials
Panel (b): reset-and-read Langevin dynamics in time domain
"""

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# ============================================================
# Global APS / PRE style
# ============================================================
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,

    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,

    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,

    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# ============================================================
# Output directory
# ============================================================
OUTDIR = "figure1_aps_outputs_refined"
os.makedirs(OUTDIR, exist_ok=True)

# ============================================================
# Color palette (clean, publication-friendly)
# ============================================================
C_BLUE      = "#1f4e79"   # ensemble mean / driven potential
C_LIGHTBLUE = "#9ecae1"   # uncertainty band
C_GRAY      = "#7f7f7f"   # reference potential / background
C_BLACK     = "#222222"   # deterministic relaxation
C_RED       = "#c23b22"   # driven minimum
C_GREEN     = "#2e8b57"   # sample trajectory A
C_ORANGE    = "#d17c00"   # sample trajectory B
C_PURPLE    = "#7a4fa3"   # sample trajectory C
C_BGTRAJ    = "#cfcfcf"   # background trajectories
C_READOUT   = "#666666"   # readout time vertical line

# ============================================================
# Physical parameters (manuscript-consistent)
# ============================================================
J2 = 1.0
J4 = 1.0
mu = 1.0
kBT = 0.10
tf = 1.0
dt = 1e-3

h_ref = 0.0
h_drv = 0.8

SEED = 20260609
rng = np.random.default_rng(SEED)

# ============================================================
# Model functions
# ============================================================
def potential(x, h, J2=J2, J4=J4):
    x = np.asarray(x)
    return J2 * x**2 + J4 * x**4 - h * x

def dU_dx(x, h, J2=J2, J4=J4):
    x = np.asarray(x)
    return 2.0 * J2 * x + 4.0 * J4 * x**3 - h

def stationary_point(h):
    """
    Unique stationary point of strictly convex potential:
        4 J4 x^3 + 2 J2 x - h = 0
    """
    coeffs = [4.0 * J4, 0.0, 2.0 * J2, -h]
    roots = np.roots(coeffs)
    real_roots = roots[np.isclose(roots.imag, 0.0, atol=1e-12)].real
    if len(real_roots) != 1:
        raise RuntimeError(f"Expected exactly one real root, got {roots}")
    return float(real_roots[0])

def simulate_ensemble(n_traj=96, x0=0.0, h=h_drv, tf=tf, dt=dt, mu=mu, kBT=kBT, seed=SEED):
    n_steps = int(round(tf / dt))
    if not np.isclose(n_steps * dt, tf, atol=1e-12):
        raise ValueError("tf/dt must be an integer.")

    rng_local = np.random.default_rng(seed)
    t = np.linspace(0.0, tf, n_steps + 1)
    X = np.empty((n_traj, n_steps + 1), dtype=float)
    X[:, 0] = x0

    noise_scale = np.sqrt(2.0 * mu * kBT * dt)

    for n in range(n_steps):
        drift = -mu * dU_dx(X[:, n], h)
        X[:, n + 1] = X[:, n] + drift * dt + noise_scale * rng_local.standard_normal(n_traj)

    return t, X

def simulate_deterministic(x0=0.0, h=h_drv, tf=tf, dt=dt, mu=mu):
    n_steps = int(round(tf / dt))
    t = np.linspace(0.0, tf, n_steps + 1)
    x = np.empty(n_steps + 1, dtype=float)
    x[0] = x0

    for n in range(n_steps):
        drift = -mu * dU_dx(x[n], h)
        x[n + 1] = x[n] + drift * dt

    return t, x

# ============================================================
# Plot helpers
# ============================================================
def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)

def add_panel_label(ax, label):
    ax.text(
        -0.12, 1.04, label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left", va="bottom"
    )

def save_all_formats(fig, basename):
    fig.savefig(os.path.join(OUTDIR, f"{basename}.png"))
    fig.savefig(os.path.join(OUTDIR, f"{basename}.pdf"))
    fig.savefig(os.path.join(OUTDIR, f"{basename}.eps"))

# ============================================================
# Panel (a): Potential landscape
# ============================================================
def draw_panel_a(ax):
    x = np.linspace(-1.15, 1.15, 900)

    U_ref = potential(x, h_ref)
    U_drv = potential(x, h_drv)

    x_ref_star = stationary_point(h_ref)
    x_drv_star = stationary_point(h_drv)

    ax.plot(
        x, U_ref,
        color=C_GRAY, lw=1.8, ls="--",
        label=r"$h=0$ (symmetric reference)"
    )
    ax.plot(
        x, U_drv,
        color=C_BLUE, lw=2.0, ls="-",
        label=r"$h(\mathbf{I})>0$ (driven, tilted)"
    )

    # minima markers
    ax.scatter(
        [x_ref_star, x_drv_star],
        [potential(x_ref_star, h_ref), potential(x_drv_star, h_drv)],
        s=24,
        color=[C_GRAY, C_BLUE],
        zorder=4
    )

    ax.set_xlabel(r"State coordinate $x$")
    ax.set_ylabel(r"Onsite potential $U(x;h)$")

    ax.set_xlim(-1.15, 1.15)

    ymin = min(U_ref.min(), U_drv.min())
    ymax = max(U_ref.max(), U_drv.max())
    pad = 0.08 * (ymax - ymin)
    ax.set_ylim(ymin - pad, ymax + pad)

    # clean schematic style: no numeric ticks
    ax.set_xticks([])
    ax.set_yticks([])

    clean_axes(ax)
    add_panel_label(ax, "(a)")

    ax.legend(
        loc="upper center",
        frameon=False,
        handlelength=2.4,
        borderpad=0.2
    )

# ============================================================
# Panel (b): Time-domain response
# ============================================================
def draw_panel_b(ax):
    t, X = simulate_ensemble(n_traj=96, x0=0.0, h=h_drv, tf=tf, dt=dt, mu=mu, kBT=kBT, seed=SEED)
    t_det, x_det = simulate_deterministic(x0=0.0, h=h_drv, tf=tf, dt=dt, mu=mu)

    x_star = stationary_point(h_drv)

    # background trajectories
    for i in range(X.shape[0]):
        ax.plot(t, X[i], color=C_BGTRAJ, lw=0.45, alpha=0.45, zorder=1)

    # representative trajectories (by endpoint quantiles)
    endpoints = X[:, -1]
    order = np.argsort(endpoints)
    q_indices = [
        order[int(0.15 * (len(order) - 1))],
        order[int(0.50 * (len(order) - 1))],
        order[int(0.85 * (len(order) - 1))]
    ]
    rep_colors = [C_GREEN, C_ORANGE, C_PURPLE]
    rep_labels = [
        "representative path A",
        "representative path B",
        "representative path C"
    ]

    for idx, c, lab in zip(q_indices, rep_colors, rep_labels):
        ax.plot(t, X[idx], color=c, lw=1.4, alpha=0.98, label=lab, zorder=3)

    # 10-90% band
    q10 = np.quantile(X, 0.10, axis=0)
    q90 = np.quantile(X, 0.90, axis=0)
    ax.fill_between(
        t, q10, q90,
        color=C_LIGHTBLUE, alpha=0.35,
        label="10–90% stochastic band",
        zorder=2
    )

    # ensemble mean
    mean_x = np.mean(X, axis=0)
    ax.plot(
        t, mean_x,
        color=C_BLUE, lw=2.2,
        label=r"ensemble mean $\langle x(t)\rangle$",
        zorder=4
    )

    # deterministic relaxation
    ax.plot(
        t_det, x_det,
        color=C_BLACK, lw=1.7, ls="--",
        label=r"deterministic relaxation ($k_BT=0$)",
        zorder=4
    )

    # unique driven minimum
    ax.axhline(
        x_star,
        color=C_RED, lw=1.3, ls=":",
        label=r"driven minimum $x^\star(\mathbf{I})$",
        zorder=2
    )

    # readout time
    ax.axvline(
        tf,
        color=C_READOUT, lw=1.0, ls=":",
        label=r"readout time $t_f$",
        zorder=2
    )

    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"State coordinate $x(t)$")

    ymin = min(np.min(q10), np.min(x_det), 0.0, x_star)
    ymax = max(np.max(q90), np.max(x_det), 0.0, x_star)
    pad = 0.10 * (ymax - ymin)
    ax.set_xlim(0.0, tf)
    ax.set_ylim(ymin - pad, ymax + pad)

    clean_axes(ax)
    add_panel_label(ax, "(b)")

    ax.legend(
        loc="upper left",
        ncol=2,
        frameon=False,
        columnspacing=0.9,
        handlelength=2.2,
        handletextpad=0.5,
        borderpad=0.2
    )

# ============================================================
# Individual figures
# ============================================================
def make_panel_a_figure():
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    draw_panel_a(ax)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.92, bottom=0.14)
    save_all_formats(fig, "fig1_a")
    plt.close(fig)

def make_panel_b_figure():
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    draw_panel_b(ax)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.14)
    save_all_formats(fig, "fig1_b")
    plt.close(fig)

# ============================================================
# Combined figure
# ============================================================
def make_combined_figure():
    fig = plt.figure(figsize=(10.8, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.18)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    draw_panel_a(ax1)
    draw_panel_b(ax2)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.14)
    save_all_formats(fig, "figure1_physical_mechanism_refined")
    plt.close(fig)

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # convexity check
    x_test = np.linspace(-2.0, 2.0, 1001)
    curvature = 2.0 * J2 + 12.0 * J4 * x_test**2
    if np.any(curvature <= 0.0):
        raise RuntimeError("Potential is not strictly convex.")

    print("Physics check:")
    print(f"  J2={J2}, J4={J4}")
    print("  d2U/dx2 = 2 J2 + 12 J4 x^2 > 0 for all x")
    print(f"  unique reference minimum = {stationary_point(h_ref):.8f}")
    print(f"  unique driven minimum    = {stationary_point(h_drv):.8f}")
    print("  single-well potential confirmed; no barrier crossing.\n")

    make_panel_a_figure()
    make_panel_b_figure()
    make_combined_figure()

    print("Saved files in:", OUTDIR)
    for name in [
        "fig1_a",
        "fig1_b",
        "figure1_physical_mechanism_refined"
    ]:
        print(f"  {name}.png")
        print(f"  {name}.pdf")
        print(f"  {name}.eps")
