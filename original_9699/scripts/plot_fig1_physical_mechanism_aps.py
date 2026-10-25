#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
APS/PRE-style Fig. 1 for the manuscript.

Physics:
    U(x;h) = J2*x^2 + J4*x^4 - h*x
with J2=J4=1. Hence
    d^2U/dx^2 = 2*J2 + 12*J4*x^2 > 0,
so the onsite potential is strictly convex and single-well.

Panel (a): symmetric reference potential and input-tilted driven potential.
Panel (b): actual reset-and-read Langevin trajectories in the time domain.

No barrier crossing and no arrows are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ============================================================
# APS / PRE-oriented plotting style
# ============================================================
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "STIXGeneral",
            "Times New Roman",
            "Times",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.35,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": False,
        "ytick.right": False,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    }
)


# ============================================================
# Muted publication palette
# ============================================================
C_REFERENCE = "#777777"
C_DRIVEN = "#1F5A99"

C_PATH_A = "#4C956C"
C_PATH_B = "#D17C2F"
C_BAND = "#B8D3E8"
C_MEAN = "#1F5A99"
C_DETERMINISTIC = "#222222"
C_MINIMUM = "#A13D63"
C_READOUT = "#666666"
C_RESET = "#111111"


# ============================================================
# Manuscript parameters
# ============================================================
J2 = 1.0
J4 = 1.0
MU = 1.0
KBT = 0.10
TF = 1.0
DT = 1.0e-3

H_REFERENCE = 0.0
H_DRIVEN = 0.80
SEED = 20260609


# ============================================================
# Model
# ============================================================
def potential(x: np.ndarray | float, h: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return J2 * x**2 + J4 * x**4 - h * x


def dU_dx(x: np.ndarray | float, h: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 2.0 * J2 * x + 4.0 * J4 * x**3 - h


def stationary_point(h: float) -> float:
    """
    Return the unique stationary point of U(x;h).

    With J2>0 and J4>0, U is strictly convex, so this point is the
    unique global minimum.
    """
    roots = np.roots([4.0 * J4, 0.0, 2.0 * J2, -h])
    real_roots = roots[np.isclose(roots.imag, 0.0, atol=1.0e-12)].real

    if real_roots.size != 1:
        raise RuntimeError(
            f"Expected exactly one real stationary point, got {roots}"
        )

    return float(real_roots[0])


def simulate_ensemble(
    *,
    n_trajectories: int,
    x0: float,
    h: float,
    tf: float,
    dt: float,
    mu: float,
    kbt: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Euler--Maruyama integration."""
    n_steps = int(round(tf / dt))

    if not np.isclose(n_steps * dt, tf, rtol=0.0, atol=1.0e-12):
        raise ValueError("tf/dt must be an integer.")

    rng = np.random.default_rng(seed)

    t = np.linspace(0.0, tf, n_steps + 1)
    x = np.empty((n_trajectories, n_steps + 1), dtype=float)
    x[:, 0] = x0

    noise_scale = np.sqrt(2.0 * mu * kbt * dt)

    for n in range(n_steps):
        drift = -mu * dU_dx(x[:, n], h)
        x[:, n + 1] = (
            x[:, n]
            + drift * dt
            + noise_scale * rng.standard_normal(n_trajectories)
        )

    return t, x


def simulate_deterministic(
    *,
    x0: float,
    h: float,
    tf: float,
    dt: float,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic relaxation obtained by setting kBT=0."""
    n_steps = int(round(tf / dt))
    t = np.linspace(0.0, tf, n_steps + 1)

    x = np.empty(n_steps + 1, dtype=float)
    x[0] = x0

    for n in range(n_steps):
        x[n + 1] = x[n] - mu * dU_dx(x[n], h) * dt

    return t, x


# ============================================================
# Styling helpers
# ============================================================
def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="in")


def add_panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.025,
        0.955,
        text,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=20,
    )


# ============================================================
# Panel (a)
# ============================================================
def draw_panel_a(ax: plt.Axes, x_grid: np.ndarray) -> None:
    u_ref = potential(x_grid, H_REFERENCE)
    u_drv = potential(x_grid, H_DRIVEN)

    x_ref = stationary_point(H_REFERENCE)
    x_drv = stationary_point(H_DRIVEN)

    ax.plot(
        x_grid,
        u_ref,
        color=C_REFERENCE,
        linestyle="--",
        linewidth=1.55,
        label=r"$h=0$ (symmetric reference)",
    )
    ax.plot(
        x_grid,
        u_drv,
        color=C_DRIVEN,
        linestyle="-",
        linewidth=1.85,
        label=r"$h(\mathbf{I})>0$ (driven, tilted)",
    )

    ax.scatter(
        [x_ref],
        [potential(x_ref, H_REFERENCE)],
        s=24,
        color=C_REFERENCE,
        edgecolor="white",
        linewidth=0.65,
        zorder=5,
    )
    ax.scatter(
        [x_drv],
        [potential(x_drv, H_DRIVEN)],
        s=28,
        color=C_DRIVEN,
        edgecolor="white",
        linewidth=0.65,
        zorder=5,
    )

    ymin = min(float(u_ref.min()), float(u_drv.min()))
    ymax = max(float(u_ref.max()), float(u_drv.max()))
    span = ymax - ymin

    # No arrows: compact labels are placed directly beside the minima.
    ax.text(
        x_ref - 0.055,
        potential(x_ref, H_REFERENCE) + 0.085 * span,
        r"$x^\star(0)$",
        color=C_REFERENCE,
        fontsize=7.2,
        ha="right",
        va="bottom",
    )
    ax.text(
        x_drv + 0.045,
        potential(x_drv, H_DRIVEN) + 0.020 * span,
        r"$x^\star(\mathbf{I})$",
        color=C_DRIVEN,
        fontsize=7.2,
        ha="left",
        va="bottom",
    )

    ax.set_xlim(float(x_grid.min()), float(x_grid.max()))
    ax.set_ylim(ymin - 0.045 * span, ymax + 0.055 * span)

    ax.set_xlabel(r"State coordinate $x$")
    ax.set_ylabel(r"Onsite potential $U(x;h)$")

    # The panel is schematic; numerical ticks would add no physical value.
    ax.set_xticks([])
    ax.set_yticks([])

    style_axes(ax)
    add_panel_label(ax, "(a)")

    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.56, 1.01),
        ncol=1,
        handlelength=2.2,
        handletextpad=0.55,
        borderaxespad=0.0,
    )


# ============================================================
# Panel (b)
# ============================================================
def draw_panel_b(
    ax: plt.Axes,
    t: np.ndarray,
    trajectories: np.ndarray,
) -> None:
    x_star = stationary_point(H_DRIVEN)

    endpoints = trajectories[:, -1]
    endpoint_order = np.argsort(endpoints)

    # Two actual trajectories are sufficient to show path-to-path variation
    # without visually overwhelming the ensemble statistics.
    idx_a = int(endpoint_order[int(round(0.20 * (len(endpoint_order) - 1)))])
    idx_b = int(endpoint_order[int(round(0.80 * (len(endpoint_order) - 1)))])

    path_a = trajectories[idx_a]
    path_b = trajectories[idx_b]

    q10 = np.quantile(trajectories, 0.10, axis=0)
    q90 = np.quantile(trajectories, 0.90, axis=0)
    ensemble_mean = np.mean(trajectories, axis=0)

    t_det, x_det = simulate_deterministic(
        x0=0.0,
        h=H_DRIVEN,
        tf=TF,
        dt=DT,
        mu=MU,
    )

    ax.fill_between(
        t,
        q10,
        q90,
        color=C_BAND,
        alpha=0.42,
        linewidth=0.0,
        zorder=1,
    )

    ax.plot(
        t,
        path_a,
        color=C_PATH_A,
        linewidth=0.90,
        alpha=0.78,
        zorder=2,
    )
    ax.plot(
        t,
        path_b,
        color=C_PATH_B,
        linewidth=0.90,
        alpha=0.78,
        zorder=2,
    )

    ax.plot(
        t,
        ensemble_mean,
        color=C_MEAN,
        linewidth=2.0,
        zorder=5,
    )

    ax.plot(
        t_det,
        x_det,
        color=C_DETERMINISTIC,
        linestyle="--",
        linewidth=1.35,
        zorder=4,
    )

    ax.axhline(
        x_star,
        color=C_MINIMUM,
        linestyle=":",
        linewidth=1.05,
        zorder=3,
    )

    ax.axvline(
        TF,
        color=C_READOUT,
        linestyle="-.",
        linewidth=0.85,
        zorder=3,
    )

    # Reset marker
    ax.scatter(
        [0.0],
        [0.0],
        marker="D",
        s=26,
        color=C_RESET,
        edgecolor="white",
        linewidth=0.6,
        zorder=7,
    )

    ax.text(
        0.025,
        0.045,
        r"reset $x(0)=0$",
        transform=ax.transAxes,
        color=C_RESET,
        fontsize=7,
        ha="left",
        va="bottom",
    )

    # Limits
    ymin = float(min(q10.min(), x_det.min(), 0.0, x_star))
    ymax = float(max(q90.max(), x_det.max(), 0.0, x_star))
    span = ymax - ymin

    # Leave space to the right of the readout line
    ax.set_xlim(0.0, 1.06 * TF)
    ax.set_ylim(ymin - 0.10 * span, ymax + 0.13 * span)

    label_box = {
        "boxstyle": "round,pad=0.14",
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.88,
    }

    ax.text(
        TF + 0.012 * TF,
        ymin + 0.73 * span,
        r"readout $t_f$",
        color=C_READOUT,
        fontsize=6.8,
        rotation=90,
        rotation_mode="anchor",
        ha="center",
        va="bottom",
        bbox=label_box,
        zorder=10,
    )

    ax.text(
        0.56 * TF,
        x_star + 0.035 * span,
        r"$x^\star(\mathbf{I})$",
        color=C_MINIMUM,
        fontsize=6.8,
        ha="left",
        va="bottom",
        bbox=label_box,
        zorder=10,
    )

    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"State coordinate $x(t)$")

    style_axes(ax)
    add_panel_label(ax, "(b)")

    # Custom compact legend: labels are explicit, while colors make the
    # physical roles immediately distinguishable.
    handles = [
        Line2D(
            [0], [0],
            color=C_PATH_A,
            linewidth=1.15,
            label="sample path A",
        ),
        Line2D(
            [0], [0],
            color=C_PATH_B,
            linewidth=1.15,
            label="sample path B",
        ),
        Patch(
            facecolor=C_BAND,
            edgecolor="none",
            alpha=0.55,
            label="10--90% band",
        ),
        Line2D(
            [0], [0],
            color=C_MEAN,
            linewidth=2.0,
            label=r"ensemble mean $\langle x(t)\rangle$",
        ),
        Line2D(
            [0], [0],
            color=C_DETERMINISTIC,
            linestyle="--",
            linewidth=1.35,
            label=r"deterministic relaxation",
        ),
    ]

    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.015),
        ncol=2,
        columnspacing=1.0,
        handlelength=2.0,
        handletextpad=0.5,
        borderaxespad=0.0,
    )


# ============================================================
# Output
# ============================================================
def save_all(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)

    for extension in ("pdf", "png", "eps"):
        output = output_base.with_suffix(f".{extension}")
        kwargs: dict[str, object] = {"bbox_inches": "tight"}

        if extension == "png":
            kwargs["dpi"] = 600

        fig.savefig(output, **kwargs)
        print(f"Wrote: {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/fig1_physical_mechanism_aps"),
        help="Output path without extension.",
    )
    parser.add_argument(
        "--trajectories",
        type=int,
        default=128,
        help="Number of stochastic trajectories used for ensemble statistics.",
    )
    args = parser.parse_args()

    x_check = np.linspace(-2.0, 2.0, 1001)
    curvature = 2.0 * J2 + 12.0 * J4 * x_check**2

    if np.any(curvature <= 0.0):
        raise RuntimeError(
            "The selected parameters do not define a strictly convex potential."
        )

    x_grid = np.linspace(-1.15, 1.15, 900)

    t, trajectories = simulate_ensemble(
        n_trajectories=args.trajectories,
        x0=0.0,
        h=H_DRIVEN,
        tf=TF,
        dt=DT,
        mu=MU,
        kbt=KBT,
        seed=SEED,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.15, 3.25),
        gridspec_kw={"width_ratios": [1.0, 1.16]},
    )

    draw_panel_a(axes[0], x_grid)
    draw_panel_b(axes[1], t, trajectories)

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.18,
        top=0.89,
        wspace=0.26,
    )

    save_all(fig, args.out)
    plt.close(fig)

    print()
    print("Physics check:")
    print(f"  J2={J2:g}, J4={J4:g}")
    print("  d2U/dx2 = 2 J2 + 12 J4 x^2 > 0 for all x")
    print(f"  reference minimum = {stationary_point(H_REFERENCE):.8f}")
    print(f"  driven minimum    = {stationary_point(H_DRIVEN):.8f}")
    print("  strictly convex single well; no activation barrier")


if __name__ == "__main__":
    main()
