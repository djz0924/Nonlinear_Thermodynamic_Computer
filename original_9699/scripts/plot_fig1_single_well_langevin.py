#!/usr/bin/env python3
"""
Generate a physically consistent Fig. 1.

Panel (a):
    Local onsite potential
        U(x; h) = J2*x^2 + J4*x^4 - h*x
    for h=0 and h>0.

    With J2>0 and J4>0,
        U''(x) = 2*J2 + 12*J4*x^2 > 0,
    so the potential is strictly convex and has exactly one minimum.

Panel (b):
    Reset-sampled overdamped Langevin trajectories
        dx = mu[-2*J2*x - 4*J4*x^3 + h]dt
             + sqrt(2*mu*kBT)dB
    integrated using Euler-Maruyama.

This figure intentionally contains no double well and no barrier
crossing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def onsite_potential(
    x: np.ndarray,
    J2: float,
    J4: float,
    h: float,
) -> np.ndarray:
    """Local onsite potential U(x;h)."""
    return J2 * x**2 + J4 * x**4 - h * x


def unique_minimum(
    J2: float,
    J4: float,
    h: float,
) -> float:
    """
    Solve dU/dx = 4*J4*x^3 + 2*J2*x - h = 0.

    For J2>0 and J4>0, U''(x)>0 for every x, so exactly one
    real stationary point exists and it is the global minimum.
    """
    roots = np.roots(
        [4.0 * J4, 0.0, 2.0 * J2, -h]
    )

    real_roots = [
        float(root.real)
        for root in roots
        if abs(root.imag) < 1.0e-10
    ]

    if len(real_roots) != 1:
        raise RuntimeError(
            "Expected exactly one real minimum, "
            f"but obtained roots {roots}."
        )

    return real_roots[0]


def simulate_trajectories(
    *,
    J2: float,
    J4: float,
    mu: float,
    kBT: float,
    h: float,
    dt: float,
    tf: float,
    n_trajectories: int,
    seed: int,
    clip_x: float | None = 4.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    """
    Simulate independent reset trajectories using Euler-Maruyama.

    Returns
    -------
    time
        Shape: (n_steps + 1,)
    stochastic
        Shape: (n_trajectories, n_steps + 1)
    deterministic
        Noise-free trajectory under the same local drift
    clip_events
        Number of attempted states outside [-clip_x, clip_x]
    """
    if dt <= 0.0 or tf <= 0.0:
        raise ValueError("dt and tf must be positive.")

    n_steps = int(round(tf / dt))

    if not np.isclose(n_steps * dt, tf):
        raise ValueError(
            "tf must be an integer multiple of dt."
        )

    rng = np.random.default_rng(seed)

    time = np.linspace(
        0.0,
        tf,
        n_steps + 1,
    )

    stochastic = np.zeros(
        (n_trajectories, n_steps + 1),
        dtype=float,
    )

    deterministic = np.zeros(
        n_steps + 1,
        dtype=float,
    )

    noise_scale = np.sqrt(
        2.0 * mu * kBT * dt
    )

    clip_events = 0

    for step in range(n_steps):
        x = stochastic[:, step]

        force = (
            -2.0 * J2 * x
            - 4.0 * J4 * x**3
            + h
        )

        attempted = (
            x
            + mu * force * dt
            + noise_scale
            * rng.normal(size=n_trajectories)
        )

        if clip_x is not None:
            clip_events += int(
                np.count_nonzero(
                    np.abs(attempted) > clip_x
                )
            )

            attempted = np.clip(
                attempted,
                -clip_x,
                clip_x,
            )

        stochastic[:, step + 1] = attempted

        x_det = deterministic[step]

        deterministic_force = (
            -2.0 * J2 * x_det
            - 4.0 * J4 * x_det**3
            + h
        )

        deterministic[step + 1] = (
            x_det
            + mu * deterministic_force * dt
        )

    return (
        time,
        stochastic,
        deterministic,
        clip_events,
    )


def panel_label(
    ax: plt.Axes,
    text: str,
) -> None:
    ax.text(
        -0.13,
        1.04,
        text,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="top",
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "figures/fig1_single_well_langevin"
        ),
        help="Output path without extension.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260609,
        help="Random seed for schematic trajectories.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------------
    # Parameters consistent with the manuscript.
    # --------------------------------------------------------------
    J2 = 1.0
    J4 = 1.0
    mu = 1.0
    kBT = 0.1

    # Effective local input drive:
    # h_i(I) = b_i + sum_k K_ik I_k
    h_reference = 0.0
    h_driven = 1.0

    dt = 1.0e-3
    tf = 1.0

    n_trajectories = 8
    clip_x = 4.0

    x_star_reference = unique_minimum(
        J2,
        J4,
        h_reference,
    )

    x_star_driven = unique_minimum(
        J2,
        J4,
        h_driven,
    )

    (
        time,
        trajectories,
        deterministic,
        clip_events,
    ) = simulate_trajectories(
        J2=J2,
        J4=J4,
        mu=mu,
        kBT=kBT,
        h=h_driven,
        dt=dt,
        tf=tf,
        n_trajectories=n_trajectories,
        seed=args.seed,
        clip_x=clip_x,
    )

    ensemble_mean = trajectories.mean(axis=0)

    # --------------------------------------------------------------
    # Publication-oriented settings.
    # --------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.3,
            "lines.markersize": 4.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.15),
        constrained_layout=True,
    )

    # ==============================================================
    # Panel (a): strictly convex local onsite potential.
    # ==============================================================
    ax = axes[0]

    x_grid = np.linspace(
        -1.05,
        1.05,
        1200,
    )

    U_reference = onsite_potential(
        x_grid,
        J2,
        J4,
        h_reference,
    )

    U_driven = onsite_potential(
        x_grid,
        J2,
        J4,
        h_driven,
    )

    ax.plot(
        x_grid,
        U_reference,
        label=r"$h=0$: symmetric single well",
    )

    ax.plot(
        x_grid,
        U_driven,
        label=r"$h>0$: tilted single well",
    )

    U_star_reference = onsite_potential(
        np.asarray([x_star_reference]),
        J2,
        J4,
        h_reference,
    )[0]

    U_star_driven = onsite_potential(
        np.asarray([x_star_driven]),
        J2,
        J4,
        h_driven,
    )[0]

    ax.scatter(
        [x_star_reference],
        [U_star_reference],
        marker="o",
        zorder=5,
    )

    ax.scatter(
        [x_star_driven],
        [U_star_driven],
        marker="s",
        zorder=5,
    )

    ax.axvline(
        x_star_reference,
        linestyle=":",
        linewidth=0.9,
    )

    ax.axvline(
        x_star_driven,
        linestyle=":",
        linewidth=0.9,
    )

    ax.annotate(
        r"$x^\star(0)=0$",
        xy=(
            x_star_reference,
            U_star_reference,
        ),
        xytext=(-0.68, 0.50),
        arrowprops={
            "arrowstyle": "->",
            "lw": 0.75,
        },
        fontsize=7,
    )

    ax.annotate(
        r"$x^\star(h)>0$",
        xy=(
            x_star_driven,
            U_star_driven,
        ),
        xytext=(0.62, 0.23),
        arrowprops={
            "arrowstyle": "->",
            "lw": 0.75,
        },
        fontsize=7,
        ha="center",
    )

    ax.text(
        0.04,
        0.96,
        r"$U''(x)=2J_2+12J_4x^2>0$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.30, 3.20)

    ax.set_xlabel(
        r"State coordinate $x$"
    )

    ax.set_ylabel(
        r"Local onsite potential $U(x;h)$"
    )

    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.86),
    )

    panel_label(ax, "(a)")

    # ==============================================================
    # Panel (b): actual stochastic trajectories versus time.
    # ==============================================================
    ax = axes[1]

    for trajectory in trajectories:
        ax.plot(
            time,
            trajectory,
            linewidth=0.85,
            alpha=0.45,
        )

    ax.plot(
        time,
        deterministic,
        linestyle="--",
        linewidth=1.4,
        label="deterministic drift",
    )

    ax.plot(
        time,
        ensemble_mean,
        linewidth=1.9,
        label="finite-ensemble mean",
    )

    ax.axhline(
        x_star_driven,
        linestyle=":",
        linewidth=1.0,
        label=r"unique minimum $x^\star(h)$",
    )

    ax.axvline(
        tf,
        linestyle=":",
        linewidth=0.9,
    )

    # Reset point.
    ax.scatter(
        [0.0],
        [0.0],
        marker="s",
        s=22,
        zorder=6,
    )

    # Finite-time ensemble endpoints.
    ax.scatter(
        np.full(n_trajectories, tf),
        trajectories[:, -1],
        marker="o",
        s=17,
        zorder=6,
    )

    ax.annotate(
        r"reset: $x(0)=0$",
        xy=(0.0, 0.0),
        xytext=(0.10, -0.31),
        arrowprops={
            "arrowstyle": "->",
            "lw": 0.75,
        },
        fontsize=7,
    )

    ax.annotate(
        r"finite-time samples "
        r"$\{x^{(m)}(t_f)\}$",
        xy=(
            tf,
            float(
                np.mean(
                    trajectories[:, -1]
                )
            ),
        ),
        xytext=(0.58, 0.78),
        arrowprops={
            "arrowstyle": "->",
            "lw": 0.75,
        },
        fontsize=7,
        ha="center",
    )

    y_min = min(
        -0.38,
        float(trajectories.min()) - 0.08,
    )

    y_max = max(
        0.86,
        float(trajectories.max()) + 0.08,
        x_star_driven + 0.18,
    )

    ax.set_xlim(
        0.0,
        1.05 * tf,
    )

    ax.set_ylim(
        y_min,
        y_max,
    )

    ax.set_xlabel(
        r"Time $t$"
    )

    ax.set_ylabel(
        r"Stochastic state $x^{(m)}(t)$"
    )

    ax.legend(
        frameon=False,
        loc="lower right",
    )

    panel_label(ax, "(b)")

    # --------------------------------------------------------------
    # Save.
    # --------------------------------------------------------------
    args.out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for extension in (
        "pdf",
        "png",
        "eps",
    ):
        output_path = args.out.with_suffix(
            f".{extension}"
        )

        save_kwargs: dict[str, object] = {
            "bbox_inches": "tight",
        }

        if extension == "png":
            save_kwargs["dpi"] = 600

        fig.savefig(
            output_path,
            **save_kwargs,
        )

        print("Wrote:", output_path)

    print()
    print(
        f"Unique minimum for h=0: "
        f"x*={x_star_reference:.8f}"
    )

    print(
        f"Unique minimum for h=1: "
        f"x*={x_star_driven:.8f}"
    )

    print(
        "Minimum curvature: "
        f"min U''(x)=2*J2={2.0 * J2:.6f}>0"
    )

    print(
        f"Numerical clipping events: {clip_events}"
    )


if __name__ == "__main__":
    main()
