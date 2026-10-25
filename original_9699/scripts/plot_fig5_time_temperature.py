#!/usr/bin/env python3
"""
Generate Fig. 5 for the manuscript:

(a) accuracy versus observation time;
(b) short-time m2 and m4 scaling;
(c) reservoir-resolved RMS first moment;
(d) accuracy versus kBT.

Input files:
  paper_60k10k/scans/summaries/tf_scan_accuracy.csv
  paper_60k10k/scans/summaries/tf_scan_moments.csv
  paper_60k10k/scans/summaries/kBT_scan_accuracy.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import (
    FixedFormatter,
    FixedLocator,
    NullFormatter,
)


def require_columns(
    frame: pd.DataFrame,
    columns: set[str],
    filename: Path,
) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: "
            f"{sorted(missing)}"
        )


def loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Return the least-squares slope of log10(y) versus log10(x)."""
    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > 0.0)
    )
    if np.count_nonzero(mask) < 2:
        return float("nan")

    slope, _ = np.polyfit(
        np.log10(x[mask]),
        np.log10(y[mask]),
        deg=1,
    )
    return float(slope)


def panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        -0.14,
        1.06,
        text,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
        ha="left",
    )


def set_tf_ticks(ax: plt.Axes) -> None:
    """Use a sparse labeled log axis and unlabeled ticks at scan points."""
    major_ticks = np.array([0.01, 0.05, 0.2, 1.0, 4.0], dtype=float)
    major_labels = ["0.01", "0.05", "0.2", "1", "4"]
    minor_ticks = np.array([0.02, 0.1, 0.5, 2.0], dtype=float)

    ax.xaxis.set_major_locator(FixedLocator(major_ticks))
    ax.xaxis.set_major_formatter(FixedFormatter(major_labels))
    ax.xaxis.set_minor_locator(FixedLocator(minor_ticks))
    ax.xaxis.set_minor_formatter(NullFormatter())

    # Top ticks and rotated dense labels make a half-width panel look crowded.
    ax.tick_params(
        axis="x",
        which="major",
        top=False,
        labeltop=False,
        labelrotation=0,
        pad=3,
        length=4,
    )
    ax.tick_params(
        axis="x",
        which="minor",
        top=False,
        labeltop=False,
        length=2.5,
    )


def set_kbt_ticks(ax: plt.Axes) -> None:
    """Avoid collision of the closely spaced 0 and 0.025 labels."""
    major_ticks = np.array([0.0, 0.05, 0.1, 0.2, 0.4], dtype=float)
    major_labels = ["0", "0.05", "0.1", "0.2", "0.4"]
    minor_ticks = np.array([0.025], dtype=float)

    ax.xaxis.set_major_locator(FixedLocator(major_ticks))
    ax.xaxis.set_major_formatter(FixedFormatter(major_labels))
    ax.xaxis.set_minor_locator(FixedLocator(minor_ticks))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(
        axis="x",
        which="major",
        top=False,
        labeltop=False,
        labelrotation=0,
        pad=3,
        length=4,
    )
    ax.tick_params(
        axis="x",
        which="minor",
        top=False,
        labeltop=False,
        length=2.5,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("paper_60k10k/scans/summaries"),
        help="Directory containing scan summary CSV files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/fig5_time_temperature_response"),
        help="Output path without file extension.",
    )
    args = parser.parse_args()

    tf_accuracy_path = args.root / "tf_scan_accuracy.csv"
    tf_moments_path = args.root / "tf_scan_moments.csv"
    kbt_accuracy_path = args.root / "kBT_scan_accuracy.csv"

    for path in (
        tf_accuracy_path,
        tf_moments_path,
        kbt_accuracy_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    tf_accuracy = pd.read_csv(tf_accuracy_path)
    tf_moments = pd.read_csv(tf_moments_path)
    kbt_accuracy = pd.read_csv(kbt_accuracy_path)

    require_columns(
        tf_accuracy,
        {"kBT", "tf", "accuracy", "correct", "clip_fraction"},
        tf_accuracy_path,
    )
    require_columns(
        tf_moments,
        {
            "kBT",
            "tf",
            "reservoir",
            "rms_m1",
            "mean_m2",
            "mean_m4",
        },
        tf_moments_path,
    )
    require_columns(
        kbt_accuracy,
        {"kBT", "tf", "accuracy", "correct", "clip_fraction"},
        kbt_accuracy_path,
    )

    tf_accuracy = tf_accuracy.sort_values("tf").reset_index(drop=True)
    tf_moments = tf_moments.sort_values(
        ["reservoir", "tf"]
    ).reset_index(drop=True)
    kbt_accuracy = kbt_accuracy.sort_values(
        "kBT"
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Publication-oriented Matplotlib configuration.
    # ------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.35,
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
        2,
        2,
        figsize=(7.2, 5.9),
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(
        w_pad=0.035,
        h_pad=0.035,
        wspace=0.06,
        hspace=0.06,
    )

    # ================================================================
    # Panel (a): accuracy versus observation time.
    # ================================================================
    ax = axes[0, 0]

    tf_values = tf_accuracy["tf"].to_numpy(dtype=float)
    tf_acc_percent = (
        100.0 * tf_accuracy["accuracy"].to_numpy(dtype=float)
    )

    # Regime backgrounds use grayscale so that the figure remains
    # interpretable in both color and monochrome printing.
    ax.axvspan(
        0.01,
        0.05,
        facecolor="0.95",
        edgecolor="none",
        zorder=0,
    )
    ax.axvspan(
        0.05,
        2.0,
        facecolor="0.90",
        edgecolor="none",
        zorder=0,
    )
    ax.axvspan(
        2.0,
        4.0,
        facecolor="0.95",
        edgecolor="none",
        zorder=0,
    )

    ax.plot(
        tf_values,
        tf_acc_percent,
        marker="o",
        zorder=3,
    )

    ax.axvline(
        1.0,
        linestyle=":",
        linewidth=0.9,
    )
    ax.scatter(
        [1.0],
        [96.99],
        marker="s",
        zorder=4,
    )

    ax.annotate(
        r"primary $t_f=1$",
        xy=(1.0, 96.99),
        xytext=(0.36, 95.00),
        arrowprops={"arrowstyle": "->", "lw": 0.75},
        fontsize=6.8,
        ha="center",
    )

    ax.annotate(
        "observed\nmaximum\n97.18%",
        xy=(2.0, 97.18),
        xytext=(2.00, 94.00),
        arrowprops={"arrowstyle": "->", "lw": 0.8},
        fontsize=7,
        ha="center",
    )

    ax.text(
        np.sqrt(0.01 * 0.05),
        0.03,
        "short-time\ndiffusion",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6.5,
    )
    ax.text(
        np.sqrt(0.05 * 2.0),
        0.03,
        "nonlinear\nrelaxation",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6.5,
    )
    ax.text(
        np.sqrt(2.0 * 4.0),
        0.03,
        "response\nplateau",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=6.5,
    )

    ax.set_xscale("log")
    set_tf_ticks(ax)
    ax.set_xlim(0.009, 4.4)
    ax.set_ylim(88.5, 97.8)
    ax.set_xlabel(r"Observation time $t_f$")
    ax.set_ylabel("Full-test accuracy (%)")

    panel_label(ax, "(a)")

    # ================================================================
    # Panel (b): short-time Brownian moment scaling.
    # ================================================================
    ax = axes[0, 1]

    short = (
        tf_moments.loc[
            tf_moments["tf"] <= 0.1,
            ["tf", "mean_m2", "mean_m4"],
        ]
        .groupby("tf", as_index=False)
        .mean()
        .sort_values("tf")
    )

    t_short = short["tf"].to_numpy(dtype=float)
    m2_short = short["mean_m2"].to_numpy(dtype=float)
    m4_short = short["mean_m4"].to_numpy(dtype=float)

    mu = 1.0
    kbt = 0.1

    t_reference = np.logspace(
        np.log10(t_short.min()),
        np.log10(t_short.max()),
        200,
    )
    m2_theory = 2.0 * mu * kbt * t_reference
    m4_theory = (
        12.0
        * mu**2
        * kbt**2
        * t_reference**2
    )

    slope_m2 = loglog_slope(t_short, m2_short)
    slope_m4 = loglog_slope(t_short, m4_short)

    ax.loglog(
        t_short,
        m2_short,
        marker="o",
        label=rf"$\langle m_2\rangle$, slope={slope_m2:.2f}",
    )
    ax.loglog(
        t_short,
        m4_short,
        marker="s",
        label=rf"$\langle m_4\rangle$, slope={slope_m4:.2f}",
    )
    ax.loglog(
        t_reference,
        m2_theory,
        linestyle="--",
        linewidth=1.0,
        label=r"$2\mu k_BTt$",
    )
    ax.loglog(
        t_reference,
        m4_theory,
        linestyle=":",
        linewidth=1.1,
        label=r"$12\mu^2(k_BT)^2t^2$",
    )

    ax.set_xlabel(r"Observation time $t_f$")
    ax.set_ylabel("Reservoir-averaged raw moment")
    ax.legend(frameon=False, loc="lower right")
    panel_label(ax, "(b)")

    # ================================================================
    # Panel (c): reservoir-specific RMS first moment.
    # ================================================================
    ax = axes[1, 0]

    marker_map = {
        "K1": "o",
        "K2": "s",
        "K3": "^",
    }

    for reservoir in ("K1", "K2", "K3"):
        group = (
            tf_moments.loc[
                tf_moments["reservoir"] == reservoir
            ]
            .sort_values("tf")
        )
        if group.empty:
            continue

        ax.plot(
            group["tf"].to_numpy(dtype=float),
            group["rms_m1"].to_numpy(dtype=float),
            marker=marker_map.get(reservoir, "o"),
            label=reservoir,
        )

    ax.axvline(
        1.0,
        linestyle=":",
        linewidth=0.9,
    )
    ax.axvspan(
        2.0,
        4.0,
        facecolor="0.94",
        edgecolor="none",
        zorder=0,
    )
    ax.text(
        2.75,
        0.212,
        "long-time\nplateau",
        ha="center",
        va="center",
        fontsize=6.5,
    )

    ax.set_xscale("log")
    set_tf_ticks(ax)
    ax.set_xlim(0.009, 4.4)
    ax.set_ylim(0.0, 0.26)
    ax.set_xlabel(r"Observation time $t_f$")
    ax.set_ylabel(r"RMS first moment $A_1^{(r)}(t_f)$")
    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=3,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    panel_label(ax, "(c)")

    # ================================================================
    # Panel (d): accuracy versus thermal noise intensity.
    # ================================================================
    ax = axes[1, 1]

    kbt_values = kbt_accuracy["kBT"].to_numpy(dtype=float)
    kbt_acc_percent = (
        100.0 * kbt_accuracy["accuracy"].to_numpy(dtype=float)
    )

    ax.plot(
        kbt_values,
        kbt_acc_percent,
        marker="o",
    )

    ax.scatter(
        [0.0],
        [97.39],
        marker="s",
        zorder=4,
    )
    ax.annotate(
        "deterministic limit",
        xy=(0.0, 97.39),
        xytext=(0.05, 97.55),
        arrowprops={"arrowstyle": "->", "lw": 0.8},
        fontsize=7,
    )

    ax.axvline(
        0.1,
        linestyle=":",
        linewidth=0.9,
    )
    ax.annotate(
        r"primary $k_BT=0.1$",
        xy=(0.1, 96.99),
        xytext=(0.17, 97.15),
        arrowprops={"arrowstyle": "->", "lw": 0.8},
        fontsize=7,
    )
    set_kbt_ticks(ax)
    ax.set_xlim(-0.012, 0.415)
    ax.set_ylim(94.9, 97.7)
    ax.set_xlabel(r"Thermal noise intensity $k_BT$")
    ax.set_ylabel("Full-test accuracy (%)")
    panel_label(ax, "(d)")

    # ------------------------------------------------------------------
    # Save publication files.
    # ------------------------------------------------------------------
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for extension in ("pdf", "png", "eps"):
        output_path = args.out.with_suffix(f".{extension}")
        save_kwargs: dict[str, object] = {
            "bbox_inches": "tight",
        }
        if extension == "png":
            save_kwargs["dpi"] = 600

        fig.savefig(output_path, **save_kwargs)
        print("Wrote:", output_path)

    print()
    print(f"Short-time fitted slope for m2 = {slope_m2:.6f}")
    print(f"Short-time fitted slope for m4 = {slope_m4:.6f}")
    print(
        "Maximum tf-scan accuracy = "
        f"{tf_acc_percent.max():.4f}% at "
        f"tf={tf_values[np.argmax(tf_acc_percent)]:g}"
    )
    print(
        "Maximum kBT-scan accuracy = "
        f"{kbt_acc_percent.max():.4f}% at "
        f"kBT={kbt_values[np.argmax(kbt_acc_percent)]:g}"
    )


if __name__ == "__main__":
    main()
