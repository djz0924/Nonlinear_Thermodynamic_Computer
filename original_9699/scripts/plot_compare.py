#!/usr/bin/env python3
"""Plot helper for thermo_cpp CSV outputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_response(out_dir: Path) -> None:
    p = out_dir / "single_neuron_response_wide.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    plt.figure(figsize=(7.4, 4.8))
    plt.plot(df["I"], df["quad_exact_mean_x_tf"], "--", label="J4=0 exact")
    plt.plot(df["I"], df["quad_mean_x_tf"], label="J4=0 MC")
    plt.plot(df["I"], df["quartic_mean_x_tf"], label="J4=1")
    plt.axhline(0, lw=0.8)
    plt.axvline(0, lw=0.8)
    plt.xlabel("Input I")
    plt.ylabel("Reset-sampling mean <x(tf)>")
    plt.title("C++ OpenMP/MPI single-neuron response")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "single_response_plot.png", dpi=220)
    plt.close()


def plot_sampling(out_dir: Path) -> None:
    p = out_dir / "sampling_error_vs_M.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    M = df["M"].to_numpy(dtype=float)
    sem = df["mean_sem_over_inputs"].to_numpy(dtype=float)
    ref = sem[0] * (M[0] / M) ** 0.5
    plt.figure(figsize=(7.4, 4.8))
    plt.loglog(M, sem, "o-", label="measured SEM")
    plt.loglog(M, ref, "--", label="reference 1/sqrt(M)")
    plt.xlabel("Number of reset samples M")
    plt.ylabel("Mean standard error")
    plt.title("Monte Carlo sampling error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "sampling_error_plot.png", dpi=220)
    plt.close()


def plot_dt(out_dir: Path) -> None:
    p = out_dir / "dt_convergence_response.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    plt.figure(figsize=(7.6, 5.0))
    for dt, sub in df[df["J4"] == 1.0].groupby("dt"):
        plt.plot(sub["I"], sub["mean_x_tf"], label=f"J4=1, dt={dt:g}")
    q0 = df[df["J4"] == 0.0]
    if not q0.empty:
        q = q0[q0["dt"] == q0["dt"].min()]
        plt.plot(q["I"], q["exact_quadratic_mean_x_tf"], "--", label="J4=0 exact")
    plt.axhline(0, lw=0.8)
    plt.axvline(0, lw=0.8)
    plt.xlabel("Input I")
    plt.ylabel("Reset-sampling mean <x(tf)>")
    plt.title("Time-step convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "dt_convergence_plot.png", dpi=220)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    plot_response(args.out_dir)
    plot_sampling(args.out_dir)
    plot_dt(args.out_dir)
    print(f"plots written to {args.out_dir}")


if __name__ == "__main__":
    main()
