#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ============================================================
# Global publication style (APS / PRE oriented)
# ============================================================
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "axes.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# ============================================================
# Output directory
# ============================================================
OUTDIR = "figure1_aps_outputs"
os.makedirs(OUTDIR, exist_ok=True)

# ============================================================
# Colors (unified palette)
# ============================================================
C_BLUE   = "#1847B7"   # driven potential / mean channel
C_GRAY   = "#7A7A7A"   # reference potential
C_BLACK  = "#151515"

C_LOCAL  = "#2E8B57"   # local fluctuation path (green)
C_CROSS  = "#C65A1E"   # barrier crossing path (orange-red)

C_ORANGE = "#E67E00"   # second-moment channel
C_RED    = "#C9252D"   # fourth-moment/tail channel
C_FILL   = "#C9D4EC"   # panel (c) density fill
C_BOXBG  = "#F7F8FB"

# ============================================================
# Physical parameters
# ============================================================
J2 = -1.0
J4 = 0.25
mu = 1.0
kBT = 0.10
tf = 1.0
dt = 1e-3
M = 4000

I_drive = 0.8
I_ref = 0.0

rng = np.random.default_rng(42)

# ============================================================
# Model functions
# ============================================================
def potential(x, I, J2=J2, J4=J4):
    return J2 * x**2 + J4 * x**4 - I * x

def dU_dx(x, I, J2=J2, J4=J4):
    return 2.0 * J2 * x + 4.0 * J4 * x**3 - I

def simulate_langevin_trajectory(x0, I, tf=tf, dt=dt, mu=mu, kBT=kBT, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n_steps = int(tf / dt)
    x = np.empty(n_steps + 1)
    t = np.linspace(0.0, tf, n_steps + 1)
    x[0] = x0
    noise_scale = np.sqrt(2.0 * mu * kBT * dt)
    for n in range(n_steps):
        drift = -mu * dU_dx(x[n], I)
        x[n + 1] = x[n] + drift * dt + noise_scale * rng.normal()
    return t, x

def simulate_langevin_endpoints(M, x0, I, tf=tf, dt=dt, mu=mu, kBT=kBT, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    endpoints = np.empty(M)
    noise_scale = np.sqrt(2.0 * mu * kBT * dt)
    n_steps = int(tf / dt)
    for m in range(M):
        x = x0
        for _ in range(n_steps):
            drift = -mu * dU_dx(x, I)
            x = x + drift * dt + noise_scale * rng.normal()
        endpoints[m] = x
    return endpoints

def gaussian_kde_manual(samples, x_grid):
    samples = np.asarray(samples)
    n = len(samples)
    std = np.std(samples, ddof=1)
    std = max(std, 1e-12)
    h = 1.06 * std * n ** (-1.0 / 5.0)
    h = max(h, 1e-3)
    diff = (x_grid[:, None] - samples[None, :]) / h
    density = np.exp(-0.5 * diff**2).sum(axis=1) / (n * h * np.sqrt(2.0 * np.pi))
    return density

# ============================================================
# Common data
# ============================================================
x_grid = np.linspace(-2.8, 2.8, 700)

# single representative trajectory data (used only as data source, not plotted raw)
x0 = -1.0
t_traj, x_traj = simulate_langevin_trajectory(x0=x0, I=I_drive, rng=rng)

# endpoint ensemble for panel (c)
endpoints = simulate_langevin_endpoints(M=M, x0=x0, I=I_drive, rng=rng)
x_pdf = np.linspace(-2.8, 2.8, 700)
pdf = gaussian_kde_manual(endpoints, x_pdf)

# moment statistics
m1 = np.mean(endpoints)
m2 = np.mean(endpoints**2)
m4 = np.mean(endpoints**4)

sigma_eff = np.std(endpoints, ddof=1)
left_w = m1 - 2.0 * sigma_eff
right_w = m1 + 2.0 * sigma_eff

# ============================================================
# Save helper
# ============================================================
def save_all_formats(fig, basename):
    fig.savefig(os.path.join(OUTDIR, f"{basename}.png"))
    fig.savefig(os.path.join(OUTDIR, f"{basename}.pdf"))
    fig.savefig(os.path.join(OUTDIR, f"{basename}.eps"))

# ============================================================
# Visual helpers
# ============================================================
def add_panel_label(ax, label):
    ax.text(
        -0.12, 1.05, label,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        ha="left", va="bottom"
    )

def add_panel_title(ax, title):
    ax.set_title(title, fontsize=16, fontweight="bold", pad=10)

def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4.5, width=1.0)

def draw_arrow_axes(ax, xlim, ylim, xlabel=None, ylabel=None):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")

    # x-axis
    ax.annotate(
        "", xy=(xlim[1], ylim[0]), xytext=(xlim[0], ylim[0]),
        arrowprops=dict(arrowstyle='-|>', lw=1.1, color="black", shrinkA=0, shrinkB=0)
    )
    # y-axis
    ax.annotate(
        "", xy=(xlim[0], ylim[1]), xytext=(xlim[0], ylim[0]),
        arrowprops=dict(arrowstyle='-|>', lw=1.1, color="black", shrinkA=0, shrinkB=0)
    )

    if xlabel is not None:
        ax.text(xlim[1] - 0.05*(xlim[1]-xlim[0]), ylim[0] - 0.03*(ylim[1]-ylim[0]),
                xlabel, fontsize=16)
    if ylabel is not None:
        ax.text(xlim[0] - 0.06*(xlim[1]-xlim[0]), ylim[1] + 0.03*(ylim[1]-ylim[0]),
                ylabel, fontsize=16)

def schematic_path_projection(xs, I, offset_scale=0.12, phase=0.0):
    """
    Construct a clean publication-style schematic stochastic path near the potential curve.
    This is not a dense raw trajectory, but a sparse illustrative path.
    """
    xs = np.asarray(xs)
    ys = potential(xs, I)

    slopes = dU_dx(xs, I)
    norms = np.sqrt(1.0 + slopes**2)

    # local normal vector of the potential curve
    nx = -slopes / norms
    ny =  1.0 / norms

    s = np.linspace(0.0, 1.0, len(xs))

    # gentle zig-zag perturbation
    offset = offset_scale * (
        0.85 * np.sin(2.0 * np.pi * (1.25*s + phase)) +
        0.25 * np.sin(2.0 * np.pi * (4.00*s + 0.22 + phase))
    )
    taper = np.sin(np.pi*s)**0.9
    offset = offset * taper

    xw = xs + nx * offset
    yw = ys + ny * offset
    return xw, yw

def draw_schematic_path(ax, xs, I, color, arrow_pairs,
                        offset_scale=0.12, phase=0.0,
                        lw=1.15, ls='-', zorder=2):  # <--- 新增 ls='-' 参数
    xw, yw = schematic_path_projection(xs, I, offset_scale=offset_scale, phase=phase)

    line, = ax.plot(
        xw, yw,
        color=color, lw=lw, ls=ls, zorder=zorder,  # <--- 将 ls 传给 ax.plot
        solid_capstyle="round", solid_joinstyle="round"
    )
    line.set_path_effects([
        pe.Stroke(linewidth=lw+1.2, foreground="white", alpha=0.95),
        pe.Normal()
    ])

    for i, j in arrow_pairs:
        arr = FancyArrowPatch(
            (xw[i], yw[i]), (xw[j], yw[j]),
            arrowstyle='-|>',
            mutation_scale=9.0,
            lw=0.80,
            color=color,
            zorder=zorder + 1,
            shrinkA=0, shrinkB=0
        )
        arr.set_path_effects([
            pe.Stroke(linewidth=1.9, foreground="white", alpha=0.95),
            pe.Normal()
        ])
        ax.add_patch(arr)

    return xw, yw

# ============================================================
# Panel (a)
# ============================================================
def draw_panel_a(ax, with_panel_text=True):
    x = x_grid
    U_drv = potential(x, I_drive)
    U_ref = potential(x, I_ref)

    ax.plot(x, U_drv, color=C_BLUE, lw=2.0, label=r"$I>0$  (driven, tilted)")
    ax.plot(x, U_ref, color=C_GRAY, lw=1.8, label=r"$I=0$  (symmetric reference)")

    clean_axes(ax)

    ax.set_ylabel(r"$U(x,I)$", fontsize=16)
    # 统一 a 图和 b 图的 X、Y 轴范围
    ax.set_xlim(-2.9, 2.9)
    y_min = min(U_drv.min(), U_ref.min()) - 0.30
    y_max = max(U_drv.max(), U_ref.max()) + 0.40
    ax.set_ylim(y_min, y_max)

    # remove dense ticks for a cleaner schematic look
    ax.set_xticks([])
    ax.set_yticks([])

    # x0 markers from symmetric potential
    x0_ref = np.sqrt(-J2 / (2.0 * J4))
    ybase = ax.get_ylim()[0]
    ax.plot([-x0_ref, -x0_ref], [ybase, potential(-x0_ref, 0.0)],
            ls=(0, (2, 2)), color=C_GRAY, lw=1.0, alpha=0.8)
    ax.plot([ x0_ref,  x0_ref], [ybase, potential( x0_ref, 0.0)],
            ls=(0, (2, 2)), color=C_GRAY, lw=1.0, alpha=0.8)

    ax.text(-x0_ref, ybase - 0.03*(ax.get_ylim()[1]-ax.get_ylim()[0]), r"$-x_0$",
            ha="center", va="top", fontsize=12, color="#555555")
    ax.text(2.75, ybase - 0.03*(ax.get_ylim()[1]-ax.get_ylim()[0]), r"$x$",
            ha="center", va="top", fontsize=16, fontstyle='italic')
    ax.text(x0_ref, ybase - 0.03*(ax.get_ylim()[1]-ax.get_ylim()[0]), r"$x_0$",
            ha="center", va="top", fontsize=12, color="#555555")

    # legend
    ax.legend(loc="upper left", bbox_to_anchor=(0.10, 0.82), frameon=False, handlelength=2.0)

# ============================================================
# Panel (b)
# ============================================================
def draw_panel_b(ax, with_panel_text=True):
    x = x_grid
    U_drv = potential(x, I_drive)

    # 获取参考势能以保持范围与 a 图完全一致
    U_ref = potential(x, I_ref) 
    y_min = min(U_drv.min(), U_ref.min()) - 0.30
    y_max = max(U_drv.max(), U_ref.max()) + 0.40

    # 获取参考势能以保持范围与 a 图完全一致
    U_ref = potential(x, I_ref) 
    y_min = min(U_drv.min(), U_ref.min()) - 0.30
    y_max = max(U_drv.max(), U_ref.max()) + 0.40

    # === 把下面这两行专门画带有箭头的坐标轴代码删除 ===
    # draw_arrow_axes(ax, (-2.9, 2.9), (y_min, y_max),
    #                 xlabel=r"$x$", ylabel=r"$U(x,I)$")

    # === 替换为以下代码，与 a 图完全统一 ===
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(y_min, y_max)
    clean_axes(ax)

    # 统一设置 y 轴标签
    ax.set_ylabel(r"$U(x,I)$", fontsize=16)

    # 隐藏刻度，保持干净的物理示意图风格
    ax.set_xticks([])
    ax.set_yticks([])

    # 将 x 的标签移到坐标轴最右侧，与 a 图和 c 图完美对应
    ax.text(2.75, y_min - 0.03 * (y_max - y_min), r"$x$",
            ha="center", va="top", fontsize=16, fontstyle='italic')

    # driven potential
    ax.plot(x, U_drv, color=C_BLUE, lw=2.0, zorder=2)

    # -------- Local fluctuation path (green) --------
    xs_local = np.array([
        -1.72, -1.63, -1.56, -1.49, -1.42, -1.35, -1.28,
        -1.21, -1.15, -1.09, -1.03, -0.98, -1.03, -1.11
    ])
    draw_schematic_path(
        ax, xs_local, I_drive, color=C_LOCAL,
        arrow_pairs=[(2, 4), (7, 9)],
        offset_scale=0.10, phase=0.10, lw=0.6, ls='--'  # <--- 修改线宽为 0.85，并设置为虚线
    )

    # -------- Barrier crossing path (orange-red) --------
    xs_cross = np.array([
        -1.56, -1.47, -1.38, -1.28, -1.18, -1.06, -0.93,
        -0.79, -0.63, -0.46, -0.27, -0.06,  0.15,  0.37,
         0.58,  0.79,  0.98
    ])
    draw_schematic_path(
        ax, xs_cross, I_drive, color=C_CROSS,
        arrow_pairs=[(2, 4), (7, 9), (12, 14)],
        offset_scale=0.12, phase=0.28, lw=0.6, ls='-.'  # <--- 修改线宽为 0.85，并设置为虚线
    )

    # start / end markers
    x_start = -1.55
    y_start = potential(x_start, I_drive)
    x_final = 0.92
    y_final = potential(x_final, I_drive)

    ax.scatter([x_start], [y_start], s=78, color=C_BLUE,
               edgecolors="white", linewidths=1.1, zorder=8)
    ax.scatter([x_final], [y_final], s=78, color=C_BLUE,
               edgecolors="white", linewidths=1.1, zorder=8)

    # 将 x_start 的 y 偏移量加大，使其向下移动，同时略微向右靠拢，视觉更平衡
    ax.text(x_start - 0.15, y_start - 0.95, r"$x(0)$", color=C_BLUE, fontsize=14)
    ax.text(x_final + 0.18, y_final - 0.10, r"$x(t_f)$", color=C_BLUE, fontsize=14)

    # local fluctuation label
    ax.annotate(
        "local\nfluctuation",
        xy=(-1.18, potential(-1.18, I_drive) + 0.18),
        xytext=(-0.92, 1.72),
        fontsize=10.8,
        ha="center", va="center",
        color=C_LOCAL,
        arrowprops=dict(
            arrowstyle='-|>',
            lw=0.80,
            color=C_LOCAL,
            connectionstyle='arc3,rad=0.18'
        )
    )

    # barrier crossing label
    ax.annotate(
        "barrier\ncrossing",
        xy=(-0.12, potential(-0.12, I_drive) + 0.12),
        xytext=(0.72, 1.02),
        fontsize=10.8,
        ha="center", va="center",
        color=C_CROSS,
        arrowprops=dict(
            arrowstyle='-|>',
            lw=0.80,
            color=C_CROSS,
            connectionstyle='arc3,rad=-0.12'
        )
    )

# ============================================================
# Panel (c)
# ============================================================
def draw_panel_c(ax, with_panel_text=True):
    y_max = 1.18 * pdf.max()

    ax.plot(x_pdf, pdf, color=C_BLACK, lw=2.0, zorder=3)
    ax.fill_between(x_pdf, 0, pdf, color=C_FILL, alpha=0.40, zorder=1)

    # light histogram background
    ax.hist(
        endpoints, bins=44, density=True,
        color="gray", alpha=0.10, edgecolor="none", zorder=0
    )

    # mean line
    ax.axvline(m1, color=C_BLUE, lw=1.3, ls=(0, (4, 2)), zorder=4)
    ax.scatter([m1], [0], s=62, color=C_BLUE, zorder=5)

    # width markers from ±2 sigma around mean
    ax.axvline(left_w,  color=C_ORANGE, lw=1.2, ls=":", zorder=4)
    ax.axvline(right_w, color=C_ORANGE, lw=1.2, ls=":", zorder=4)

    y_arrow = 0.36 * pdf.max()
    ax.annotate(
        "", xy=(right_w, y_arrow), xytext=(left_w, y_arrow),
        arrowprops=dict(arrowstyle="<->", lw=1.3, color=C_ORANGE)
    )

    # tail regions (fourth-moment intuition)
    tail_mask_l = x_pdf <= left_w
    tail_mask_r = x_pdf >= right_w
    ax.fill_between(x_pdf[tail_mask_l], 0, pdf[tail_mask_l], color=C_RED, alpha=0.45, zorder=2)
    ax.fill_between(x_pdf[tail_mask_r], 0, pdf[tail_mask_r], color=C_RED, alpha=0.45, zorder=2)

    clean_axes(ax)
    clean_axes(ax)
    
    # 1. 调整 x 轴范围为 -2 到 0.7，这样密度图会自动在视觉上“变胖”
    ax.set_xlim(-2.0, 0.7)
    ax.set_ylim(0, y_max)
    
    # 2. 调整 x(t_f) 标签到新坐标轴的最右端（即 x=0.7 的位置），并稍微下移
    ax.text(0.7, -0.05 * y_max, r"$x(t_f)$",
            ha="center", va="top", fontsize=16, fontstyle='italic')

    ax.set_ylabel(r"$P(x(t_f)\,|\,I)$", fontsize=16)

    # clean schematic-like appearance
    ax.set_yticks([])
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    # 3. 将顶部的 "Probability density..." 稍微往上移（y=1.02），避免与变胖的波峰冲突
    ax.text(0.50, 1.02, r"Probability density $P(x(t_f)\,|\,I)$",
            transform=ax.transAxes, fontsize=15, color=C_BLACK, ha="center")

    # ==========================================================
    # 4. 彻底精简底部文本，并整体向下移动，拉开与 X 轴的距离
    # ==========================================================

    # mean label (向下移动到 -0.09 * y_max)
    ax.text(
        m1, -0.09 * y_max,
        r"$\mathbb{E}[x]$",
        ha="center", va="top",
        fontsize=15, color=C_BLUE,
        clip_on=False
    )

    # second-moment label (放在橙色宽度箭头的右侧，位置保持不变)
    # 1. Spread scale label (修改为 2 sigma guide，避免与 E[x^2] 直接画等号)
    ax.text(
        right_w + 0.08, y_arrow,
        r"$2\sigma$ guide",
        ha="left", va="center",
        fontsize=14, color=C_ORANGE,
        clip_on=False
    )

    # 2. Tail region label (仅保留右侧的红色标注，避免左右重复，并修改文字)
    yr = np.interp(right_w + 0.25, x_pdf, pdf)
    ax.annotate(
        r"large-$|x|$ weighting",
        xy=(right_w + 0.15, yr * 0.25),
        xytext=(0.75, -0.15),  # 放置在右下方
        textcoords=ax.transAxes,
        ha="center", va="top",
        fontsize=14, color=C_RED,
        arrowprops=dict(arrowstyle='-|>', color=C_RED, lw=1.0),
        clip_on=False
    )

    # 3. 在图表右上角空白处添加原始矩(Raw channels)的定义说明
    channel_box = {
        "boxstyle": "round,pad=0.16",
        "facecolor": "white",
        "edgecolor": "0.82",
        "linewidth": 0.35,
        "alpha": 0.94,
    }

    ax.text(
        0.965,
        0.82,
        "Raw moment channels:\n"
        r"$m_1=\mathbb{E}[x]$" "\n"
        r"$m_2=\mathbb{E}[x^2]$" "\n"
        r"$m_4=\mathbb{E}[x^4]$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        multialignment="left",
        fontsize=9.0,
        linespacing=1.15,
        color=C_BLACK,
        bbox=channel_box,
        zorder=10,
    )

# ============================================================
# Individual figure makers (严格统一尺寸与边距，确保LaTeX排版完美对齐)
# ============================================================
def make_panel_a_figure():
    fig, ax = plt.subplots(figsize=(5.4, 4.8))  # 统一画布大小
    draw_panel_a(ax, with_panel_text=True)
    # 统一四个方向的边距
    fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.22)
    save_all_formats(fig, "fig1_a")
    plt.close(fig)

def make_panel_b_figure():
    fig, ax = plt.subplots(figsize=(5.4, 4.8))  # 统一画布大小
    draw_panel_b(ax, with_panel_text=True)
    # 统一四个方向的边距
    fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.22)
    save_all_formats(fig, "fig1_b")
    plt.close(fig)

def make_panel_c_figure():
    fig, ax = plt.subplots(figsize=(5.4, 4.8))  # 统一画布大小
    draw_panel_c(ax, with_panel_text=True)
    # 统一四个方向的边距
    fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.22)
    save_all_formats(fig, "fig1_c")
    plt.close(fig)

# ============================================================
# Combined figure
# ============================================================
def make_combined_figure():
    fig = plt.figure(figsize=(14.8, 8.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.08], wspace=0.12)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    draw_panel_a(ax1, with_panel_text=True)
    draw_panel_b(ax2, with_panel_text=True)
    draw_panel_c(ax3, with_panel_text=True)

    fig.suptitle(
        "Figure 1. Physical mechanism and Thermodynamic Response Spectroscopy",
        fontsize=20, fontweight="bold", y=0.985
    )

    # bottom summary box
    box = FancyBboxPatch(
        (0.28, 0.03), 0.46, 0.055,
        transform=fig.transFigure,
        boxstyle="round,pad=0.01,rounding_size=0.007",
        fc=C_BOXBG, ec="#444444", lw=1.0
    )
    fig.patches.append(box)

    fig.text(0.297, 0.055, "Thermodynamic Response Spectroscopy:", fontsize=16,
             fontweight="bold", ha="left", va="center", color=C_BLACK)
    fig.text(0.575, 0.055, r"$[ $", fontsize=18, ha="left", va="center", color=C_BLACK)
    fig.text(0.595, 0.055, r"$\mathbb{E}[x]$", fontsize=18, ha="left", va="center", color=C_BLUE)
    fig.text(0.645, 0.055, r"$,\ $", fontsize=18, ha="left", va="center", color=C_BLACK)
    fig.text(0.660, 0.055, r"$\mathbb{E}[x^2]$", fontsize=18, ha="left", va="center", color=C_ORANGE)
    fig.text(0.725, 0.055, r"$,\ $", fontsize=18, ha="left", va="center", color=C_BLACK)
    fig.text(0.740, 0.055, r"$\mathbb{E}[x^4]$", fontsize=18, ha="left", va="center", color=C_RED)
    fig.text(0.803, 0.055, r"$ ]$", fontsize=18, ha="left", va="center", color=C_BLACK)

    fig.subplots_adjust(left=0.04, right=0.99, top=0.89, bottom=0.18)
    save_all_formats(fig, "figure1_thermodynamic_response_spectroscopy")
    plt.close(fig)

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    make_panel_a_figure()
    make_panel_b_figure()
    make_panel_c_figure()
    make_combined_figure()

    print("Saved files in:", OUTDIR)
    for name in [
        "fig1_a", "fig1_b", "fig1_c",
        "figure1_thermodynamic_response_spectroscopy"
    ]:
        print(f"  {name}.png")
        print(f"  {name}.pdf")
        print(f"  {name}.eps")
