#!/usr/bin/env python3
"""
Generate high-DPI academic figures from C++ experiment CSV outputs.
Run inside conda environment `fecenv`.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["font.size"] = 10.5
    plt.rcParams["axes.titlesize"] = 11.5
    plt.rcParams["axes.labelsize"] = 10.5
    plt.rcParams["legend.fontsize"] = 9.2


COLORS = {
    "mixed": "#475569",
    "truth": "#16A34A",
    "lms1": "#2563EB",
    "lms2": "#0EA5E9",
    "rls1": "#EA580C",
    "rls2": "#DC2626",
}


def plot_fig1_waveforms(csv_dir: str, fig_dir: str):
    df = pd.read_csv(os.path.join(csv_dir, "exp3_waveforms_ch20.csv"))
    # Select clean 5-second steady-state segment (30s to 35s)
    seg = df[(df["time_s"] >= 30.0) & (df["time_s"] <= 35.0)]
    t = seg["time_s"].values

    def save_4panel(out_name, suptitle, panels):
        fig, axes = plt.subplots(4, 1, figsize=(11.5, 8.0), sharex=True)
        fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.985)
        for ax, (sig, col, title, overlay, lbl) in zip(axes, panels):
            ax.plot(t, sig, color=col, linewidth=1.2, label=lbl)
            if overlay is not None:
                ax.plot(t, overlay, color=COLORS["truth"], linewidth=1.05, linestyle="--", alpha=0.88, label="f_true 真值")
                ax.legend(loc="upper right", frameon=True, framealpha=0.88)
            ax.set_title(title, loc="left", pad=4, fontweight="bold")
            ax.set_ylabel("幅值 (nu)")
            ax.set_xlim(30.0, 35.0)
        axes[-1].set_xlabel("时间 (s)")
        plt.tight_layout(rect=[0, 0, 1, 0.962])
        out = os.path.join(fig_dir, out_name)
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")

    # Figure 1a: LMS (Raw -> 1-Ref LMS -> 2-Ref LMS -> Ground-Truth fECG)
    save_4panel(
        "fig1a_waveforms_lms_ch20.png",
        "FECGSYNDB 胎儿心电 LMS 提取波形对比（sub01_snr06dB_l1_c0, Ch 20, M=16, 稳态段 30–35 s）",
        [
            (seg["d_abd"].values, COLORS["mixed"], "(a) 原始腹部混合信号 d(n)  [SNR_in = -2.74 dB]", None, "d(n)"),
            (seg["e_lms_1ref"].values, COLORS["lms1"], "(b) 单参考 LMS 提取结果  [SNR_out = +3.29 dB, ΔSNR = +6.02 dB, r = 0.823]", None, "单参考 LMS"),
            (seg["e_lms_2ref"].values, COLORS["lms2"], "(c) 双参考 LMS 提取结果（叠绘虚线为真值）  [SNR_out = +7.11 dB, ΔSNR = +9.84 dB, r = 0.913]", seg["f_true"].values, "双参考 LMS"),
            (seg["f_true"].values, COLORS["truth"], "(d) 仿真真实胎儿心电信号 f_true(n)", None, "f_true(n)"),
        ],
    )

    # Figure 1b: RLS (Raw -> 1-Ref RLS -> 2-Ref RLS -> Ground-Truth fECG)
    save_4panel(
        "fig1b_waveforms_rls_ch20.png",
        "FECGSYNDB 胎儿心电 RLS 提取波形对比（sub01_snr06dB_l1_c0, Ch 20, M=16, 稳态段 30–35 s）",
        [
            (seg["d_abd"].values, COLORS["mixed"], "(a) 原始腹部混合信号 d(n)  [SNR_in = -2.74 dB]", None, "d(n)"),
            (seg["e_rls_1ref"].values, COLORS["rls1"], "(b) 单参考 RLS 提取结果  [SNR_out = +3.54 dB, ΔSNR = +6.28 dB, r = 0.830]", None, "单参考 RLS"),
            (seg["e_rls_2ref"].values, COLORS["rls2"], "(c) 双参考 RLS 提取结果（叠绘虚线为真值）  [SNR_out = +10.92 dB, ΔSNR = +13.66 dB, r = 0.961]", seg["f_true"].values, "双参考 RLS"),
            (seg["f_true"].values, COLORS["truth"], "(d) 仿真真实胎儿心电信号 f_true(n)", None, "f_true(n)"),
        ],
    )


def plot_fig2_convergence(csv_dir: str, fig_dir: str):
    df_lms = pd.read_csv(os.path.join(csv_dir, "exp1_lms_convergence.csv"))
    df_cmp = pd.read_csv(os.path.join(csv_dir, "exp3_convergence_compare.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.suptitle(
        "自适应滤波器收敛过程对比（滑动窗口 1 s 均方误差 MSE, Ch 20, snr06dB, M=16）",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: LMS different step sizes
    t = df_lms["time_s"].values
    lms_styles = [
        ("mse_alpha_0.002", r"$\alpha = 0.002$ (慢收敛)", "#1D4ED8", "-"),
        ("mse_alpha_0.01",  r"$\alpha = 0.01$ (折中)", "#059669", "-"),
        ("mse_alpha_0.05",  r"$\alpha = 0.05$ (快但稳态略大)", "#D97706", "--"),
        ("mse_alpha_0.15",  r"$\alpha = 0.15$ (过冲/高失调)", "#DC2626", ":"),
    ]
    for col, label, color, ls in lms_styles:
        if col in df_lms.columns:
            mse_db = 10.0 * np.log10(np.maximum(df_lms[col].values, 1e-12))
            ax1.plot(t, mse_db, label=label, color=color, linestyle=ls, linewidth=1.6)
    ax1.axvline(5.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.text(5.4, ax1.get_ylim()[1] - 0.8 if ax1.get_ylim()[1] > -10 else -6, "稳态评价起点 (5 s)", color="#475569", fontsize=8.8)
    ax1.set_title("(a) 单参考 LMS 不同步长比例收敛曲线", fontweight="bold")
    ax1.set_xlabel("时间 (s)")
    ax1.set_ylabel("滑动 MSE (dB)")
    ax1.set_xlim(0, 30)
    ax1.set_ylim(-20, -4)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: 1-Ref & 2-Ref LMS vs RLS
    t2 = df_cmp["time_s"].values
    cmp_styles = [
        ("mse_lms_1ref", "1-Ref LMS (Ch 34)", COLORS["lms1"], "--"),
        ("mse_lms_2ref", "2-Ref LMS (Ch 34+33)", COLORS["lms2"], "-"),
        ("mse_rls_1ref", "1-Ref RLS (Ch 34)", COLORS["rls1"], "--"),
        ("mse_rls_2ref", "2-Ref RLS (Ch 34+33)", COLORS["rls2"], "-"),
    ]
    for col, label, color, ls in cmp_styles:
        mse_db = 10.0 * np.log10(np.maximum(df_cmp[col].values, 1e-12))
        ax2.plot(t2, mse_db, label=label, color=color, linestyle=ls, linewidth=1.7)
    ax2.axvline(5.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_title("(b) 单/双参考 LMS 与 RLS 收敛速度与稳态误差对比", fontweight="bold")
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("滑动 MSE (dB)")
    ax2.set_xlim(0, 60)
    ax2.set_ylim(-26, -6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(fig_dir, "fig2_convergence_curves.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3_param_sensitivity(csv_dir: str, fig_dir: str):
    df1 = pd.read_csv(os.path.join(csv_dir, "exp1_lms_sweep.csv"))
    df2 = pd.read_csv(os.path.join(csv_dir, "exp2_rls_sweep.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.suptitle(
        "控制参数与滤波器阶数敏感性分析（Ch 20, snr06dB, 单参考 Ch 34）",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    order_colors = {8: "#2563EB", 16: "#DC2626", 32: "#059669", 64: "#9333EA"}
    order_markers = {8: "o", 16: "s", 32: "^", 64: "D"}

    # Panel A: LMS SNR_out vs alpha
    for M in [8, 16, 32, 64]:
        sub = df1[(df1["order_M"] == M) & (df1["diverged"] == 0)]
        ax1.plot(
            sub["alpha_ratio"],
            sub["snr_out_db"],
            marker=order_markers[M],
            color=order_colors[M],
            linewidth=1.7,
            markersize=5.5,
            label=f"M = {M}",
        )
    ax1.set_xscale("log")
    ax1.set_title("(a) LMS：输出信噪比随步长比例 α = μ/μ_max 变化", fontweight="bold")
    ax1.set_xlabel("步长比例 α = μ / μ_max（对数刻度）")
    ax1.set_ylabel("稳态输出 SNR_out (dB)")
    ax1.axhline(-2.74, color="#64748B", linestyle=":", linewidth=1.2, label="输入 SNR_in (-2.74 dB)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: RLS SNR_out vs lambda
    lam_labels = ["0.98", "0.99", "0.995", "0.999", "0.9999"]
    x_pos = np.arange(len(lam_labels))
    for M in [8, 16, 32, 64]:
        sub = df2[(df2["order_M"] == M) & (df2["diverged"] == 0)].sort_values("lambda")
        ax2.plot(
            x_pos[: len(sub)],
            sub["snr_out_db"].values,
            marker=order_markers[M],
            color=order_colors[M],
            linewidth=1.7,
            markersize=5.5,
            label=f"M = {M}",
        )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(lam_labels)
    ax2.set_title("(b) RLS：输出信噪比随遗忘因子 λ 变化（δ = 0.01）", fontweight="bold")
    ax2.set_xlabel("遗忘因子 λ")
    ax2.set_ylabel("稳态输出 SNR_out (dB)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(fig_dir, "fig3_param_sensitivity.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_dual_ref_and_complexity(csv_dir: str, fig_dir: str):
    df4 = pd.read_csv(os.path.join(csv_dir, "exp4_single_vs_dual_ref.csv"))
    df3 = pd.read_csv(os.path.join(csv_dir, "exp3_lms_vs_rls_orders.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))
    fig.suptitle(
        "多参考通道增益与算法计算复杂度分析（FECGSYNDB snr06dB）",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 1-Ref vs 2-Ref SNR Improvement on Ch20 and Ch21
    methods = [
        (0, "1-Ref LMS", COLORS["lms1"]),
        (1, "2-Ref LMS", COLORS["lms2"]),
        (2, "1-Ref RLS", COLORS["rls1"]),
        (3, "2-Ref RLS", COLORS["rls2"]),
    ]
    channels = [20, 21]
    x = np.arange(len(channels))
    width = 0.19

    for idx, (mid, label, color) in enumerate(methods):
        vals = [df4[(df4["channel"] == ch) & (df4["method_id"] == mid)]["snr_imp_db"].values[0] for ch in channels]
        corrs = [df4[(df4["channel"] == ch) & (df4["method_id"] == mid)]["correlation"].values[0] for ch in channels]
        offset = (idx - 1.5) * width
        bars = ax1.bar(x + offset, vals, width=width * 0.92, label=label, color=color, edgecolor="white", linewidth=0.7)
        for b, v, r in zip(bars, vals, corrs):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.35,
                f"+{v:.1f}\n(r={r:.2f})",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Ch 20 (SNR_in = -2.74 dB)", "Ch 21 (SNR_in = -6.02 dB)"])
    ax1.set_ylabel("信噪比改善 ΔSNR (dB)")
    ax1.set_ylim(0, 18.8)
    ax1.set_title("(a) 单参考 vs 双参考 ANC 性能对比（M = 16）", fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92)

    # Panel B: Runtime & Memory scaling across M = 8, 16, 32, 64
    lms_ord = df3[df3["algo_id"] == 0].sort_values("order_M")
    rls_ord = df3[df3["algo_id"] == 1].sort_values("order_M")
    M_vals = lms_ord["order_M"].values

    l1 = ax2.plot(M_vals, lms_ord["elapsed_ms"].values, "o-", color=COLORS["lms1"], linewidth=2.0, markersize=6, label="LMS 耗时 (ms, 左轴)")
    l2 = ax2.plot(M_vals, rls_ord["elapsed_ms"].values, "s-", color=COLORS["rls2"], linewidth=2.0, markersize=6, label="RLS 耗时 (ms, 左轴)")
    ax2.set_xlabel("滤波器阶数 M（60 s / 15,000 点处理）")
    ax2.set_ylabel("运行耗时 (ms)")
    ax2.set_xticks(M_vals)
    ax2.set_title("(b) LMS O(M) 与 RLS O(M²) 运行耗时及内存扩展性", fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l3 = ax2_r.plot(M_vals, lms_ord["memory_bytes"].values / 1024.0, "o--", color=COLORS["lms2"], linewidth=1.4, markersize=5, label="LMS 内存 (KB, 右轴)")
    l4 = ax2_r.plot(M_vals, rls_ord["memory_bytes"].values / 1024.0, "s--", color=COLORS["rls1"], linewidth=1.4, markersize=5, label="RLS 内存 (KB, 右轴)")
    ax2_r.set_ylabel("滤波器状态内存 (KB)")
    ax2_r.grid(False)

    lines = l1 + l2 + l3 + l4
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper left", frameon=True, framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(fig_dir, "fig4_dual_ref_and_complexity.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig5_noise_robustness(csv_dir: str, fig_dir: str):
    df = pd.read_csv(os.path.join(csv_dir, "exp4b_noise_levels.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    fig.suptitle(
        "不同背景噪声等级下的算法鲁棒性对比（sub01_l1_c0, M = 16）",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    methods = [
        (0, "1-Ref LMS", COLORS["lms1"]),
        (1, "2-Ref LMS", COLORS["lms2"]),
        (2, "1-Ref RLS", COLORS["rls1"]),
        (3, "2-Ref RLS", COLORS["rls2"]),
    ]
    noise_levels = [0, 6, 12]
    x = np.arange(len(noise_levels))
    width = 0.19

    for ax, ch_num, panel_tag in zip(axes, [20, 21], ["(a) 腹部通道 Ch 20", "(b) 腹部通道 Ch 21"]):
        for idx, (mid, label, color) in enumerate(methods):
            vals = [
                df[(df["channel"] == ch_num) & (df["noise_snr_db"] == snr) & (df["method_id"] == mid)]["snr_imp_db"].values[0]
                for snr in noise_levels
            ]
            offset = (idx - 1.5) * width
            bars = ax.bar(x + offset, vals, width=width * 0.92, label=label, color=color, edgecolor="white", linewidth=0.7)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.35,
                    f"+{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["0 dB (强噪声)", "6 dB (中等噪声)", "12 dB (低噪声)"])
        ax.set_xlabel("背景肌电噪声等级 (SNR_mn)")
        ax.set_title(panel_tag, fontweight="bold")
        ax.set_ylim(0, 23.0)

    axes[0].set_ylabel("信噪比改善 ΔSNR (dB)")
    axes[0].legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(fig_dir, "fig5_noise_level_robustness.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    csv_dir = os.path.join(project_root, "results", "csv")
    fig_dir = os.path.join(project_root, "results", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    setup_style()
    plot_fig1_waveforms(csv_dir, fig_dir)
    plot_fig2_convergence(csv_dir, fig_dir)
    plot_fig3_param_sensitivity(csv_dir, fig_dir)
    plot_fig4_dual_ref_and_complexity(csv_dir, fig_dir)
    plot_fig5_noise_robustness(csv_dir, fig_dir)
    print("All figures generated successfully.")


if __name__ == "__main__":
    main()
