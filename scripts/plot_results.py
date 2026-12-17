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


def plot_fig6_qrs_detection(csv_dir: str, fig_dir: str):
    qrs_csv = os.path.join(csv_dir, "exp5_qrs_detection.csv")
    peaks_csv = os.path.join(csv_dir, "exp5_qrs_peaks_ch20.csv")
    wf_csv = os.path.join(csv_dir, "exp3_waveforms_ch20.csv")
    if not (os.path.exists(qrs_csv) and os.path.exists(peaks_csv) and os.path.exists(wf_csv)):
        print("Skipping fig6_qrs_detection (missing Exp 5 or waveform CSV).")
        return

    df_qrs = pd.read_csv(qrs_csv)
    df_pk = pd.read_csv(peaks_csv)
    df_wf = pd.read_csv(wf_csv)

    fig = plt.figure(figsize=(12.6, 7.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.34, wspace=0.14)
    ax_top = fig.add_subplot(gs[0, :])
    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b2 = fig.add_subplot(gs[1, 1], sharey=ax_b1)

    fig.suptitle(
        "实验 5：胎儿 QRS 波 R 峰检测效果与跨噪声 F1 对比（FECGSYNDB, sub01_l1_c0, M = 16, 稳态段 5–60 s）",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    t0, t1 = 30.0, 35.0
    seg = df_wf[(df_wf["time_s"] >= t0) & (df_wf["time_s"] <= t1)]
    t = seg["time_s"].values
    sig = seg["e_rls_2ref"].values
    ax_top.plot(t, sig, color=COLORS["rls2"], linewidth=1.25, label="双参考 RLS 提取信号 e(n)", zorder=2)

    ref_seg = df_pk[(df_pk["kind"] == "ref") & (df_pk["time_s"] >= t0) & (df_pk["time_s"] <= t1)]
    det_seg = df_pk[(df_pk["kind"] == "det") & (df_pk["method_id"] == 4) & (df_pk["time_s"] >= t0) & (df_pk["time_s"] <= t1)]

    ymin, ymax = sig.min(), sig.max()
    yr = ymax - ymin if ymax > ymin else 1.0
    ax_top.set_ylim(ymin - 0.16 * yr, ymax + 0.22 * yr)

    first_ref = True
    for rt in ref_seg["time_s"].values:
        ax_top.axvline(
            rt, color=COLORS["truth"], linestyle=":", linewidth=1.05, alpha=0.78,
            label="参考标注 fQRS (.qrs)" if first_ref else None, zorder=1
        )
        first_ref = False

    tp_rows = det_seg[det_seg["is_tp"] == 1]
    fp_rows = det_seg[det_seg["is_tp"] == 0]
    if len(tp_rows) > 0:
        idx_tp = tp_rows["sample_idx"].astype(int).values
        ax_top.scatter(
            tp_rows["time_s"].values, df_wf["e_rls_2ref"].values[idx_tp],
            color="#15803D", edgecolor="white", linewidth=0.9, s=58, zorder=4,
            label="正确检出 R 峰 (TP)"
        )
    if len(fp_rows) > 0:
        idx_fp = fp_rows["sample_idx"].astype(int).values
        ax_top.scatter(
            fp_rows["time_s"].values, df_wf["e_rls_2ref"].values[idx_fp],
            color="#DC2626", marker="x", linewidth=1.8, s=64, zorder=5,
            label="误检 R 峰 (FP)"
        )

    r_row = df_qrs[(df_qrs["noise_snr_db"] == 6) & (df_qrs["channel"] == 20) & (df_qrs["method_id"] == 4)].iloc[0]
    summary_txt = (
        f"5–60 s 全段指标 (容差 ±48 ms): "
        f"TP={int(r_row['tp'])}, FP={int(r_row['fp'])}, FN={int(r_row['fn'])}  |  "
        f"Se={r_row['sensitivity_pct']:.2f}%, PPV={r_row['ppv_pct']:.2f}%, F1={r_row['f1_pct']:.2f}%  |  "
        f"MAE={r_row['mae_ms']:.2f} ms  |  FHR={r_row['fhr_det_bpm']:.2f} bpm"
    )
    ax_top.text(
        0.012, 0.94, summary_txt, transform=ax_top.transAxes,
        va="top", ha="left", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95)
    )
    ax_top.set_title("(a) 双参考 RLS 提取波形与 R 峰检测定位（snr06dB, Ch 20, 稳态段 30–35 s）", loc="left", fontweight="bold")
    ax_top.set_xlabel("时间 (s)")
    ax_top.set_ylabel("幅值 (nu)")
    ax_top.set_xlim(t0, t1)
    ax_top.legend(loc="lower right", ncol=3, frameon=True, framealpha=0.92)

    methods = [
        (0, "原始 d(n)", "#94A3B8"),
        (1, "1-Ref LMS", COLORS["lms1"]),
        (2, "2-Ref LMS", COLORS["lms2"]),
        (3, "1-Ref RLS", COLORS["rls1"]),
        (4, "2-Ref RLS", COLORS["rls2"]),
    ]
    noise_levels = [0, 6, 12]
    x = np.arange(len(noise_levels))
    width = 0.16

    for ax, ch_num, panel_tag in zip([ax_b1, ax_b2], [20, 21], ["(b) 腹部通道 Ch 20：F1 对比", "(c) 腹部通道 Ch 21：F1 对比"]):
        ax.axhline(100.0, color=COLORS["truth"], linestyle="--", linewidth=1.0, alpha=0.65, label="f_true 真值上限 (100%)")
        for idx, (mid, label, color) in enumerate(methods):
            vals = [
                df_qrs[(df_qrs["channel"] == ch_num) & (df_qrs["noise_snr_db"] == snr) & (df_qrs["method_id"] == mid)]["f1_pct"].values[0]
                for snr in noise_levels
            ]
            offset = (idx - 2.0) * width
            bars = ax.bar(x + offset, vals, width=width * 0.90, label=label, color=color, edgecolor="white", linewidth=0.6)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.4,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["0 dB (强噪声)", "6 dB (中等噪声)", "12 dB (母体强主导)"])
        ax.set_xlabel("FECGSYNDB 记录噪声标称等级 (SNR_mn)")
        ax.set_title(panel_tag, loc="left", fontweight="bold")
        ax.set_ylim(0, 114.0)

    ax_b1.set_ylabel("R 峰检测 F1 分数 (%)")
    plt.setp(ax_b2.get_yticklabels(), visible=False)
    handles, labels = ax_b1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=6,
        frameon=True, framealpha=0.95, fontsize=8.8,
        bbox_to_anchor=(0.52, 0.008)
    )

    fig.subplots_adjust(left=0.06, right=0.98, top=0.915, bottom=0.125)
    out = os.path.join(fig_dir, "fig6_qrs_detection.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig7_real2020_validation(csv_dir: str, fig_dir: str):
    best_csv = os.path.join(csv_dir, "exp6_real2020_best.csv")
    wf_csv = os.path.join(csv_dir, "exp6_real2020_sample_wf.csv")
    pk_csv = os.path.join(csv_dir, "exp6_real2020_sample_peaks.csv")
    if not (os.path.exists(best_csv) and os.path.exists(wf_csv) and os.path.exists(pk_csv)):
        print("Skipping fig7_real2020_validation (missing Exp 6 CSV outputs).")
        return

    df_best = pd.read_csv(best_csv)
    df_wf = pd.read_csv(wf_csv)
    df_pk = pd.read_csv(pk_csv)
    rec_id = int(df_pk["rec_id"].iloc[0])
    abd_ch = int(df_pk["abd_ch"].iloc[0])

    fig = plt.figure(figsize=(13.2, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.78, 0.85, 1.18], hspace=0.40, wspace=0.18)
    ax_raw = fig.add_subplot(gs[0, :])
    ax_rls = fig.add_subplot(gs[1, :], sharex=ax_raw)
    ax_bar = fig.add_subplot(gs[2, 0])
    ax_rec = fig.add_subplot(gs[2, 1])

    fig.suptitle(
        "实验 6：2020 真实孕妇临床数据集验证（Data in Brief 2020, 21 例 × 15 s @ 256 Hz, M = 16, 稳态段 2–15 s）",
        fontsize=12.5,
        fontweight="bold",
        y=0.982,
    )

    # Top waveforms: 5.0 - 10.0 s
    t0, t1 = 5.0, 10.0
    seg = df_wf[(df_wf["time_s"] >= t0) & (df_wf["time_s"] <= t1)]
    t = seg["time_s"].values
    ref_seg = df_pk[(df_pk["kind"] == "ref") & (df_pk["time_s"] >= t0) & (df_pk["time_s"] <= t1)]
    det_seg = df_pk[(df_pk["kind"] == "det") & (df_pk["time_s"] >= t0) & (df_pk["time_s"] <= t1)]

    ax_raw.plot(t, seg["a_raw"].values, color=COLORS["mixed"], linewidth=1.05, label=f"原始腹部导联 a{abd_ch}（含强母体干扰）")
    for k, rt in enumerate(ref_seg["time_s"].values):
        ax_raw.axvline(rt, color=COLORS["truth"], linestyle=":", linewidth=0.9, alpha=0.65,
                       label="专家标注 fQRS" if k == 0 else None)
    raw_row = df_best[(df_best["rec_id"] == rec_id) & (df_best["method_id"] == 0)].iloc[0]
    ax_raw.set_title(
        f"(a1) 真实腹部原始信号（R{rec_id:02d}, 导联 a{abd_ch}, 直接检测 F1 = {raw_row['f1_pct']:.1f}%）",
        loc="left", fontweight="bold"
    )
    ax_raw.set_ylabel("幅值 (μV)")
    ax_raw.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9, fontsize=8.8)
    plt.setp(ax_raw.get_xticklabels(), visible=False)

    ax_rls.plot(t, seg["e_rls_3ref"].values, color=COLORS["rls2"], linewidth=1.15, label="3-Ref RLS 提取信号 e(n)")
    for k, rt in enumerate(ref_seg["time_s"].values):
        ax_rls.axvline(rt, color=COLORS["truth"], linestyle=":", linewidth=0.9, alpha=0.70,
                       label="专家标注 fQRS" if k == 0 else None)
    tp_rows = det_seg[det_seg["is_tp"] == 1]
    fp_rows = det_seg[det_seg["is_tp"] == 0]
    if len(tp_rows) > 0:
        idx_tp = tp_rows["sample_idx"].astype(int).values
        ax_rls.scatter(
            tp_rows["time_s"].values, df_wf["e_rls_3ref"].values[idx_tp],
            color="#15803D", edgecolor="white", linewidth=0.8, s=50, zorder=4, label="正确检出 (TP)"
        )
    if len(fp_rows) > 0:
        idx_fp = fp_rows["sample_idx"].astype(int).values
        ax_rls.scatter(
            fp_rows["time_s"].values, df_wf["e_rls_3ref"].values[idx_fp],
            color="#DC2626", marker="x", linewidth=1.7, s=56, zorder=5, label="误检 (FP)"
        )
    rls_row = df_best[(df_best["rec_id"] == rec_id) & (df_best["method_id"] == 6)].iloc[0]
    ax_rls.set_title(
        f"(a2) 3-Ref RLS 提取结果与 R 峰检测（R{rec_id:02d}, 导联 a{abd_ch}, "
        f"2–15 s F1 = {rls_row['f1_pct']:.1f}%, MAE = {rls_row['mae_ms']:.2f} ms）",
        loc="left", fontweight="bold"
    )
    ax_rls.set_xlabel("时间 (s)")
    ax_rls.set_ylabel("幅值 (μV)")
    ax_rls.set_xlim(t0, t1)
    rmin, rmax = seg["e_rls_3ref"].min(), seg["e_rls_3ref"].max()
    rr = rmax - rmin if rmax > rmin else 1.0
    ax_rls.set_ylim(rmin - 0.14 * rr, rmax + 0.34 * rr)
    ax_rls.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=8.8)

    # Bottom-left: Overall Micro-F1 (%) bar chart across 21 records (best of 3 abdominal leads)
    method_meta = [
        (0, "Raw\na(n)", "#94A3B8"),
        (1, "1-Ref\nLMS", "#60A5FA"),
        (2, "2-Ref\nLMS", "#2563EB"),
        (3, "3-Ref\nLMS", "#1D4ED8"),
        (4, "1-Ref\nRLS", "#FB923C"),
        (5, "2-Ref\nRLS", "#EA580C"),
        (6, "3-Ref\nRLS", "#DC2626"),
        (7, "Author\nfECG*", "#7C3AED"),
    ]
    micro_f1 = []
    macro_f1 = []
    macro_sd = []
    labels = []
    colors = []
    for mid, lbl, col in method_meta:
        sub = df_best[df_best["method_id"] == mid]
        tp = sub["tp"].sum()
        fp = sub["fp"].sum()
        fn = sub["fn"].sum()
        se = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ppv = 100.0 * tp / (tp + fp) if (tp + fp) > 0 else 0.0
        mf1 = 2.0 * se * ppv / (se + ppv) if (se + ppv) > 0 else 0.0
        micro_f1.append(mf1)
        macro_f1.append(sub["f1_pct"].mean())
        macro_sd.append(sub["f1_pct"].std(ddof=0))
        labels.append(lbl)
        colors.append(col)

    xb = np.arange(len(method_meta))
    bars = ax_bar.bar(xb, micro_f1, width=0.62, color=colors, edgecolor="white", linewidth=0.8)
    for b, v in zip(bars, micro_f1):
        ax_bar.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(labels, fontsize=8.4)
    ax_bar.set_ylabel("总体 Micro-F1 分数 (%)")
    ax_bar.set_ylim(0, 116)
    ax_bar.set_title("(b) 21 例总计 Micro-F1 对比（最佳腹部导联，635 拍）", loc="left", fontweight="bold")
    ax_bar.text(0.02, 0.96, "*Author fECG：数据集作者原预提取信号（经同一 QRSDetector 评测，仅供对照）",
                transform=ax_bar.transAxes, va="top", fontsize=7.6, color="#475569")

    # Bottom-right: Per-record F1 (%) across R01-R21
    recs = np.arange(1, 22)
    f1_raw = [df_best[(df_best["rec_id"] == r) & (df_best["method_id"] == 0)]["f1_pct"].values[0] for r in recs]
    f1_lms2 = [df_best[(df_best["rec_id"] == r) & (df_best["method_id"] == 2)]["f1_pct"].values[0] for r in recs]
    f1_rls1 = [df_best[(df_best["rec_id"] == r) & (df_best["method_id"] == 4)]["f1_pct"].values[0] for r in recs]
    f1_rls3 = [df_best[(df_best["rec_id"] == r) & (df_best["method_id"] == 6)]["f1_pct"].values[0] for r in recs]

    ax_rec.plot(recs, f1_rls3, "o-", color=COLORS["rls2"], linewidth=1.9, markersize=5.2, label="3-Ref RLS (均 92.4%)")
    ax_rec.plot(recs, f1_rls1, "s--", color=COLORS["rls1"], linewidth=1.25, markersize=4.0, alpha=0.85, label="1-Ref RLS (均 80.3%)")
    ax_rec.plot(recs, f1_lms2, "^:", color=COLORS["lms1"], linewidth=1.25, markersize=4.0, alpha=0.85, label="2-Ref LMS (均 81.3%)")
    ax_rec.plot(recs, f1_raw, "x-", color="#94A3B8", linewidth=1.0, markersize=4.0, alpha=0.75, label="原始 a(n) (均 27.6%)")
    ax_rec.set_xticks(recs)
    ax_rec.set_xticklabels([f"{r}" for r in recs], fontsize=8.0)
    ax_rec.set_xlabel("真实临床记录编号 (R01–R21)")
    ax_rec.set_ylabel("单条记录 F1 (%)")
    ax_rec.set_ylim(-2, 108)
    ax_rec.set_title("(c) 逐例 F1 分布对比（展示个体与导联差异）", loc="left", fontweight="bold")
    ax_rec.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, fontsize=8.0)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.925, bottom=0.075)
    out = os.path.join(fig_dir, "fig7_real2020_validation.png")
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
    plot_fig6_qrs_detection(csv_dir, fig_dir)
    plot_fig7_real2020_validation(csv_dir, fig_dir)
    print("All figures generated successfully.")


if __name__ == "__main__":
    main()
