#!/usr/bin/env python3
"""
Plot raw CSV signal decomposition to demonstrate that processed CSV files
faithfully reconstruct the original WFDB waveforms and show the physical
difference between maternal reference channels Ch 34 and Ch 33.
Run inside conda environment `fecenv`.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    csv_path = os.path.join(project_root, "data", "processed", "sub01_snr06dB_l1_c0_ch20_60s.csv")
    out_dir = os.path.join(project_root, "results", "figures")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    seg = df[(df["time_s"] >= 10.0) & (df["time_s"] <= 14.0)]
    t = seg["time_s"].values

    fig, axes = plt.subplots(6, 1, figsize=(11.0, 10.5), sharex=True)
    fig.suptitle(
        "从处理好的 CSV 还原原始信号波形（sub01_snr06dB_l1_c0, Ch 20, 10–14 s @ 250 Hz）",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    panels = [
        (seg["d_abd"], "#334155", "(1) 腹部混合信号 d_abd = m_abd + f_true + v_abd（ANC 主输入，母体大幅值掩盖胎儿）"),
        (seg["m_abd"], "#DC2626", "(2) 腹部母体心电成分 m_abd（主要干扰源，心率约 108 bpm）"),
        (seg["f_true"], "#16A34A", "(3) 腹部胎儿心电真值 f_true（目标信号，心率约 143 bpm，频率更高、幅值更弱）"),
        (seg["v_abd"], "#9333EA", "(4) 腹部肌电背景噪声 v_abd = noise1 + noise2（随机宽带干扰）"),
        (seg["x_ref34"], "#2563EB", "(5) 胸部母体参考通道 1：x_ref34（Ch 34，幅值最强 RMS=1.23，几乎无胎儿成分）"),
        (seg["x_ref33"], "#0284C7", "(6) 胸部母体参考通道 2：x_ref33（Ch 33，不同空间投影 RMS=0.59，与 Ch 34 相关性仅 0.44）"),
    ]

    for ax, (sig, color, title) in zip(axes, panels):
        ax.plot(t, sig.values, color=color, linewidth=1.15)
        ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", pad=3)
        ax.set_ylabel("幅值 (nu)", fontsize=9.5)
        ax.set_xlim(10.0, 14.0)

    axes[-1].set_xlabel("时间 (s)   [注：250 Hz 采样，每 1 秒包含 250 个离散采样点，相邻点间隔 4 ms]", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.968])
    out_path = os.path.join(out_dir, "fig0_raw_csv_decomposition.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
