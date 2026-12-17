# FetalECG

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

基于独立 **C++17** 实现的 **单参考与双参考自适应噪声抵消（ANC）** 非侵入式胎儿心电（NI-fECG）提取工程，围绕经典 **LMS** 与 **RLS** 算法在公开仿真库 PhysioNet **FECGSYNDB v1.0.0** 上开展系统定量性能评测。

---

## 当前实现内容

目前仓库完整实现并评测了 **单参考（1-Ref）** 与 **双参考（2-Ref）** 自适应母体心电抵消方案：

- **核心算法**：纯 C++17 实现（`double` 双精度、零第三方 C++ 依赖）的 **LMS**（$O(L)$）与 **RLS**（$O(L^2)$）滤波器，采用统一的多参考输入参考矩阵拼接 $\mathbf{U}(n) \in \mathbb{R}^{(K \cdot M) \times 1}$（$K \in \{1, 2, 3\}$）。
- **实验数据集**：
  - **仿真数据（PhysioNet `FECGSYNDB v1.0.0`）**：`sub01_snr{00,06,12}dB_l1_c0`，采样率 250 Hz，每段 60 s = 15,000 点，腹部主通道 `Ch 20` 与 `Ch 21`，胸部参考 `Ch 34`（单参考）与 `Ch 33`（双参考）。
  - **真实临床数据（*Data in Brief* 2020，DOI: `10.1016/j.dib.2020.106399`，Mendeley `64zy9f2dkf/1`）**：17 名孕妇共 21 组 15 s 真实记录（3 路母体胸部导联 + 3 路腹部导联 + 专家胎儿 R 峰标注），经零相位 `1–100 Hz` 带通与 `50 Hz` 陷波滤波后精确 8 倍降采样至 `256 Hz`（每段 3,840 点）。
- **已实现实验（`Exp 0` – `Exp 6`）**：
  - `Exp 0`：人工可控混合信号验证，确认单/双参考 LMS 与 RLS 滤波器正确收敛。
  - `Exp 1 / 2`：LMS 步长 $\mu$、RLS 遗忘因子 $\lambda$ 与协方差初值 $\delta$ 参数敏感性扫描。
  - `Exp 3`：在相同阶数 $M \in \{8, 16, 32, 64\}$ 下公平对比 LMS 与 RLS（输出信噪比 SNR、RMSE、相关系数 $r$、60 s 耗时与内存占用）。
  - `Exp 4 / 4B`：单参考 vs 双参考对比（`Ch 20` 与 `Ch 21`），以及跨噪声等级（`0 dB`、`6 dB`、`12 dB`）鲁棒性对比。
  - `Exp 5`：胎儿 QRS 波 R 峰检测基准评测（`detector/QRSDetector`），对照 PhysioNet `.qrs` 参考标注统计灵敏度 `Se`、阳性预测值 `PPV`、`F1`、定位误差 `MAE` 及中位 RR 胎心率误差 `|ΔFHR|`（严格匹配容差 `±48 ms`）。
  - `Exp 6`：2020 真实孕妇临床数据集 21 例全量验证（参考导联标准化 + 对称前瞻延迟 `M/2 = 31.25 ms`，对比 1/2/3 参考 LMS 与 RLS；因真实数据无绝对纯净胎儿波形真值，仅按专家 R 峰标注评测 `Se`、`PPV`、`F1`、`MAE` 与 `|ΔFHR|`）。
- **胎儿 QRS 检测模块（`detector/QRSDetector`）**：采样率无关、零第三方依赖的纯 C++17 改进 Pan-Tompkins 检测器，包含零相位二阶 Butterworth 带通滤波（`10–45 Hz`）、自适应步长五点微分、平方、中心化移动窗积分（`60 ms`）、基于分块中位数的鲁棒双阈值自适应跟踪与回溯搜索（`220 ms` 不应期），以及极性无关的局部 `|bandpass|` 极值精定位。

---

## 项目结构

```text
FetalECG/
├── README.md                              # 英文项目说明
├── README_zh.md                           # 中文项目说明（当前文件）
├── CMakeLists.txt                         # CMake 构建配置（C++17，零第三方依赖）
├── build.ps1                              # Windows 一键编译脚本（VS2022 + Ninja + MSVC）
├── main.cpp                               # 命令行入口（--mode data|exp0|exp1-4|exp5|exp6|all）
├── data/
│   ├── DataReader.{h,cpp}                 # CSV 信号读取与数据完整性校验模块
│   ├── raw/                               # 原始 PhysioNet 与 Mendeley 下载文件（已忽略）
│   └── processed/                         # FECGSYNDB 60 s CSV 与 real2020/（21 例 256 Hz）
├── filters/
│   └── Preprocessor.{h,cpp}               # 去直流与信号预处理模块
├── adaptive/
│   ├── LMSFilter.{h,cpp}                  # 单参考 / 双参考 LMS 自适应滤波器
│   └── RLSFilter.{h,cpp}                  # 单参考 / 双参考 RLS 自适应滤波器
├── metrics/
│   └── Metrics.{h,cpp}                    # SNR_in/out、ΔSNR、RMSE、r、滑动 MSE、Se/PPV/F1/MAE
├── detector/
│   └── QRSDetector.{h,cpp}                # 采样率无关的胎儿 QRS 波 R 峰检测器
├── experiments/
│   └── ExperimentRunner.{h,cpp}           # Exp 0–5 自动化基准实验流程
├── scripts/                               # Python 辅助脚本（数据获取、转换与可视化）
│   ├── download_fecgsyndb.py              # PhysioNet FECGSYNDB 按需下载脚本
│   ├── wfdb_to_csv.py                     # WFDB 通道统计检查、CSV 与 .qrs 导出脚本
│   ├── download_real2020.py               # 2020 真实数据集下载脚本（含 SHA-256 校验）
│   ├── prepare_real2020.py                # 2048 Hz -> 256 Hz 预处理与标注对齐脚本
│   ├── plot_results.py                    # 高清（300 DPI）实验结果论文配图生成脚本
│   └── plot_raw_csv_demo.py               # 原始腹部混合与胸部参考信号分解绘图脚本
└── results/
    ├── csv/                               # C++ 实验导出的定量 CSV 结果
    ├── figures/                           # 300 DPI 高清实验结果图
    └── logs/                              # 可复现实验汇总日志（benchmark_summary.txt）
```

---

## 环境依赖

- **C++ 编译环境**：CMake ≥ 3.16、Ninja（或 Make）以及支持 C++17 的编译器（已在 Windows 10/11 + Visual Studio 2022 MSVC v143 下零警告通过，同时兼容 GCC/Clang）。
- **Python 环境**（建议使用 Conda 虚拟环境，例如 `fecenv`，Python 3.10+）：
  ```bash
  pip install numpy scipy pandas matplotlib wfdb requests
  ```

---

## 编译与运行 C++17 核心程序

### 1. 编译工程

**Windows（PowerShell，调用 VS2022 自带 CMake + Ninja + MSVC）：**
```powershell
.\build.ps1            # Release 编译，生成 build\fetal_ecg.exe
.\build.ps1 -Clean     # 清理后重新编译
```

**通用 CMake（Linux / macOS / MinGW）：**
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### 2. 运行实验

```bash
# 用法：fetal_ecg [--mode data|exp0|exp1-4|exp5|exp6|all] [--root <项目根目录>]

# 一键运行数据校验与全部实验（Exp 0–6，默认模式）
./build/fetal_ecg --mode all

# 仅校验预处理 CSV 数据完整性
./build/fetal_ecg --mode data

# 仅运行实验 0（人工合成信号正确性验证）
./build/fetal_ecg --mode exp0

# 运行实验 1–4 与 4B（FECGSYNDB 完整基准实验，结果写入 results/csv/）
./build/fetal_ecg --mode exp1-4

# 运行实验 5（FECGSYNDB 胎儿 QRS 波 R 峰检测评测）
./build/fetal_ecg --mode exp5

# 运行实验 6（2020 真实临床数据集 21 例验证）
./build/fetal_ecg --mode exp6
```

---

## Python 脚本使用说明

所有脚本均位于 `scripts/` 目录下，建议在项目根目录并激活 Conda 环境（如 `conda activate fecenv`）后运行。

### 1. 按需下载 FECGSYNDB 数据
仅下载指定受试者与噪声等级的记录（每组约 19.5 MB），无需下载完整的 33.3 GB 数据库：
```bash
python scripts/download_fecgsyndb.py \
  --subject sub01 \
  --snrs snr00dB snr06dB snr12dB \
  --rep l1 --case c0
```

### 2. 检查 WFDB 通道信息并导出 CSV
查看采样率、各通道母体/胎儿幅值与串扰比，并导出包含腹部混合信号、母/胎/噪真值以及两路胸部参考（`Ch 33`、`Ch 34`）的 60 s 对齐 CSV：
```bash
# 检查头文件与通道统计信息
python scripts/wfdb_to_csv.py \
  --prefix data/raw/fecgsyndb/sub01/snr06dB/sub01_snr06dB_l1_c0 \
  --inspect

# 导出腹部 Ch 20 的 60 s CSV（含真实含噪胸部参考 Ch 33 & Ch 34）
python scripts/wfdb_to_csv.py \
  --prefix data/raw/fecgsyndb/sub01/snr06dB/sub01_snr06dB_l1_c0 \
  --abd-ch 20 --ref-chs 33 34 --include-ref-noise --duration-sec 60 \
  --out data/processed/sub01_snr06dB_l1_c0_ch20_60s.csv
# 导出 60 s 参考胎儿 QRS 标注（.qrs -> CSV）
python scripts/wfdb_to_csv.py \
  --prefix data/raw/fecgsyndb/sub01/snr06dB/sub01_snr06dB_l1_c0 \
  --qrs-out data/processed/sub01_snr06dB_l1_c0_fqrs_60s.csv --duration-sec 60
```

### 3. 生成高清实验图表
读取 `results/csv/*.csv`，自动在 `results/figures/` 下输出全套 300 DPI 学术配图（`fig1a` LMS 波形对比、`fig1b` RLS 波形对比、`fig2` 收敛曲线、`fig3` 参数敏感性、`fig4` 双参考与复杂度扩展、`fig5` 跨噪声鲁棒性、`fig6` 胎儿 QRS R 峰检测对比）：
```bash
python scripts/plot_results.py
```

### 4. 查看原始 CSV 信号分解图
读取 `data/processed/sub01_snr06dB_l1_c0_ch20_60s.csv` 并绘制 6 子图分解波形（输出至 `results/figures/fig0_raw_csv_decomposition.png`），直观展示腹部混合信号如何由 `m_abd + f_true + v_abd` 叠加而成，以及两路胸部参考（`Ch 34`、`Ch 33`）的形态差异：
```bash
python scripts/plot_raw_csv_demo.py
```

---

## 核心实测结果（Ch 20，`snr06dB`，$M = 16$，稳态段 5–60 s）

在真实含噪胸部参考条件下评测（输入信噪比 `SNR_in = -2.74 dB`）：

| 算法配置 | 输出 SNR | 信噪比改善 $\Delta$SNR | RMSE | 相关系数 $r$ | 60 s 耗时 | 内存占用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **单参考 LMS** | `+3.29 dB` | `+6.02 dB` | `0.1630` | `0.8232` | `1.25 ms` | `256 B` |
| **双参考 LMS** | `+7.11 dB` | `+9.84 dB` | `0.1050` | `0.9126` | `2.28 ms` | `512 B` |
| **单参考 RLS** | `+3.54 dB` | `+6.28 dB` | `0.1583` | `0.8298` | `4.51 ms` | `2.5 KB` |
| **双参考 RLS** | **`+10.92 dB`** | **`+13.66 dB`** | **`0.0677`** | **`0.9608`** | `15.25 ms` | `9.0 KB` |

- **跨噪声等级鲁棒性（`0 / 6 / 12 dB`，M = 16）**：双参考 RLS 全程领先，在 `Ch 20` 上取得 **`+9.11 / +13.66 / +19.55 dB`** 改善，在母体掩盖更严重的 `Ch 21` 上取得 **`+8.94 / +13.85 / +20.05 dB`** 改善。
- **双参考 RLS 显著优于双参考 LMS 的机理**：`Ch 34` 与 `Ch 33` 信号功率相差约 4.1 倍，特征值扩散导致双参考 LMS 收敛受限；而 RLS 的 $32 \times 32$ 逆相关矩阵 $\mathbf{P}(n)$ 可对两路参考自动白化并协同抵消空间相关噪声。

| LMS 提取波形对比（单参考 vs 双参考） | RLS 提取波形对比（单参考 vs 双参考） |
| :---: | :---: |
| ![LMS 波形对比](results/figures/fig1a_waveforms_lms_ch20.png) | ![RLS 波形对比](results/figures/fig1b_waveforms_rls_ch20.png) |

### 胎儿 QRS 波 R 峰检测结果（`Exp 5`，稳态段 5–60 s，容差 `±48 ms`，132 个参考 R 峰）

独立 C++17 `QRSDetector` 处理单段 60 s（250 Hz）信号耗时仅 **`~0.7–1.0 ms`**，在全部 6 组纯净真值 `f_true` 上均达到 **`100.00%` F1**（`132/132` TP，`0` FP，`0` FN）：

| 测试记录（`Ch 20`） | 原始 `d(n)` F1 | 单参考 LMS F1 | 双参考 LMS F1 | 单参考 RLS F1 | **双参考 RLS F1** | 双参考 RLS MAE / ΔFHR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `snr00dB`（`SNR_in = -13.19 dB`） | `31.91%` | `37.35%` | `42.31%` | `36.92%` | **`76.63%`** | `7.84 ms` / `0.68 bpm` |
| `snr06dB`（`SNR_in = -2.74 dB`） | `50.39%` | `93.54%` | `100.00%` | `97.34%` | **`100.00%`** | `3.94 ms` / `0.00 bpm` |
| `snr12dB`（`SNR_in = -10.77 dB`\*） | `20.87%` | `20.87%` | `67.72%` | `19.13%` | **`100.00%`** | `6.36 ms` / `0.00 bpm` |

*\*注：在 FECGSYNDB 中，`snr12dB` 仅表示背景噪声更低（`SNR_mn = 12 dB`），该次仿真实现的母胎幅值比显著偏高（`Ch 20` 的 `SNR_in = -10.77 dB`，`Ch 21` 为 `-17.37 dB`）。单参考 ANC 无法充分抑制正交残留母体心电，而双参考 RLS 有效抵消母体干扰并在两通道均实现 `100.00%` F1。*

![胎儿 QRS 检测对比](results/figures/fig6_qrs_detection.png)

### 2020 真实孕妇临床数据集验证（`Exp 6`，21 例 × 15 s @ 256 Hz）

在稳态段 `2–15 s`（21 例共 `635` 个专家标注胎儿 R 峰，严格容差 `±46.9 ms` = `±12` 点，`M = 16`，对称前瞻延迟 `M/2 = 31.25 ms`，参考导联标准化，每例取 3 路腹部导联最佳结果）上的汇总表现：

| 方法配置 | TP | FP | FN | Micro-Se | Micro-PPV | **Micro-F1** | Macro-F1（均值±标准差） | 平均 MAE | 平均 ΔFHR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原始 `a(n)` | 156 | 287 | 479 | `24.57%` | `35.21%` | `28.94%` | `27.6 ± 20.0%` | `22.35 ms` | `48.22 bpm` |
| `1-Ref LMS` | 456 | 138 | 179 | `71.81%` | `76.77%` | `74.21%` | `72.3 ± 30.2%` | `8.73 ms` | `12.46 bpm` |
| `2-Ref LMS` | 514 | 110 | 121 | `80.94%` | `82.37%` | `81.65%` | `81.3 ± 17.8%` | `6.05 ms` | `3.24 bpm` |
| `3-Ref LMS` | 506 | 128 | 129 | `79.69%` | `79.81%` | `79.75%` | `79.4 ± 19.0%` | `5.57 ms` | `2.39 bpm` |
| `1-Ref RLS` | 512 | 114 | 123 | `80.63%` | `81.79%` | `81.21%` | `80.3 ± 26.1%` | `6.20 ms` | `7.62 bpm` |
| `2-Ref RLS` | 571 | 63 | 64 | `89.92%` | `90.06%` | `89.99%` | `89.9 ± 13.2%` | `5.21 ms` | `0.91 bpm` |
| **`3-Ref RLS`** | **590** | **53** | **45** | **`92.91%`** | **`91.76%`** | **`92.33%`** | **`92.4 ± 9.2%`** | **`4.49 ms`** | **`0.40 bpm`** |
| `Author fECG`\* | 539 | 92 | 96 | `84.88%` | `85.42%` | `85.15%` | `84.5 ± 21.5%` | `5.92 ms` | `2.78 bpm` |

*\*注：`Author fECG` 为数据集自带的作者预提取胎儿心电列，经本项目同一 `QRSDetector` 评测，仅作横向对照参考，不作为绝对真值波形。*

![真实临床数据集验证](results/figures/fig7_real2020_validation.png)
