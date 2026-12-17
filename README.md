# FetalECG

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

Standalone **C++17** implementation and quantitative benchmark of **Single-Reference and Dual-Reference Adaptive Noise Cancellation (ANC)** using **LMS** and **RLS** algorithms for non-invasive fetal ECG (NI-fECG) extraction, evaluated on PhysioNet **FECGSYNDB v1.0.0**.

---

## Implemented Features

This repository focuses on **single-reference (1-Ref)** and **dual-reference (2-Ref)** adaptive maternal ECG cancellation:

- **Algorithms**: Pure C++17 (`double`, zero third-party C++ dependencies) implementations of **LMS** ($O(L)$) and **RLS** ($O(L^2)$) with unified multi-reference input matrix concatenation $\mathbf{U}(n) \in \mathbb{R}^{(K \cdot M) \times 1}$ ($K \in \{1, 2, 3\}$).
- **Datasets**:
  - **Simulated (`FECGSYNDB v1.0.0`, PhysioNet)**: `sub01_snr{00,06,12}dB_l1_c0`, 250 Hz, 60 s = 15,000 samples per segment, abdominal channels `Ch 20` & `Ch 21`, maternal references `Ch 34` (1-Ref) & `Ch 33` (2-Ref).
  - **Real Clinical (*Data in Brief* 2020, DOI: `10.1016/j.dib.2020.106399`, Mendeley `64zy9f2dkf/1`)**: 21 recordings × 15 s from 17 pregnant women (3 maternal thoracic leads + 3 abdominal leads + expert fetal R-peak annotations), zero-phase filtered (`1–100 Hz` BP + `50 Hz` notch) and 8× decimated (`2048 Hz → 256 Hz`, 3,840 samples/record).
- **Built-in Experiments (`Exp 0` – `Exp 6`)**:
  - `Exp 0`: Synthetic ground-truth validation (verifies 1-Ref & 2-Ref LMS/RLS convergence).
  - `Exp 1 / 2`: Parameter sweeps over LMS step size $\mu$, RLS forgetting factor $\lambda$, and covariance initialization $\delta$.
  - `Exp 3`: Fair LMS vs. RLS comparison across filter orders $M \in \{8, 16, 32, 64\}$ (SNR, RMSE, Pearson $r$, runtime, memory footprint).
  - `Exp 4 / 4B`: Single-reference vs. dual-reference comparison (`Ch 20` & `Ch 21`) and cross-noise robustness (`0 dB`, `6 dB`, `12 dB`).
  - `Exp 5`: Fetal QRS R-peak detection benchmark (`detector/QRSDetector`) evaluated against PhysioNet `.qrs` annotations (`Se`, `PPV`, `F1`, localization `MAE`, and median-RR fetal heart rate error `|ΔFHR|`, strict tolerance `±48 ms`).
  - `Exp 6`: Real clinical dataset validation across all 21 recordings (1/2/3-Ref LMS & RLS with standardized references and symmetric look-ahead delay `M/2 = 31.25 ms`, evaluated strictly via R-peak `Se`, `PPV`, `F1`, `MAE`, and `|ΔFHR|` against expert annotations; no waveform SNR/RMSE is computed since no ground-truth fECG exists).
- **Fetal QRS Detector (`detector/QRSDetector`)**: Sampling-rate-agnostic, zero-dependency C++17 detector adapted from Pan-Tompkins — zero-phase 2nd-order Butterworth bandpass (`10–45 Hz`), rate-adaptive 5-point derivative, squaring, centered moving-window integration (`60 ms`), block-median-initialized adaptive dual-thresholding with search-back and `220 ms` refractory period, and polarity-invariant local `|bandpass|` extrema refinement.

---

## Project Structure

```text
FetalECG/
├── README.md                              # Project overview & usage guide (English)
├── README_zh.md                           # Project overview & usage guide (简体中文)
├── CMakeLists.txt                         # CMake build config (C++17, zero C++ deps)
├── build.ps1                              # Windows one-click build script (VS2022 + Ninja + MSVC)
├── main.cpp                               # CLI entry point (--mode data|exp0|exp1-4|exp5|exp6|all)
├── data/
│   ├── DataReader.{h,cpp}                 # CSV signal loader & dataset integrity validator
│   ├── raw/                               # Raw PhysioNet & Mendeley downloads (gitignored)
│   └── processed/                         # FECGSYNDB 60 s CSVs + real2020/ (21 x 15 s @ 256 Hz)
├── filters/
│   └── Preprocessor.{h,cpp}               # DC removal & signal preprocessing
├── adaptive/
│   ├── LMSFilter.{h,cpp}                  # Single- & dual-reference LMS filter
│   └── RLSFilter.{h,cpp}                  # Single- & dual-reference RLS filter
├── metrics/
│   └── Metrics.{h,cpp}                    # SNR_in/out, ΔSNR, RMSE, r, moving MSE, Se/PPV/F1/MAE
├── detector/
│   └── QRSDetector.{h,cpp}                # Sampling-rate-agnostic fetal QRS R-peak detector
├── experiments/
│   └── ExperimentRunner.{h,cpp}           # Automated Exp 0–5 benchmark pipeline
├── scripts/                               # Python utilities (data & visualization)
│   ├── download_fecgsyndb.py              # Targeted PhysioNet FECGSYNDB downloader
│   ├── wfdb_to_csv.py                     # WFDB inspector, CSV & .qrs exporter
│   ├── download_real2020.py               # 2020 real dataset downloader (SHA-256 verified)
│   ├── prepare_real2020.py                # 2048 Hz -> 256 Hz preprocessing & annotation export
│   ├── plot_results.py                    # High-DPI (300 DPI) academic figure generator
│   └── plot_raw_csv_demo.py               # Raw abdominal vs. reference decomposition plot
└── results/
    ├── csv/                               # Quantitative experiment CSV outputs
    ├── figures/                           # High-DPI PNG figures
    └── logs/                              # Reproducible summary logs (benchmark_summary.txt)
```

---

## Requirements

- **C++ Build**: CMake ≥ 3.16, Ninja (or Make), and a C++17 compiler (tested with Visual Studio 2022 MSVC v143 on Windows 10/11; also compatible with GCC/Clang).
- **Python Environment** (recommended Conda env, e.g., `fecenv`, Python 3.10+):
  ```bash
  pip install numpy scipy pandas matplotlib wfdb requests
  ```

---

## Build & Run the C++17 Engine

### 1. Compile

**Windows (PowerShell, using bundled VS2022 CMake + Ninja + MSVC):**
```powershell
.\build.ps1            # Release build -> build\fetal_ecg.exe
.\build.ps1 -Clean     # Clean rebuild
```

**Generic CMake (Linux / macOS / MinGW):**
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### 2. Run Experiments

```bash
# Usage: fetal_ecg [--mode data|exp0|exp1-4|exp5|exp6|all] [--root <project_root>]

# Run data validation and all experiments (Exp 0–6, default)
./build/fetal_ecg --mode all

# Validate processed CSV files only
./build/fetal_ecg --mode data

# Run Experiment 0 (synthetic ground-truth validation)
./build/fetal_ecg --mode exp0

# Run Experiments 1–4 & 4B on FECGSYNDB (writes outputs to results/csv/)
./build/fetal_ecg --mode exp1-4

# Run Experiment 5 (fetal QRS R-peak detection on FECGSYNDB)
./build/fetal_ecg --mode exp5

# Run Experiment 6 (2020 real clinical dataset validation, 21 records)
./build/fetal_ecg --mode exp6
```

---

## Python Scripts Usage

All helper scripts are located in `scripts/`. Run them from the repository root inside your Python/Conda environment (e.g., `conda activate fecenv`).

### 1. Download Selected FECGSYNDB Records
Downloads only the specified baseline singleton records (~19.5 MB each) instead of the full 33.3 GB database:
```bash
python scripts/download_fecgsyndb.py \
  --subject sub01 \
  --snrs snr00dB snr06dB snr12dB \
  --rep l1 --case c0
```

### 2. Inspect WFDB Metadata & Convert to CSV
Inspect channel statistics (`m_rms`, `f/m` crosstalk ratio, sampling rate) and export 60 s aligned CSV files containing the abdominal mixture, ground-truth sources, and both maternal thoracic references (`Ch 33`, `Ch 34`):
```bash
# Inspect record headers and channel quality
python scripts/wfdb_to_csv.py \
  --prefix data/raw/fecgsyndb/sub01/snr06dB/sub01_snr06dB_l1_c0 \
  --inspect

# Export 60 s CSV for abdominal Ch 20 with realistic noisy maternal references
python scripts/wfdb_to_csv.py \
  --prefix data/raw/fecgsyndb/sub01/snr06dB/sub01_snr06dB_l1_c0 \
  --abd-ch 20 --ref-chs 33 34 --include-ref-noise --duration-sec 60 \
  --out data/processed/sub01_snr06dB_l1_c0_ch20_60s.csv
# Export 60 s reference fetal QRS annotations (.qrs -> CSV)
python scripts/wfdb_to_csv.py \
  --prefix data/raw/fecgsyndb/sub01/snr06dB/sub01_snr06dB_l1_c0 \
  --qrs-out data/processed/sub01_snr06dB_l1_c0_fqrs_60s.csv --duration-sec 60
```

### 3. Generate Academic Figures from C++ Results
Reads `results/csv/*.csv` and outputs 300 DPI figures into `results/figures/` (`fig1a` LMS 4-panel waveform, `fig1b` RLS 4-panel waveform, `fig2` convergence curves, `fig3` parameter sensitivity, `fig4` dual-ref & complexity scaling, `fig5` cross-noise robustness, `fig6` fetal QRS R-peak detection):
```bash
python scripts/plot_results.py
```

### 4. Inspect Raw CSV Signal Decomposition
Reads `data/processed/sub01_snr06dB_l1_c0_ch20_60s.csv` and plots a 6-panel decomposition (`10–14 s`) saved to `results/figures/fig0_raw_csv_decomposition.png`, showing how the abdominal mixture $d(n)$ is composed of `m_abd + f_true + v_abd` alongside the two thoracic references (`Ch 34` and `Ch 33`):
```bash
python scripts/plot_raw_csv_demo.py
```

---

## Key Benchmark Results (Ch 20, `snr06dB`, $M = 16$, Steady-State 5–60 s)

Evaluated with realistic noisy maternal references (`Input SNR_in = -2.74 dB`):

| Configuration | Output SNR | $\Delta$SNR | RMSE | Pearson $r$ | 60 s Runtime | Memory |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Ref LMS** | `+3.29 dB` | `+6.02 dB` | `0.1630` | `0.8232` | `1.25 ms` | `256 B` |
| **2-Ref LMS** | `+7.11 dB` | `+9.84 dB` | `0.1050` | `0.9126` | `2.28 ms` | `512 B` |
| **1-Ref RLS** | `+3.54 dB` | `+6.28 dB` | `0.1583` | `0.8298` | `4.51 ms` | `2.5 KB` |
| **2-Ref RLS** | **`+10.92 dB`** | **`+13.66 dB`** | **`0.0677`** | **`0.9608`** | `15.25 ms` | `9.0 KB` |

- **Cross-Noise Robustness (`0 / 6 / 12 dB`, $M = 16$)**: 2-Ref RLS consistently achieves the highest SNR improvement: **`+9.11 / +13.66 / +19.55 dB`** on `Ch 20` and **`+8.94 / +13.85 / +20.05 dB`** on `Ch 21`.
- **Why 2-Ref RLS Outperforms 2-Ref LMS**: Because `Ch 34` and `Ch 33` differ in signal power by ~4.1×, eigenvalue spread slows 2-Ref LMS convergence, whereas RLS's $32 \times 32$ inverse correlation matrix $\mathbf{P}(n)$ automatically whitens both channels.

| LMS Extraction (1-Ref vs. 2-Ref) | RLS Extraction (1-Ref vs. 2-Ref) |
| :---: | :---: |
| ![LMS Waveforms](results/figures/fig1a_waveforms_lms_ch20.png) | ![RLS Waveforms](results/figures/fig1b_waveforms_rls_ch20.png) |

### Fetal QRS R-Peak Detection (`Exp 5`, Steady-State 5–60 s, Tolerance `±48 ms`, 132 Reference Beats)

The standalone C++17 `QRSDetector` takes **`~0.7–1.0 ms`** per 60 s segment (250 Hz) and achieves **`100.00%` F1** (`132/132` TP, `0` FP, `0` FN) on all six clean `f_true` oracle signals:

| Record (`Ch 20`) | `Raw d(n)` F1 | `1-Ref LMS` F1 | `2-Ref LMS` F1 | `1-Ref RLS` F1 | **`2-Ref RLS` F1** | `2-Ref RLS` MAE / ΔFHR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `snr00dB` (`SNR_in = -13.19 dB`) | `31.91%` | `37.35%` | `42.31%` | `36.92%` | **`76.63%`** | `7.84 ms` / `0.68 bpm` |
| `snr06dB` (`SNR_in = -2.74 dB`) | `50.39%` | `93.54%` | `100.00%` | `97.34%` | **`100.00%`** | `3.94 ms` / `0.00 bpm` |
| `snr12dB` (`SNR_in = -10.77 dB`*) | `20.87%` | `20.87%` | `67.72%` | `19.13%` | **`100.00%`** | `6.36 ms` / `0.00 bpm` |

*\*Note: In FECGSYNDB, `snr12dB` denotes lower background noise (`SNR_mn = 12 dB`), while this particular realization has a much stronger maternal-to-fetal ratio (`SNR_in = -10.77 dB` on `Ch 20`, `-17.37 dB` on `Ch 21`). Single-reference ANC leaves dominant residual mECG, whereas 2-Ref RLS suppresses it and reaches `100.00%` F1 on both channels.*

![Fetal QRS Detection](results/figures/fig6_qrs_detection.png)

### Real Clinical Dataset Validation (`Exp 6`, *Data in Brief* 2020, 21 × 15 s @ 256 Hz)

Evaluated over the steady-state window `2–15 s` (`635` total expert-annotated fetal R-peaks across 21 records, strict tolerance `±46.9 ms` = `±12` samples, `M = 16`, symmetric look-ahead delay `M/2 = 31.25 ms`, standardized reference leads, best of 3 abdominal leads per record):

| Method | TP | FP | FN | Micro-Se | Micro-PPV | **Micro-F1** | Macro-F1 (Mean ± SD) | Mean MAE | Mean ΔFHR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Raw a(n)` | 156 | 287 | 479 | `24.57%` | `35.21%` | `28.94%` | `27.6 ± 20.0%` | `22.35 ms` | `48.22 bpm` |
| `1-Ref LMS` | 456 | 138 | 179 | `71.81%` | `76.77%` | `74.21%` | `72.3 ± 30.2%` | `8.73 ms` | `12.46 bpm` |
| `2-Ref LMS` | 514 | 110 | 121 | `80.94%` | `82.37%` | `81.65%` | `81.3 ± 17.8%` | `6.05 ms` | `3.24 bpm` |
| `3-Ref LMS` | 506 | 128 | 129 | `79.69%` | `79.81%` | `79.75%` | `79.4 ± 19.0%` | `5.57 ms` | `2.39 bpm` |
| `1-Ref RLS` | 512 | 114 | 123 | `80.63%` | `81.79%` | `81.21%` | `80.3 ± 26.1%` | `6.20 ms` | `7.62 bpm` |
| `2-Ref RLS` | 571 | 63 | 64 | `89.92%` | `90.06%` | `89.99%` | `89.9 ± 13.2%` | `5.21 ms` | `0.91 bpm` |
| **`3-Ref RLS`** | **590** | **53** | **45** | **`92.91%`** | **`91.76%`** | **`92.33%`** | **`92.4 ± 9.2%`** | **`4.49 ms`** | **`0.40 bpm`** |
| `Author fECG`\* | 539 | 92 | 96 | `84.88%` | `85.42%` | `85.15%` | `84.5 ± 21.5%` | `5.92 ms` | `2.78 bpm` |

*\*Note: `Author fECG` refers to the pre-extracted fECG columns supplied in the dataset, passed through our same downstream `QRSDetector` for reference comparison only (not treated as ground truth).*

![Real Clinical Dataset Validation](results/figures/fig7_real2020_validation.png)
