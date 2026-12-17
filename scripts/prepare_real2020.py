#!/usr/bin/env python3
"""
Preprocess and export the 2020 real maternal-fetal ECG dataset (Data in Brief,
DOI: 10.1016/j.dib.2020.106399; Mendeley Data 64zy9f2dkf/1) into aligned 256 Hz CSVs
and corresponding expert fetal QRS annotation CSVs.

Raw file layout (21 records, 15.0 s @ 2048 Hz = 30,720 samples, 9 columns):
  cols 0..2: m1, m2, m3  (3 maternal thoracic reference leads)
  cols 3..5: a1, a2, a3  (3 abdominal leads: horizontal, vertical, oblique)
  cols 6..8: author_f1..3 (authors' extracted fECG; reference comparison only,
                           NOT treated as ground-truth waveform!)

Preprocessing applied to raw leads (m1..m3, a1..a3):
  1. DC mean removal
  2. Zero-phase 3rd-order Butterworth bandpass (1.0 - 100.0 Hz)
  3. Zero-phase 50 Hz notch filter (Q = 30)
  4. Exact 8x polyphase decimation (2048 Hz -> 256 Hz, 3,840 samples = 15.0 s)

Note on annotation indices:
  Original MATLAB-exported indices are mapped to 0-based 256 Hz indices via
  round((idx_1based - 1) / 8), clamped to [0, 3839].
"""

import argparse
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt


FS_RAW = 2048.0
DECIM = 8
FS_OUT = FS_RAW / DECIM  # 256.0 Hz


def find_trace_file(raw_dir: str, rec_id: int) -> str:
    for name in (f"Real_Traces_{rec_id}.csv", f"Real_traces_{rec_id}.csv"):
        p = os.path.join(raw_dir, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing Real_Traces file for record {rec_id} in {raw_dir}")


def preprocess_raw_lead(x: np.ndarray, sos_bp: np.ndarray, b_notch: np.ndarray, a_notch: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64) - np.mean(x)
    y = sosfiltfilt(sos_bp, y)
    y = filtfilt(b_notch, a_notch, y)
    y_ds = resample_poly(y, up=1, down=DECIM)
    return y_ds


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_raw = os.path.join(project_root, "data", "raw", "real2020", "extracted")
    default_out = os.path.join(project_root, "data", "processed", "real2020")

    parser = argparse.ArgumentParser(description="Convert 2020 real NI-fECG dataset to 256 Hz CSVs.")
    parser.add_argument("--raw-dir", default=default_raw, help="Extracted raw directory")
    parser.add_argument("--out-dir", default=default_out, help="Output processed directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sos_bp = butter(3, [1.0 / (0.5 * FS_RAW), 100.0 / (0.5 * FS_RAW)], btype="band", output="sos")
    b_notch, a_notch = iirnotch(50.0, Q=30.0, fs=FS_RAW)

    total_bytes = 0
    total_beats = 0
    print(f"Converting 21 real clinical records: {FS_RAW:.0f} Hz -> {FS_OUT:.0f} Hz (8x decimation)")
    print(f"{'Rec':>4} | {'Samples':>7} | {'Beats':>5} | {'MeanHR':>7} | {'m1..m3 std':>22} | {'a1..a3 std':>22}")
    print("-" * 82)

    for rec_id in range(1, 22):
        trace_path = find_trace_file(args.raw_dir, rec_id)
        ann_path = os.path.join(args.raw_dir, f"Real_FECG_{rec_id}_ann.csv")
        raw = pd.read_csv(trace_path, header=None).values
        if raw.shape != (30720, 9):
            raise ValueError(f"Unexpected shape for {trace_path}: {raw.shape}")
        if np.isnan(raw).any():
            raise ValueError(f"NaN detected in {trace_path}")

        n_out = raw.shape[0] // DECIM
        sample_idx = np.arange(n_out, dtype=np.int64)
        time_s = sample_idx.astype(np.float64) / FS_OUT

        cols = {
            "sample_idx": sample_idx,
            "time_s": time_s,
        }
        m_stds = []
        a_stds = []
        for k in range(3):
            sig = preprocess_raw_lead(raw[:, k], sos_bp, b_notch, a_notch)
            cols[f"m{k+1}"] = sig
            m_stds.append(float(np.std(sig)))
        for k in range(3):
            sig = preprocess_raw_lead(raw[:, 3 + k], sos_bp, b_notch, a_notch)
            cols[f"a{k+1}"] = sig
            a_stds.append(float(np.std(sig)))
        for k in range(3):
            af = raw[:, 6 + k].astype(np.float64)
            af = af - np.mean(af)
            cols[f"author_f{k+1}"] = resample_poly(af, up=1, down=DECIM)

        out_csv = os.path.join(args.out_dir, f"real2020_rec{rec_id:02d}_256hz.csv")
        pd.DataFrame(cols).to_csv(out_csv, index=False, float_format="%.5f")
        total_bytes += os.path.getsize(out_csv)

        ann_raw = pd.read_csv(ann_path, header=None).values.ravel().astype(np.float64)
        ann_ds = np.clip(np.rint((ann_raw - 1.0) / DECIM).astype(np.int64), 0, n_out - 1)
        ann_ds = np.unique(ann_ds)
        out_ann = os.path.join(args.out_dir, f"real2020_rec{rec_id:02d}_fqrs_256hz.csv")
        pd.DataFrame({
            "sample_idx": ann_ds,
            "time_s": ann_ds.astype(np.float64) / FS_OUT,
        }).to_csv(out_ann, index=False, float_format="%.6f")
        total_bytes += os.path.getsize(out_ann)
        total_beats += len(ann_ds)

        mean_hr = 60.0 / np.mean(np.diff(ann_ds) / FS_OUT) if len(ann_ds) > 1 else 0.0
        print(
            f"R{rec_id:02d}  | {n_out:7d} | {len(ann_ds):5d} | {mean_hr:6.1f}  | "
            f"{m_stds[0]:6.1f},{m_stds[1]:6.1f},{m_stds[2]:6.1f} | "
            f"{a_stds[0]:6.1f},{a_stds[1]:6.1f},{a_stds[2]:6.1f}"
        )

    print("-" * 82)
    print(f"Done! 21 records, {total_beats} total fetal R-peaks, total size = {total_bytes / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
