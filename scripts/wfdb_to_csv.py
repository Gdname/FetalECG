#!/usr/bin/env python3
"""
WFDB to CSV converter & channel inspector for FECGSYNDB.

According to PhysioNet FECGSYNDB v1.0.0 specification:
- 34 channels total at 250 Hz, 16-bit WFDB MIT format (75,000 samples = 5 min).
- Channels 1..32 (0-based 0..31): abdominal channels.
- Channels 33..34 (0-based 32..33): maternal reference channels.
- Separate source records: *_mecg, *_fecg1, *_noise1, *_noise2.
- Abdominal mixture: d(n) = m(n) + f(n) + noise1(n) + noise2(n).
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import wfdb


def load_sources(record_prefix: str):
    """Load mecg, fecg1, noise1, noise2 WFDB records sharing record_prefix."""
    sources = {}
    meta = {}
    for key in ["mecg", "fecg1", "noise1", "noise2"]:
        path = f"{record_prefix}_{key}"
        if not os.path.exists(path + ".hea"):
            raise FileNotFoundError(f"Missing WFDB header: {path}.hea")
        rec = wfdb.rdrecord(path)
        sources[key] = rec.p_signal.astype(np.float64)
        meta[key] = {
            "fs": rec.fs,
            "sig_len": rec.sig_len,
            "n_sig": rec.n_sig,
            "units": list(set(rec.units)),
            "comments": rec.comments,
        }

    # Verify alignment across all 4 source files
    shapes = {k: v.shape for k, v in sources.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"Inconsistent source shapes: {shapes}")
    fs_set = {m["fs"] for m in meta.values()}
    if len(fs_set) != 1:
        raise ValueError(f"Inconsistent sampling rates: {fs_set}")

    # Optional QRS annotations
    qrs = {}
    for key in ["mecg", "fecg1"]:
        ann_path = f"{record_prefix}_{key}.qrs"
        if os.path.exists(ann_path):
            ann = wfdb.rdann(f"{record_prefix}_{key}", "qrs")
            qrs[key] = ann.sample

    return sources, meta, qrs


def inspect_record(record_prefix: str):
    sources, meta, qrs = load_sources(record_prefix)
    fs = meta["mecg"]["fs"]
    n_samples, n_ch = sources["mecg"].shape

    m = sources["mecg"]
    f = sources["fecg1"]
    n_tot = sources["noise1"] + sources["noise2"]

    print(f"Record prefix : {record_prefix}")
    print(f"Sampling rate : {fs} Hz")
    print(f"Samples       : {n_samples} ({n_samples / fs:.1f} s)")
    print(f"Channels      : {n_ch} (1..32 abdominal, 33..34 maternal reference)")
    print(f"Units         : {meta['mecg']['units']}")
    print(f"NaN counts    : " + ", ".join(f"{k}={int(np.isnan(v).sum())}" for k, v in sources.items()))

    for k, samples in qrs.items():
        if len(samples) > 1:
            hr = 60.0 / np.mean(np.diff(samples) / fs)
            print(f"{k}.qrs       : {len(samples)} beats, mean HR = {hr:.2f} bpm")

    print("\n=== Maternal Reference Channels (Ch 33 & Ch 34) ===")
    for idx in [32, 33]:
        mr = np.sqrt(np.mean(m[:, idx] ** 2))
        fr = np.sqrt(np.mean(f[:, idx] ** 2))
        nr = np.sqrt(np.mean(n_tot[:, idx] ** 2))
        f_over_m_db = 20.0 * np.log10((fr + 1e-18) / (mr + 1e-18))
        print(
            f"  Ch {idx+1}: mECG_rms={mr:.6f}, fECG_rms={fr:.6f}, "
            f"noise_rms={nr:.6f}, f/m={f_over_m_db:.2f} dB"
        )

    r33 = m[:, 32]
    r34 = m[:, 33]
    print(f"  corr(mECG_Ch33, mECG_Ch34) = {np.corrcoef(r33, r34)[0, 1]:.4f}")

    print("\n=== Abdominal Channels (Ch 1..32) Summary ===")
    print(
        f"{'Ch':>3} | {'m_rms':>8} | {'f_rms':>8} | {'n_rms':>8} | "
        f"{'SNR_in':>7} | {'f/m dB':>7} | {'f/n dB':>7} | {'c(m,33)':>7} | {'c(m,34)':>7}"
    )
    print("-" * 86)
    rows = []
    for idx in range(32):
        mr = np.sqrt(np.mean(m[:, idx] ** 2))
        fr = np.sqrt(np.mean(f[:, idx] ** 2))
        nr = np.sqrt(np.mean(n_tot[:, idx] ** 2))
        d_minus_f = m[:, idx] + n_tot[:, idx]
        snr_in = 10.0 * np.log10(np.sum(f[:, idx] ** 2) / (np.sum(d_minus_f ** 2) + 1e-18))
        snr_fm = 10.0 * np.log10(np.sum(f[:, idx] ** 2) / (np.sum(m[:, idx] ** 2) + 1e-18))
        snr_fn = 10.0 * np.log10(np.sum(f[:, idx] ** 2) / (np.sum(n_tot[:, idx] ** 2) + 1e-18))
        c33 = np.corrcoef(m[:, idx], r33)[0, 1]
        c34 = np.corrcoef(m[:, idx], r34)[0, 1]
        rows.append((idx + 1, mr, fr, nr, snr_in, snr_fm, snr_fn, c33, c34))

    rows_sorted = sorted(rows, key=lambda x: x[6], reverse=True)
    for r in rows_sorted[:12]:
        print(
            f"{r[0]:>3d} | {r[1]:8.5f} | {r[2]:8.5f} | {r[3]:8.5f} | "
            f"{r[4]:7.2f} | {r[5]:7.2f} | {r[6]:7.2f} | {r[7]:7.3f} | {r[8]:7.3f}"
        )


def export_csv(
    record_prefix: str,
    out_csv: str,
    abd_ch: int,
    ref_chs: list,
    include_ref_noise: bool,
    start_sec: float,
    duration_sec: float,
):
    sources, meta, qrs = load_sources(record_prefix)
    fs = meta["mecg"]["fs"]
    n_samples = meta["mecg"]["sig_len"]

    start_idx = max(0, int(round(start_sec * fs)))
    if duration_sec > 0:
        end_idx = min(n_samples, start_idx + int(round(duration_sec * fs)))
    else:
        end_idx = n_samples

    abd_idx = abd_ch - 1
    if not (0 <= abd_idx < 32):
        raise ValueError("Abdominal channel must be in 1..32")

    sl = slice(start_idx, end_idx)
    t = np.arange(start_idx, end_idx, dtype=np.float64) / fs

    m_abd = sources["mecg"][sl, abd_idx]
    f_abd = sources["fecg1"][sl, abd_idx]
    v_abd = sources["noise1"][sl, abd_idx] + sources["noise2"][sl, abd_idx]
    d_abd = m_abd + f_abd + v_abd

    data = {
        "sample_idx": np.arange(start_idx, end_idx, dtype=np.int64),
        "time_s": t,
        "d_abd": d_abd,
        "f_true": f_abd,
        "m_abd": m_abd,
        "v_abd": v_abd,
    }

    for rch in ref_chs:
        ridx = rch - 1
        if not (0 <= ridx < 34):
            raise ValueError(f"Reference channel {rch} out of range 1..34")
        x_clean = sources["mecg"][sl, ridx]
        x_real = (
            sources["mecg"][sl, ridx]
            + sources["fecg1"][sl, ridx]
            + sources["noise1"][sl, ridx]
            + sources["noise2"][sl, ridx]
        )
        data[f"x_ref{rch}"] = x_real if include_ref_noise else x_clean
        data[f"x_ref{rch}_clean"] = x_clean
        data[f"x_ref{rch}_real"] = x_real

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    df = pd.DataFrame(data)
    df.to_csv(out_csv, index=False, float_format="%.8f")

    snr_in = 10.0 * np.log10(np.sum(f_abd ** 2) / (np.sum((d_abd - f_abd) ** 2) + 1e-18))
    print(f"Exported CSV  : {out_csv}")
    print(f"Rows          : {len(df)} ({start_sec:.1f}s .. {end_idx/fs:.1f}s @ {fs} Hz)")
    print(f"Abdominal Ch  : {abd_ch}, Reference Chs: {ref_chs}, ref_noise={include_ref_noise}")
    print(f"Input SNR_in  : {snr_in:.2f} dB")


def export_qrs_csv(
    record_prefix: str,
    out_csv: str,
    source_key: str = "fecg1",
    start_sec: float = 0.0,
    duration_sec: float = 60.0,
):
    """Export QRS annotation indices (0-based within the exported segment) to CSV."""
    hdr = wfdb.rdheader(f"{record_prefix}_{source_key}")
    fs = hdr.fs
    n_samples = hdr.sig_len
    ann_path = f"{record_prefix}_{source_key}.qrs"
    if not os.path.exists(ann_path):
        raise FileNotFoundError(f"Missing QRS annotation file: {ann_path}")

    ann = wfdb.rdann(f"{record_prefix}_{source_key}", "qrs")
    start_idx = max(0, int(round(start_sec * fs)))
    if duration_sec > 0:
        end_idx = min(n_samples, start_idx + int(round(duration_sec * fs)))
    else:
        end_idx = n_samples

    mask = (ann.sample >= start_idx) & (ann.sample < end_idx)
    orig_samples = ann.sample[mask].astype(np.int64)
    local_samples = orig_samples - start_idx
    time_s = orig_samples.astype(np.float64) / fs

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    df = pd.DataFrame({
        "sample_idx": local_samples,
        "time_s": time_s,
    })
    df.to_csv(out_csv, index=False, float_format="%.6f")
    mean_hr = 0.0
    if len(orig_samples) > 1:
        mean_hr = 60.0 / np.mean(np.diff(orig_samples) / fs)
    print(f"Exported QRS  : {out_csv} ({len(df)} beats, mean HR = {mean_hr:.2f} bpm)")


def main():
    parser = argparse.ArgumentParser(description="Inspect and convert FECGSYNDB WFDB records to CSV.")
    parser.add_argument("--prefix", required=True, help="WFDB record prefix without _mecg/_fecg1 suffix")
    parser.add_argument("--inspect", action="store_true", help="Inspect header and channel statistics")
    parser.add_argument("--out", help="Output CSV path")
    parser.add_argument("--qrs-out", help="Output CSV path for reference QRS annotations (e.g. fecg1.qrs)")
    parser.add_argument("--qrs-source", default="fecg1", choices=["fecg1", "mecg"], help="QRS annotation source (default: fecg1)")
    parser.add_argument("--abd-ch", type=int, default=1, help="1-based abdominal channel (1..32)")
    parser.add_argument("--ref-chs", type=int, nargs="+", default=[33, 34], help="1-based maternal reference channels")
    parser.add_argument(
        "--include-ref-noise",
        action="store_true",
        help="Include noise1+noise2 in reference channel(s) (default: clean maternal reference)",
    )
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--duration-sec", type=float, default=60.0, help="Duration in seconds (<=0 for full 300s)")
    args = parser.parse_args()

    if args.inspect:
        inspect_record(args.prefix)

    if args.out:
        export_csv(
            record_prefix=args.prefix,
            out_csv=args.out,
            abd_ch=args.abd_ch,
            ref_chs=args.ref_chs,
            include_ref_noise=args.include_ref_noise,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
        )

    if args.qrs_out:
        export_qrs_csv(
            record_prefix=args.prefix,
            out_csv=args.qrs_out,
            source_key=args.qrs_source,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
        )

    if not args.inspect and not args.out and not args.qrs_out:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
