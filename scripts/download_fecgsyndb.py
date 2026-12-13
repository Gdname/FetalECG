#!/usr/bin/env python3
"""
Download selected FECGSYNDB baseline singleton records from PhysioNet.
Avoids downloading the full 33.3 GB database.
"""

import argparse
import os
import re
import requests


def download_record(subject: str, snr_tag: str, rep: str, case: str, raw_root: str):
    prefix = f"{subject}_{snr_tag}_{rep}_{case}"
    base_url = f"https://physionet.org/files/fecgsyndb/1.0.0/{subject}/{snr_tag}/"
    out_dir = os.path.join(raw_root, subject, snr_tag)
    os.makedirs(out_dir, exist_ok=True)

    r = requests.get(base_url, timeout=30)
    r.raise_for_status()
    pattern = rf'href="({re.escape(prefix)}[^"]+)"'
    files = sorted(set(re.findall(pattern, r.text)))
    if not files:
        raise RuntimeError(f"No matching files found at {base_url} for prefix {prefix}")

    total_bytes = 0
    for fname in files:
        dst = os.path.join(out_dir, fname)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            total_bytes += os.path.getsize(dst)
            print(f"  [SKIP] {fname} (already exists)")
            continue
        resp = requests.get(base_url + fname, timeout=120)
        resp.raise_for_status()
        with open(dst, "wb") as f:
            f.write(resp.content)
        sz = len(resp.content)
        total_bytes += sz
        print(f"  [OK]   {fname} ({sz / 1024:.1f} KB)")

    print(f"Done {subject}/{snr_tag}/{prefix}: {len(files)} files ({total_bytes / 1024 / 1024:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Download specific FECGSYNDB records.")
    parser.add_argument("--subject", default="sub01")
    parser.add_argument("--snrs", nargs="+", default=["snr00dB", "snr06dB", "snr12dB"])
    parser.add_argument("--rep", default="l1")
    parser.add_argument("--case", default="c0")
    parser.add_argument(
        "--raw-root",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw", "fecgsyndb"),
    )
    args = parser.parse_args()

    for snr in args.snrs:
        download_record(args.subject, snr, args.rep, args.case, args.raw_root)


if __name__ == "__main__":
    main()
