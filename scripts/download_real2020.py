#!/usr/bin/env python3
"""
Download, verify (SHA-256), and extract the 2020 real maternal-fetal ECG dataset:
  "Annotated real and synthetic datasets for non-invasive foetal electrocardiography
   post-processing benchmarking" (Data in Brief, 2020, DOI: 10.1016/j.dib.2020.106399)
  Mendeley Data: https://data.mendeley.com/datasets/64zy9f2dkf/1

Run inside conda environment `fecenv`. Respects HTTP_PROXY / HTTPS_PROXY env vars.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
import sys
import threading
import zipfile
import requests

DATASET_URL = (
    "https://data.mendeley.com/public-files/datasets/64zy9f2dkf/"
    "files/0dbad0be-8309-4b38-a0f4-e3d6705c8f5d/file_downloaded"
)
EXPECTED_SHA256 = "911dc8452a5a79867420ce16f283f37041c07a2b7e11e04f38b662550e5f92e9"
ZIP_FILENAME = "mendeley_64zy9f2dkf_v1.zip"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://data.mendeley.com/datasets/64zy9f2dkf/1",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: str, workers: int = 8):
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".part"
    print(f"Downloading from Mendeley Data -> {dst}")

    head = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=30)
    head.raise_for_status()
    final_url = head.url
    total = int(head.headers.get("content-length", 0))
    accept_ranges = head.headers.get("accept-ranges", "").lower() == "bytes"

    if workers > 1 and accept_ranges and total > 4 * 1024 * 1024:
        chunk_size = (total + workers - 1) // workers
        ranges = [
            (i, i * chunk_size, min(total - 1, (i + 1) * chunk_size - 1))
            for i in range(workers)
            if i * chunk_size < total
        ]
        print(f"  Using {len(ranges)} parallel range streams ({total / 1e6:.1f} MB total)...", flush=True)
        with open(tmp, "wb") as f:
            f.truncate(total)

        lock = threading.Lock()
        done_bytes = [0]
        last_pct = [-10]

        def fetch_part(idx: int, start: int, end: int):
            hdr = dict(HEADERS)
            hdr["Range"] = f"bytes={start}-{end}"
            for attempt in range(4):
                try:
                    with requests.get(final_url, headers=hdr, stream=True, timeout=90) as r:
                        r.raise_for_status()
                        pos = start
                        with open(tmp, "r+b") as f:
                            f.seek(pos)
                            for data in r.iter_content(chunk_size=1024 * 256):
                                if not data:
                                    continue
                                f.write(data)
                                pos += len(data)
                                with lock:
                                    done_bytes[0] += len(data)
                                    pct = int(done_bytes[0] * 100 / total)
                                    if pct >= last_pct[0] + 10 or pct == 100:
                                        print(f"  {pct:3d}% ({done_bytes[0] / 1e6:.1f} / {total / 1e6:.1f} MB)", flush=True)
                                        last_pct[0] = pct
                        return
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError(f"Part {idx} failed: {exc}") from exc

        with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            futs = [ex.submit(fetch_part, i, s, e) for i, s, e in ranges]
            for fut in as_completed(futs):
                fut.result()
        os.replace(tmp, dst)
        return

    with requests.get(final_url, headers=HEADERS, stream=True, timeout=90, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        last_pct = -10
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 512):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 10 or pct == 100:
                        print(f"  {pct:3d}% ({done / 1e6:.1f} / {total / 1e6:.1f} MB)", flush=True)
                        last_pct = pct
    os.replace(tmp, dst)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_dir = os.path.join(project_root, "data", "raw", "real2020")

    parser = argparse.ArgumentParser(description="Download 2020 real NI-fECG dataset (Mendeley Data).")
    parser.add_argument("--out-dir", default=default_dir, help="Target raw directory")
    parser.add_argument("--skip-extract", action="store_true", help="Only download and verify ZIP")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    zip_path = os.path.join(args.out_dir, ZIP_FILENAME)

    if os.path.exists(zip_path):
        print(f"Found existing ZIP: {zip_path}, verifying SHA-256...")
        digest = sha256_file(zip_path)
        if digest == EXPECTED_SHA256:
            print("SHA-256 verified OK (skipping re-download).")
        else:
            print(f"SHA-256 mismatch ({digest[:16]}...), re-downloading...")
            download_file(DATASET_URL, zip_path)
    else:
        download_file(DATASET_URL, zip_path)

    digest = sha256_file(zip_path)
    if digest != EXPECTED_SHA256:
        print(f"[ERROR] SHA-256 mismatch!\n  Expected: {EXPECTED_SHA256}\n  Actual  : {digest}", file=sys.stderr)
        sys.exit(1)
    print(f"SHA-256 verified: {digest}")

    if not args.skip_extract:
        extract_dir = os.path.join(args.out_dir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        print(f"Extracting ZIP -> {extract_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            zf.extractall(extract_dir)
        print(f"Extracted {len(names)} entries.")
        for name in sorted(names)[:30]:
            print(f"  {name}")
        if len(names) > 30:
            print(f"  ... ({len(names) - 30} more entries)")


if __name__ == "__main__":
    main()
