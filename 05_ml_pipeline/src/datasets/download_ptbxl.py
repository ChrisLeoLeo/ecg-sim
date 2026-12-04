"""Download PTB-XL v1.0.3 from PhysioNet and pre-cache float32 arrays for fast training.

Usage (on GPU VM or local machine):
    python -m src.datasets.download_ptbxl --data-dir 05_ml_pipeline/data/ptbxl --fs 100
    python -m src.datasets.download_ptbxl --data-dir 05_ml_pipeline/data/ptbxl --fs 500 --include-500hz
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from tqdm import tqdm
import wfdb

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.datasets.ptbxl import INDEPENDENT_8_LEADS, select_8_leads_from_wfdb  # noqa: E402


PTBXL_ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)
DEFAULT_HTTP_USER_AGENT = "ecg-sim/1.0 (https://github.com/ChrisLeoLeo/ecg-sim)"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Found existing archive: {dest}")
        return
    print(f"Downloading PTB-XL v1.0.3 from {url} -> {dest} ...")
    tmp_path = dest.with_name(dest.name + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_HTTP_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            with tmp_path.open("wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc=dest.name
            ) as pbar:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def ensure_ptbxl_extracted(data_dir: Path, include_500hz: bool = False) -> Path:
    """Download and extract PTB-XL metadata + records100 (and optionally records500)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    db_csv = data_dir / "ptbxl_database.csv"
    scp_csv = data_dir / "scp_statements.csv"
    rec100_dir = data_dir / "records100"
    rec500_dir = data_dir / "records500"

    need_100 = not (db_csv.exists() and scp_csv.exists() and rec100_dir.exists())
    need_500 = include_500hz and not rec500_dir.exists()
    if not need_100 and not need_500:
        return data_dir

    zip_path = data_dir / "ptbxl_1.0.3.zip"
    _download_file(PTBXL_ZIP_URL, zip_path)

    print(f"Extracting PTB-XL files into {data_dir}...")
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        # Strip top-level folder prefix inside the PhysioNet zip
        for member in tqdm(members, desc="Extracting PTB-XL"):
            if member.endswith("/"):
                continue
            parts = member.split("/", 1)
            rel = parts[1] if len(parts) == 2 else parts[0]
            if not rel:
                continue
            if rel.startswith("records500/") and not include_500hz:
                continue
            out_path = data_dir / rel
            if out_path.exists() and out_path.stat().st_size > 0:
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, out_path.open("wb") as dst:
                dst.write(src.read())
    return data_dir


def build_ptbxl_cache(data_dir: Path, fs: int = 100) -> Path:
    """Read WFDB records and cache contiguous float32 X_12 & X_8 arrays for fast GPU loading."""
    fs_int = int(fs)
    if fs_int not in (100, 500):
        raise ValueError(f"PTB-XL native rates are 100 or 500 Hz, got {fs_int}")
    col = "filename_lr" if fs_int == 100 else "filename_hr"
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    x12_path = cache_dir / f"X_12_{fs_int}hz.npy"
    x8_path = cache_dir / f"X_8_{fs_int}hz.npy"
    meta_path = cache_dir / f"meta_{fs_int}hz.parquet"

    if x12_path.exists() and x8_path.exists() and meta_path.exists():
        print(f"Cache already present at {cache_dir} ({fs_int} Hz).")
        return cache_dir

    df = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    n_rec = len(df)
    n_samples = fs_int * 10
    X_12 = np.empty((n_rec, 12, n_samples), dtype=np.float32)
    X_8 = np.empty((n_rec, 8, n_samples), dtype=np.float32)

    for row_i, (_, row) in enumerate(tqdm(df.iterrows(), total=n_rec, desc=f"Caching {fs_int}Hz")):
        rec_path = str(data_dir / str(row[col]))
        sig, fields = wfdb.rdsamp(rec_path)
        sig_names = list(fields["sig_name"])
        if sig.shape[0] != n_samples:
            raise ValueError(f"Expected {n_samples} samples in {rec_path}, got {sig.shape}")
        sig_12 = sig.T.astype(np.float32)  # (12, T) in mV
        X_12[row_i] = sig_12
        X_8[row_i] = select_8_leads_from_wfdb(sig_12, sig_names)

    np.save(x12_path, X_12)
    np.save(x8_path, X_8)
    df[["patient_id", "strat_fold", "scp_codes", "filename_lr", "filename_hr"]].to_parquet(
        meta_path
    )
    print(f"Cached {n_rec} PTB-XL records ({fs_int} Hz) -> {x8_path} ({X_8.nbytes / 1e9:.2f} GB)")
    return cache_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and cache PTB-XL v1.0.3 for 05_ml_pipeline.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ML_ROOT / "data" / "ptbxl",
        help="Destination PTB-XL directory.",
    )
    parser.add_argument("--fs", type=int, default=100, choices=[100, 500], help="Cache rate (Hz).")
    parser.add_argument(
        "--include-500hz",
        action="store_true",
        help="Also extract records500/ (requires ~3 GB extra disk).",
    )
    args = parser.parse_args()
    ensure_ptbxl_extracted(args.data_dir, include_500hz=(args.include_500hz or args.fs == 500))
    build_ptbxl_cache(args.data_dir, fs=args.fs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
