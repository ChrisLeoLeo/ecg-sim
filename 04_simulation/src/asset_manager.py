"""Stdlib-only asset downloader, checksum verifier, and readiness checks for ECG simulation assets."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple
import urllib.request
import zipfile


BODYPARTS3D_ZENODO_DOI = "10.5281/zenodo.11047831"
BODYPARTS3D_ZENODO_URL = "https://zenodo.org/api/records/11047831/files/msh.zip/content"
BODYPARTS3D_MSH_ZIP_MD5 = "3cda5acde69cc447251f5802be1c0f0f"
BODYPARTS3D_MSH_ZIP_SIZE = 87_813_635
DEFAULT_HTTP_USER_AGENT = "ecg-sim/1.0 (https://github.com/ChrisLeoLeo/ecg-sim)"

NSTDB_BASE_URL = "https://physionet.org/files/nstdb/1.0.0"
NSTDB_DEFAULT_RECORDS: Tuple[str, ...] = ("bw", "ma", "em")

TIER3_REQUIRED_ZIPS: Tuple[str, ...] = (
    "bratislava_2026_challenge/AllTrainingSignals.zip",
    "bratislava_2026_challenge/TrainingGeometries.zip",
    "bratislava_2026_challenge/Bratislava-TestingData.zip",
    "bratislava_2026_challenge/Bratislava-TestingGeometries.zip",
    "kit/KIT-20-PVC_Clinical_1906-10-30.zip",
    "kit/KIT-20-PVC_Simulation-1906-10-30_EP_EndoEpi.zip",
)


def is_offline_mode() -> bool:
    """Return True if ECG_OFFLINE disables automatic network downloads."""
    return os.environ.get("ECG_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def _md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_atomic(
    url: str,
    dest: Path,
    expected_md5: Optional[str] = None,
    label: str = "",
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    timeout: int = 120,
) -> Path:
    """Stream-download a URL to a temporary file, verify MD5 if given, and atomically rename."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".tmp")
    disp_label = label or dest.name
    hasher = hashlib.md5() if expected_md5 is not None else None

    try:
        req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_HTTP_USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            last_pct = -1
            if progress_callback is not None:
                progress_callback(f"Downloading {disp_label}...", 0, 100 if total > 0 else 0)
            with tmp_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    if hasher is not None:
                        hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_callback is not None:
                        if total > 0:
                            pct = min(100, int(round(100.0 * downloaded / total)))
                            if pct != last_pct:
                                last_pct = pct
                                progress_callback(
                                    f"Downloading {disp_label} ({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)...",
                                    pct,
                                    100,
                                )
                        else:
                            progress_callback(
                                f"Downloading {disp_label} ({downloaded / 1e6:.1f} MB)...",
                                0,
                                0,
                            )

        if expected_md5 is not None and hasher is not None:
            actual_md5 = hasher.hexdigest().lower()
            if actual_md5 != expected_md5.lower():
                raise ValueError(
                    f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {actual_md5}"
                )

        tmp_path.replace(dest)
        return dest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _validate_zip_members(zf: zipfile.ZipFile) -> None:
    """Reject zip entries with absolute paths or '..' traversal components."""
    for info in zf.infolist():
        p = Path(info.filename)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Unsafe zip member path detected: {info.filename!r}")


def _extract_member_atomic(zf: zipfile.ZipFile, member_name: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".tmp")
    try:
        with zf.open(member_name) as src, tmp_path.open("wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
        tmp_path.replace(dest)
        return dest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def ensure_bodyparts3d_mesh(
    msh_path: str | Path,
    *,
    auto_download: bool = True,
    keep_zip: bool = False,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    url: str = BODYPARTS3D_ZENODO_URL,
    expected_md5: Optional[str] = BODYPARTS3D_MSH_ZIP_MD5,
) -> Path:
    """Ensure BodyParts3D torso .msh exists locally, downloading from Zenodo if needed."""
    msh_path = Path(msh_path)
    if msh_path.exists() and msh_path.stat().st_size > 0:
        return msh_path

    candidate_zips: List[Path] = []
    if len(msh_path.parents) >= 3:
        candidate_zips.append(msh_path.parents[2] / "msh.zip")
    if len(msh_path.parents) >= 2:
        cand_local = msh_path.parents[1] / "msh.zip"
        if cand_local not in candidate_zips:
            candidate_zips.append(cand_local)

    zip_path: Optional[Path] = None
    for cand in candidate_zips:
        if cand.exists() and cand.stat().st_size > 0:
            if expected_md5 is None or _md5_file(cand).lower() == expected_md5.lower():
                zip_path = cand
                break
            raise ValueError(
                f"Existing archive {cand} failed MD5 verification (expected {expected_md5}). "
                "Delete the corrupted zip and retry."
            )

    downloaded_zip = False
    if zip_path is None:
        if not auto_download or is_offline_mode():
            raise FileNotFoundError(
                f"BodyParts3D mesh missing at {msh_path}. "
                f"Run 'python setup_assets.py --sim' (online) or manually download msh.zip from "
                f"https://doi.org/{BODYPARTS3D_ZENODO_DOI} and extract '{msh_path.name}' to {msh_path}."
            )
        target_zip = msh_path.parents[1] / "msh.zip" if len(msh_path.parents) >= 2 else msh_path.with_name("msh.zip")
        zip_path = _download_atomic(
            url,
            target_zip,
            expected_md5=expected_md5,
            label="BodyParts3D torso mesh (Zenodo)",
            progress_callback=progress_callback,
            timeout=180,
        )
        downloaded_zip = True

    if progress_callback is not None:
        progress_callback(f"Extracting {msh_path.name} from {zip_path.name}...", 0, 0)

    with zipfile.ZipFile(zip_path) as zf:
        _validate_zip_members(zf)
        target_member: Optional[str] = None
        trachea_member: Optional[str] = None
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            base = Path(name).name
            if base == msh_path.name:
                target_member = name
            elif base == "Trachea.msh":
                trachea_member = name

        if target_member is None:
            raise RuntimeError(f"Expected {msh_path.name!r} inside {zip_path}, not found.")

        _extract_member_atomic(zf, target_member, msh_path)
        if trachea_member is not None:
            trachea_dest = msh_path.parent / "Trachea.msh"
            if not (trachea_dest.exists() and trachea_dest.stat().st_size > 0):
                _extract_member_atomic(zf, trachea_member, trachea_dest)

    if downloaded_zip and not keep_zip:
        zip_path.unlink(missing_ok=True)

    return msh_path


def ensure_nstdb_files(
    data_dir: str | Path,
    *,
    auto_download: bool = True,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> Path:
    """Ensure PhysioNet MIT-BIH nstdb v1.0.0 bw/ma/em (.hea/.dat) exist locally."""
    data_dir = Path(data_dir)
    missing: List[Tuple[str, Path]] = []
    for rec in NSTDB_DEFAULT_RECORDS:
        for ext in ("hea", "dat"):
            dest = data_dir / f"{rec}.{ext}"
            if not (dest.exists() and dest.stat().st_size > 0):
                missing.append((f"{rec}.{ext}", dest))

    if not missing:
        return data_dir

    if not auto_download or is_offline_mode():
        missing_str = ", ".join(name for name, _ in missing)
        raise FileNotFoundError(
            f"MIT-BIH nstdb files missing in {data_dir} ({missing_str}). "
            "Run 'python setup_assets.py --sim' with network access to download them."
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    for fname, dest in missing:
        url = f"{NSTDB_BASE_URL}/{fname}"
        _download_atomic(
            url,
            dest,
            expected_md5=None,
            label=f"MIT-BIH nstdb {fname}",
            progress_callback=progress_callback,
            timeout=60,
        )
    return data_dir


def check_tier3_datasets(sim_root: str | Path) -> Tuple[bool, List[Path]]:
    """Verify presence of registration-gated EDGAR Tier-3 Bratislava & KIT zip archives."""
    tier3_root = Path(sim_root) / "meshes" / "tier3_datasets"
    missing: List[Path] = []
    for rel in TIER3_REQUIRED_ZIPS:
        p = tier3_root / rel
        if not (p.exists() and p.stat().st_size > 0):
            missing.append(p)
    return len(missing) == 0, missing


def format_missing_tier3_message(missing: Sequence[Path], sim_root: str | Path) -> str:
    """Build a clear error/help message for missing Tier-3 EDGAR datasets."""
    tier3_root = Path(sim_root) / "meshes" / "tier3_datasets"
    missing_lines = "\n".join(f"  - {p}" for p in missing)
    return (
        f"Missing {len(missing)} Tier-3 external BSPM dataset archive(s) under {tier3_root}:\n"
        f"{missing_lines}\n\n"
        "How to obtain them:\n"
        "  1. Authorized team GCS sync:\n"
        "       python setup_assets.py --pull-cloud --bucket gs://<team-bucket>/ecg-sim --scope tier3\n"
        "  2. Manual download from EDGAR (https://edgar.sci.utah.edu/) / Bratislava 2026 ECGI Challenge\n"
        "     into 04_simulation/meshes/tier3_datasets/bratislava_2026_challenge/ and .../kit/.\n"
    )
