"""One-command asset bootstrap, FEM cache warmer, status checker, and team GCS sync CLI.

Usage examples:
    python setup_assets.py --status
    python setup_assets.py --sim
    python setup_assets.py --warm-caches
    python setup_assets.py --ptbxl --ptbxl-fs 100
    python setup_assets.py --pull-cloud --bucket gs://<team-bucket>/ecg-sim --scope all
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent
SIM_ROOT = REPO_ROOT / "04_simulation"
SIM_SRC_DIR = SIM_ROOT / "src"
ML_ROOT = REPO_ROOT / "05_ml_pipeline"

if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from src.asset_manager import (  # noqa: E402
    NSTDB_DEFAULT_RECORDS,
    TIER3_REQUIRED_ZIPS,
    check_tier3_datasets,
    ensure_bodyparts3d_mesh,
    ensure_nstdb_files,
)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    return sum(int(p.stat().st_size) for p in path.rglob("*") if p.is_file())


def _fmt_size(n_bytes: int) -> str:
    if n_bytes <= 0:
        return "0 B"
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.2f} GB"
    if n_bytes >= 1e6:
        return f"{n_bytes / 1e6:.1f} MB"
    if n_bytes >= 1e3:
        return f"{n_bytes / 1e3:.1f} KB"
    return f"{n_bytes} B"


def _cli_progress(msg: str, current: int, total: int) -> None:
    if total > 0:
        print(f"  [{current:>3d}/{total}] {msg}", flush=True)
    else:
        print(f"  {msg}", flush=True)


def print_status(repo_root: Path = REPO_ROOT) -> int:
    """Print an overview table of all simulation, cache, dataset, and ML assets."""
    sim_root = repo_root / "04_simulation"
    ml_root = repo_root / "05_ml_pipeline"
    bp_dir = sim_root / "meshes" / "bodyparts3d_torso"

    msh_path = bp_dir / "msh" / "Torso with organs.msh"
    fem_cache_path = bp_dir / "msh" / "Torso with organs.cached_fem.npz"
    v12_cache_path = bp_dir / "virtual_12lead_cache.npz"
    skin_cache_path = bp_dir / "skin_electrode_cache.npz"
    nstdb_dir = sim_root / "meshes" / "nstdb"
    bundle_manifest = ml_root / "transfer_bundles" / "v1_subpec_z114" / "bundle_manifest.json"
    ptbxl_cache_dir = ml_root / "data" / "ptbxl" / "cache"
    tier3_dir = sim_root / "meshes" / "tier3_datasets"
    runs_dir = ml_root / "results" / "runs"

    nstdb_ok = all(
        (nstdb_dir / f"{rec}.{ext}").exists() and (nstdb_dir / f"{rec}.{ext}").stat().st_size > 0
        for rec in NSTDB_DEFAULT_RECORDS
        for ext in ("hea", "dat")
    )

    skin_detail = "auto-computed on demand"
    if skin_cache_path.exists():
        try:
            import numpy as np  # optional in bare python

            with np.load(skin_cache_path, allow_pickle=False) as d:
                n_cached = int(len(d["skin_node_ids"]))
            skin_detail = f"{n_cached} cached skin nodes"
        except Exception:
            skin_detail = "present"

    ptbxl_100 = (ptbxl_cache_dir / "X_8_100hz.npy").exists() and (ptbxl_cache_dir / "meta_100hz.parquet").exists()
    ptbxl_500 = (ptbxl_cache_dir / "X_8_500hz.npy").exists() and (ptbxl_cache_dir / "meta_500hz.parquet").exists()
    ptbxl_status = (
        "100Hz + 500Hz" if (ptbxl_100 and ptbxl_500)
        else ("100Hz only" if ptbxl_100 else ("500Hz only" if ptbxl_500 else "MISSING"))
    )

    t3_ok, t3_missing = check_tier3_datasets(sim_root)
    t3_present_count = len(TIER3_REQUIRED_ZIPS) - len(t3_missing)
    run_dirs = [p for p in runs_dir.iterdir() if p.is_dir()] if runs_dir.exists() else []

    rows = [
        (
            "BodyParts3D Torso Mesh",
            "READY" if msh_path.exists() else "MISSING (auto-downloads)",
            _fmt_size(_dir_size_bytes(msh_path)),
            "Zenodo 10.5281/zenodo.11047831 (--sim)",
        ),
        (
            "FEM Mesh Cache",
            "READY" if fem_cache_path.exists() else "COLD (auto-builds)",
            _fmt_size(_dir_size_bytes(fem_cache_path)),
            "Built on first load (~25 s) or --warm-caches",
        ),
        (
            "Virtual 12-Lead Cache",
            "READY" if v12_cache_path.exists() else "COLD (auto-builds)",
            _fmt_size(_dir_size_bytes(v12_cache_path)),
            "Built on first load (~2.5 min) or --warm-caches",
        ),
        (
            "Skin Electrode Cache",
            "READY" if skin_cache_path.exists() else "COLD (on demand)",
            _fmt_size(_dir_size_bytes(skin_cache_path)),
            skin_detail,
        ),
        (
            "MIT-BIH NSTDB Noise",
            "READY" if nstdb_ok else "MISSING (auto-downloads)",
            _fmt_size(_dir_size_bytes(nstdb_dir)),
            "PhysioNet nstdb v1.0.0 (--sim)",
        ),
        (
            "Stage 0 ML Bundle",
            "READY" if bundle_manifest.exists() else "MISSING",
            _fmt_size(_dir_size_bytes(bundle_manifest.parent)),
            "Git-tracked (v1_subpec_z114)",
        ),
        (
            "PTB-XL Dataset Cache",
            ptbxl_status,
            _fmt_size(_dir_size_bytes(ptbxl_cache_dir.parent)),
            "CLI-triggered (--ptbxl --ptbxl-fs 100)",
        ),
        (
            "Tier-3 External BSPMs",
            "READY" if t3_ok else f"PARTIAL/MISSING ({t3_present_count}/{len(TIER3_REQUIRED_ZIPS)})",
            _fmt_size(_dir_size_bytes(tier3_dir)),
            "EDGAR portal or --pull-cloud --scope tier3",
        ),
        (
            "ML Pipeline Runs",
            f"{len(run_dirs)} run dir(s)" if run_dirs else "NONE locally",
            _fmt_size(_dir_size_bytes(runs_dir)),
            "Train on GPU VM or --pull-cloud --scope runs",
        ),
    ]

    print("\n=== ECG Research Repository Asset Status ===")
    print(f"Repository root: {repo_root}\n")
    w1 = max(len(r[0]) for r in rows)
    w2 = max(len(r[1]) for r in rows)
    w3 = max(len(r[2]) for r in rows)
    header = f"{'Asset':<{w1}} | {'Status':<{w2}} | {'Size':>{w3}} | Source / Notes"
    print(header)
    print("-" * len(header) + "-" * 24)
    for name, status, size_str, notes in rows:
        print(f"{name:<{w1}} | {status:<{w2}} | {size_str:>{w3}} | {notes}")
    print()
    return 0


def bootstrap_sim(repo_root: Path = REPO_ROOT, keep_zip: bool = False) -> None:
    """Download & verify BodyParts3D mesh and MIT-BIH nstdb noise files."""
    sim_root = repo_root / "04_simulation"
    msh_path = sim_root / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
    nstdb_dir = sim_root / "meshes" / "nstdb"

    print("[setup_assets] Ensuring BodyParts3D adult torso mesh...")
    ensure_bodyparts3d_mesh(msh_path, auto_download=True, keep_zip=keep_zip, progress_callback=_cli_progress)
    print(f"  OK: {msh_path}")

    print("[setup_assets] Ensuring MIT-BIH nstdb noise records (bw, ma, em)...")
    ensure_nstdb_files(nstdb_dir, auto_download=True, progress_callback=_cli_progress)
    print(f"  OK: {nstdb_dir}")


def warm_caches(repo_root: Path = REPO_ROOT, keep_zip: bool = False) -> None:
    """Ensure raw simulation assets, then pre-build FEM, 12-lead, and default 5-pad caches."""
    bootstrap_sim(repo_root=repo_root, keep_zip=keep_zip)
    sim_root = repo_root / "04_simulation"

    from src.cardiac_tmp_engine import get_or_compute_12lead_fields, partition_heart_wall
    from src.clinical_transfer import get_or_solve_skin_nodes, snap_points_to_skin_nodes
    from src.desktop_session import DEFAULT_LAYOUT_PRESETS
    from src.fem_leadfield import LeadFieldSolver
    from src.mesh_loader import load_bodyparts3d_torso

    msh_path = sim_root / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
    cache_12_path = sim_root / "meshes" / "bodyparts3d_torso" / "virtual_12lead_cache.npz"
    cache_skin_path = sim_root / "meshes" / "bodyparts3d_torso" / "skin_electrode_cache.npz"

    t0 = time.perf_counter()
    print("[warm_caches] Loading torso mesh & building .cached_fem.npz if missing...")
    mesh = load_bodyparts3d_torso(msh_path, progress_callback=_cli_progress)
    print(f"  Mesh ready in {time.perf_counter() - t0:.1f} s.")

    t1 = time.perf_counter()
    partitions = partition_heart_wall(mesh)
    print(f"  HeartWall partitioned in {time.perf_counter() - t1:.1f} s.")

    solver = None
    if not cache_12_path.exists():
        t_s = time.perf_counter()
        print("[warm_caches] Assembling LeadFieldSolver & PyAMG preconditioner...")
        solver = LeadFieldSolver(mesh)
        print(f"  Solver assembled in {time.perf_counter() - t_s:.1f} s.")

    t2 = time.perf_counter()
    get_or_compute_12lead_fields(
        mesh, partitions, cache_12_path, solver=solver, progress_callback=_cli_progress
    )
    print(f"  virtual_12lead_cache.npz ready in {time.perf_counter() - t2:.1f} s.")

    preset_specs = DEFAULT_LAYOUT_PRESETS["Sub-Pectoral 5-Pad Bipolar Tree (Recommended)"]
    coords = [xyz for _, xyz in preset_specs]
    node_ids, _ = snap_points_to_skin_nodes(mesh, coords)
    t3 = time.perf_counter()
    print("[warm_caches] Solving/verifying default 5-pad preset skin nodes (rtol=1e-6)...")
    _, solver = get_or_solve_skin_nodes(
        mesh,
        partitions,
        node_ids.tolist(),
        cache_path=cache_skin_path,
        solver=solver,
        rtol=1e-6,
        progress_callback=lambda done, tot, nid: _cli_progress(
            f"Skin node {nid} ({done}/{tot})", done, tot
        ),
    )
    print(f"  skin_electrode_cache.npz ready in {time.perf_counter() - t3:.1f} s.")
    print(f"[warm_caches] Completed all caches in {time.perf_counter() - t0:.1f} s.")


def setup_ptbxl(repo_root: Path = REPO_ROOT, fs: int = 100, include_500hz: bool = False) -> int:
    """Invoke 05_ml_pipeline's PTB-XL downloader and cache builder."""
    script_path = repo_root / "05_ml_pipeline" / "src" / "datasets" / "download_ptbxl.py"
    data_dir = repo_root / "05_ml_pipeline" / "data" / "ptbxl"
    cmd = [
        sys.executable,
        str(script_path),
        "--data-dir",
        str(data_dir),
        "--fs",
        str(int(fs)),
    ]
    if include_500hz or int(fs) == 500:
        cmd.append("--include-500hz")
    print(f"[setup_assets] Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(repo_root), check=False)
    return int(res.returncode)


def build_cloud_sync_commands(
    direction: str,
    bucket: str,
    scopes: Sequence[str],
    *,
    repo_root: Path = REPO_ROOT,
    project: Optional[str] = None,
    dry_run: bool = False,
) -> List[Tuple[str, List[str], Path]]:
    """Construct validated `gcloud storage rsync` commands for team cloud asset sync."""
    if direction not in ("pull", "push"):
        raise ValueError(f"Unsupported cloud sync direction {direction!r}; expected 'pull' or 'push'.")
    clean_bucket = bucket.strip().rstrip("/")
    if not clean_bucket.startswith("gs://") or len(clean_bucket) <= 5:
        raise ValueError(f"GCS bucket URI must start with 'gs://', got {bucket!r}.")

    expanded: List[str] = []
    for sc in scopes:
        if sc == "all":
            for sub in ("runs", "tier3"):
                if sub not in expanded:
                    expanded.append(sub)
        elif sc not in expanded:
            expanded.append(sc)

    scope_map: Dict[str, Tuple[Path, str, Tuple[str, ...]]] = {
        "runs": (
            repo_root / "05_ml_pipeline" / "results" / "runs",
            f"{clean_bucket}/ml_runs",
            (),
        ),
        "tier3": (
            repo_root / "04_simulation" / "meshes" / "tier3_datasets",
            f"{clean_bucket}/tier3_datasets",
            (),
        ),
        "caches": (
            repo_root / "04_simulation" / "meshes" / "bodyparts3d_torso",
            f"{clean_bucket}/bodyparts3d_caches",
            (r".*\.msh$",),
        ),
    }

    commands: List[Tuple[str, List[str], Path]] = []
    for sc in expanded:
        if sc not in scope_map:
            raise ValueError(f"Unknown cloud sync scope {sc!r}; expected one of {list(scope_map)}.")
        local_dir, gcs_uri, excludes = scope_map[sc]
        src, dst = (gcs_uri, str(local_dir)) if direction == "pull" else (str(local_dir), gcs_uri)
        cmd = ["gcloud", "storage", "rsync", src, dst, "--recursive", "--quiet"]
        for pat in excludes:
            cmd.append(f"--exclude={pat}")
        if dry_run:
            cmd.append("--dry-run")
        if project:
            cmd.append(f"--project={project}")
        commands.append((sc, cmd, local_dir))
    return commands


def run_cloud_sync(
    direction: str,
    bucket: Optional[str],
    scopes: Sequence[str],
    *,
    repo_root: Path = REPO_ROOT,
    project: Optional[str] = None,
    dry_run: bool = False,
) -> int:
    """Execute `gcloud storage rsync` for authorized team ML runs, Tier-3 datasets, or caches."""
    resolved_bucket = bucket or os.environ.get("ECG_ASSET_BUCKET")
    if not resolved_bucket:
        print(
            "Error: Specify --bucket gs://<team-bucket>/ecg-sim or set ECG_ASSET_BUCKET.",
            file=sys.stderr,
        )
        return 2
    if shutil.which("gcloud") is None:
        print(
            "Error: 'gcloud' CLI not found on PATH. Install Google Cloud SDK and run "
            "'gcloud auth login' before syncing team assets.",
            file=sys.stderr,
        )
        return 2

    commands = build_cloud_sync_commands(
        direction=direction,
        bucket=resolved_bucket,
        scopes=scopes,
        repo_root=repo_root,
        project=project,
        dry_run=dry_run,
    )
    for sc, cmd, local_dir in commands:
        if direction == "pull":
            local_dir.mkdir(parents=True, exist_ok=True)
        elif not local_dir.exists():
            print(f"Error: Local directory for scope '{sc}' does not exist: {local_dir}", file=sys.stderr)
            return 2
        print(f"[cloud-{direction}:{sc}] {' '.join(cmd)}")
        res = subprocess.run(cmd, cwd=str(repo_root), check=False)
        if res.returncode != 0:
            return int(res.returncode)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bootstrap meshes/noise/caches, download PTB-XL, or sync team cloud assets."
    )
    parser.add_argument("--status", action="store_true", help="Print status of all local assets and exit.")
    parser.add_argument("--sim", action="store_true", help="Download BodyParts3D mesh and MIT-BIH nstdb.")
    parser.add_argument(
        "--warm-caches",
        action="store_true",
        help="Ensure sim assets and pre-build .cached_fem.npz, virtual_12lead_cache.npz, and 5-pad cache.",
    )
    parser.add_argument("--keep-zip", action="store_true", help="Keep downloaded msh.zip after extracting.")
    parser.add_argument("--ptbxl", action="store_true", help="Download and cache PhysioNet PTB-XL v1.0.3.")
    parser.add_argument("--ptbxl-fs", type=int, default=100, choices=[100, 500], help="PTB-XL cache rate (Hz).")
    parser.add_argument("--include-500hz", action="store_true", help="Also extract 500 Hz PTB-XL records.")
    parser.add_argument("--pull-cloud", action="store_true", help="Pull team assets from GCS via gcloud storage rsync.")
    parser.add_argument("--push-cloud", action="store_true", help="Push team assets to GCS via gcloud storage rsync.")
    parser.add_argument(
        "--bucket",
        type=str,
        default=None,
        help="Team GCS prefix (e.g., gs://my-team-bucket/ecg-sim); defaults to $ECG_ASSET_BUCKET.",
    )
    parser.add_argument("--project", type=str, default=None, help="Optional GCP project ID for gcloud.")
    parser.add_argument(
        "--scope",
        nargs="+",
        choices=("runs", "tier3", "caches", "all"),
        default=["all"],
        help="Cloud sync scopes ('all' syncs runs + tier3; add 'caches' to sync FEM/skin .npz caches).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview cloud rsync operations without transferring.")

    args = parser.parse_args(argv)
    if args.pull_cloud and args.push_cloud:
        print("Error: Specify either --pull-cloud or --push-cloud, not both.", file=sys.stderr)
        return 2

    no_action = not any(
        (args.status, args.sim, args.warm_caches, args.ptbxl, args.pull_cloud, args.push_cloud)
    )
    if no_action:
        args.sim = True

    if args.status:
        return print_status(REPO_ROOT)

    if args.warm_caches:
        warm_caches(REPO_ROOT, keep_zip=args.keep_zip)
    elif args.sim:
        bootstrap_sim(REPO_ROOT, keep_zip=args.keep_zip)

    if args.ptbxl:
        rc = setup_ptbxl(REPO_ROOT, fs=args.ptbxl_fs, include_500hz=args.include_500hz)
        if rc != 0:
            return rc

    if args.pull_cloud:
        return run_cloud_sync(
            "pull",
            args.bucket,
            args.scope,
            repo_root=REPO_ROOT,
            project=args.project,
            dry_run=args.dry_run,
        )
    if args.push_cloud:
        return run_cloud_sync(
            "push",
            args.bucket,
            args.scope,
            repo_root=REPO_ROOT,
            project=args.project,
            dry_run=args.dry_run,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
