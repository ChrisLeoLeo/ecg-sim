"""Offline pre-cache tool: solve evenly spaced skin nodes in a sub-pectoral Z band."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import List, Optional

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from src.cardiac_tmp_engine import partition_heart_wall
from src.clinical_transfer import get_or_solve_skin_nodes, read_cached_skin_rtols
from src.desktop_session import DEFAULT_STRAP_WIDTH_CM, DEFAULT_STRAP_Z_CM
from src.fem_leadfield import LeadFieldSolver
from src.mesh_loader import load_bodyparts3d_torso


DEFAULT_MSH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
DEFAULT_CACHE = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "skin_electrode_cache.npz"


def select_belt_skin_nodes(
    mesh,
    z_center_cm: float,
    width_cm: float,
    spacing_cm: float = 2.5,
    anterior_only: bool = False,
    y_max_cm: Optional[float] = None,
    sternum_excl_cm: Optional[float] = None,
) -> np.ndarray:
    """Select well-spaced outer skin node IDs within [z_center - width/2, z_center + width/2]."""
    skin_ids = mesh.skin_node_indices
    pts = mesh.points[skin_ids]

    z_c = float(z_center_cm) / 100.0
    half_w = max(float(width_cm), 0.2) / 200.0
    mask = np.abs(pts[:, 2] - z_c) <= half_w
    if y_max_cm is not None:
        mask &= pts[:, 1] <= (float(y_max_cm) / 100.0)
    elif anterior_only:
        mask &= pts[:, 1] <= -0.05
    if sternum_excl_cm is not None and float(sternum_excl_cm) > 0.0:
        mask &= np.abs(pts[:, 0]) >= (float(sternum_excl_cm) / 100.0)

    cand_ids = skin_ids[mask]
    cand_pts = pts[mask]
    if len(cand_ids) == 0:
        return np.zeros(0, dtype=np.int32)

    # Order deterministically from anterior midline outward so center chest pads come first
    order = np.lexsort((cand_pts[:, 2], np.abs(cand_pts[:, 0]), cand_pts[:, 1]))
    cand_ids = cand_ids[order]
    cand_pts = cand_pts[order]

    min_dist = max(float(spacing_cm) / 100.0, 0.0)
    if min_dist <= 0.0:
        return cand_ids.astype(np.int32)

    selected_idx: List[int] = []
    selected_pts: List[np.ndarray] = []
    min_d2 = min_dist ** 2
    for idx in range(len(cand_ids)):
        p = cand_pts[idx]
        if not selected_pts:
            selected_idx.append(int(cand_ids[idx]))
            selected_pts.append(p)
            continue
        arr = np.vstack(selected_pts)
        d2 = np.min(np.sum((arr - p) ** 2, axis=1))
        if d2 >= min_d2:
            selected_idx.append(int(cand_ids[idx]))
            selected_pts.append(p)

    return np.asarray(selected_idx, dtype=np.int32)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-solve a grid of outer skin nodes inside a torso Z band into skin_electrode_cache.npz"
    )
    parser.add_argument(
        "--z-center",
        type=float,
        default=DEFAULT_STRAP_Z_CM,
        help=f"Band center Z in cm (default: {DEFAULT_STRAP_Z_CM:.1f})",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=DEFAULT_STRAP_WIDTH_CM,
        help=f"Band height/width in cm (default: {DEFAULT_STRAP_WIDTH_CM:.1f})",
    )
    parser.add_argument("--spacing-cm", type=float, default=2.5, help="Minimum node spacing in cm (default: 2.5)")
    parser.add_argument("--rtol", type=float, default=1e-6, help="CG solver relative tolerance (default: 1e-6)")
    parser.add_argument(
        "--anterior-only",
        action="store_true",
        help="Restrict grid to anterior/lateral chest (Y <= -5 cm)",
    )
    parser.add_argument(
        "--y-max-cm",
        type=float,
        default=None,
        help="Optional posterior cutoff in cm (keep nodes with Y <= y_max_cm; supersedes --anterior-only)",
    )
    parser.add_argument(
        "--sternum-excl-cm",
        type=float,
        default=None,
        help="Optional half-width sternum exclusion zone in cm (keep nodes with |X| >= sternum_excl_cm)",
    )
    parser.add_argument("--max-nodes", type=int, default=None, help="Optional cap on new nodes to solve")
    parser.add_argument("--batch-size", type=int, default=8, help="Incremental disk save batch size (default: 8)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report node counts without initializing PyAMG or solving FEM systems",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    mesh = load_bodyparts3d_torso(DEFAULT_MSH)
    partitions = partition_heart_wall(mesh)

    target_ids = select_belt_skin_nodes(
        mesh,
        z_center_cm=args.z_center,
        width_cm=args.width,
        spacing_cm=args.spacing_cm,
        anterior_only=args.anterior_only,
        y_max_cm=args.y_max_cm,
        sternum_excl_cm=args.sternum_excl_cm,
    )
    cached_rtols = read_cached_skin_rtols(DEFAULT_CACHE, partitions)
    missing_ids = [
        int(nid)
        for nid in target_ids
        if int(nid) not in cached_rtols or cached_rtols[int(nid)] > float(args.rtol) * 1.05
    ]
    if args.max_nodes is not None:
        missing_ids = missing_ids[: max(0, int(args.max_nodes))]

    print(
        f"[precache_belt] Band Z={args.z_center:.1f} cm +/- {args.width/2.0:.1f} cm "
        f"(spacing={args.spacing_cm:.1f} cm, anterior_only={args.anterior_only}, "
        f"y_max_cm={args.y_max_cm}, sternum_excl_cm={args.sternum_excl_cm}):"
    )
    print(f"  Grid nodes selected : {len(target_ids)}")
    print(f"  Already satisfied   : {len(target_ids) - len(missing_ids)} (at rtol <= {args.rtol:.0e})")
    print(f"  To solve now        : {len(missing_ids)}")

    if args.dry_run or not missing_ids:
        print(f"  Completed check in {time.perf_counter() - t0:.2f} s.")
        return 0

    print("  Assembling LeadFieldSolver & PyAMG preconditioner...")
    solver = LeadFieldSolver(mesh, rtol=float(args.rtol))
    batch = max(1, int(args.batch_size))
    for start in range(0, len(missing_ids), batch):
        sub = missing_ids[start : start + batch]
        t_b = time.perf_counter()
        get_or_solve_skin_nodes(
            mesh,
            partitions,
            sub,
            cache_path=DEFAULT_CACHE,
            solver=solver,
            rtol=float(args.rtol),
        )
        done = min(start + len(sub), len(missing_ids))
        print(
            f"  Saved batch {start + 1}..{done}/{len(missing_ids)} "
            f"({time.perf_counter() - t_b:.1f} s)"
        )

    print(f"[precache_belt] Finished all batches in {time.perf_counter() - t0:.1f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
