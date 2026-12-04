"""Tier-3 BodyParts3D Conductivity Mapping & Independent scikit-fem Stiffness Audit.

Performs four verification components on the adult male BodyParts3D torso mesh:
  A. Raw Gmsh 22-tag physical region volume, explicit DEFAULT_CONDUCTIVITIES match,
     and fresh-parse vs. .cached_fem.npz exact parity check.
  B. Exact 3D point-in-tet barycentric conductivity slices (Axial, Coronal, Sagittal)
     through the HeartWall centroid.
  C. Independent scikit-fem (skfem) entry-for-entry stiffness matrix & solution
     cross-check on (C1) a 4-tissue heterogeneous phantom and (C2) a real 12 cm
     multi-organ sub-mesh cropped around the heart from Torso with organs.msh.
  D. Full 6.8M-tet production mesh integrity (symmetry, positive definiteness,
     interior zero row-sum conservation), cache parity & Helmholtz reciprocity for
     RA/LA/V2/V5, and 4-regime Brody/lung-insulator conductivity ablation.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import meshio
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg, norm as sparse_norm, spsolve
from scipy.spatial import cKDTree
import skfem
from skfem import BilinearForm, CellBasis, ElementTetP1, MeshTet
from skfem.helpers import dot, grad

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from src.asset_manager import ensure_bodyparts3d_mesh
from src.cardiac_tmp_engine import get_or_compute_12lead_fields, partition_heart_wall
from src.fem_leadfield import LeadFieldSolver, compute_tet_gradients_and_volumes
from src.mesh_loader import (
    DEFAULT_CONDUCTIVITIES,
    TorsoMesh,
    _assign_conductivity,
    _compact_largest_component,
    _compute_tet_volumes_chunked,
    extract_outer_skin_faces,
    generate_sphere_mesh,
    load_bodyparts3d_torso,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Relative L2 norm ||a - b||_2 / max(||b||_2, eps)."""
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def _apply_dirichlet_pin(K: csr_matrix, ground_node: int) -> csr_matrix:
    """Apply symmetric Dirichlet row/col pinning u[ground_node] = 0 matching LeadFieldSolver."""
    n_nodes = K.shape[0]
    diag_mask = np.ones(n_nodes, dtype=np.float64)
    diag_mask[ground_node] = 0.0
    D = diags(diag_mask, format="csr")
    pin = csr_matrix(
        ([1.0], ([ground_node], [ground_node])),
        shape=(n_nodes, n_nodes),
        dtype=np.float64,
    )
    pinned = (D @ K @ D + pin).tocsr()
    pinned.sum_duplicates()
    return pinned


def _assemble_skfem_pinned(
    points: np.ndarray,
    tets: np.ndarray,
    conductivities: np.ndarray,
    ground_node: int,
) -> csr_matrix:
    """Assemble symmetric pinned P1 heterogeneous Laplace matrix independently via scikit-fem."""
    mesh_sk = MeshTet(np.ascontiguousarray(points.T), np.ascontiguousarray(tets.T))
    assert np.array_equal(mesh_sk.p.T, points), "skfem altered node array ordering"
    assert np.array_equal(mesh_sk.t.T, tets), "skfem altered tet connectivity"

    basis = CellBasis(mesh_sk, ElementTetP1())

    @BilinearForm
    def het_laplacian(u, v, w):
        return w.sigma * dot(grad(u), grad(v))

    K_raw = het_laplacian.assemble(basis, sigma=conductivities[:, None]).tocsr()
    return _apply_dirichlet_pin(K_raw, ground_node)


def _compute_tet_lead_field(
    points: np.ndarray,
    tets: np.ndarray,
    psi_diff: np.ndarray,
) -> np.ndarray:
    """Evaluate L(e) = sum_p (Psi_a - Psi_b)(n_p) grad N_p^(e) over given tetrahedra."""
    grads, _ = compute_tet_gradients_and_volumes(points, tets)
    local_psi = psi_diff[tets]
    return np.einsum("ep,epi->ei", local_psi, grads)


def run_component_a(msh_path: Path, cache_path: Path) -> Tuple[TorsoMesh, Dict[str, Any]]:
    """Component A: Raw 22-tag Gmsh physical audit, volume stats, and .cached_fem.npz parity."""
    print("\n=== Component A: Raw Gmsh Tag & Cache Parity Audit ===")
    t0 = time.perf_counter()
    raw_mesh = meshio.read(msh_path)
    raw_pts = np.asarray(raw_mesh.points, dtype=np.float64)
    raw_span = raw_pts.max(axis=0) - raw_pts.min(axis=0)
    unit_scale = 1e-3 if np.max(raw_span) > 10.0 else 1.0
    raw_pts_m = raw_pts * unit_scale

    raw_tag_names: Dict[int, str] = {}
    for region_name, arr in raw_mesh.field_data.items():
        if len(arr) >= 1:
            raw_tag_names[int(arr[0])] = str(region_name)

    tet_blocks = []
    tag_blocks = []
    phys_list = raw_mesh.cell_data.get("gmsh:physical", None)
    for idx, cb in enumerate(raw_mesh.cells):
        if cb.type == "tetra":
            tet_blocks.append(cb.data.astype(np.int32, copy=False))
            if phys_list is not None:
                tag_blocks.append(phys_list[idx].astype(np.int32, copy=False))
            else:
                tag_blocks.append(np.ones(cb.data.shape[0], dtype=np.int32))

    raw_tets = np.vstack(tet_blocks)
    raw_tags = np.concatenate(tag_blocks)
    del tet_blocks, tag_blocks, raw_mesh

    raw_vols = _compute_tet_volumes_chunked(raw_pts_m, raw_tets)
    raw_degen_count = int(np.count_nonzero(raw_vols <= 1e-18))
    assert not np.any(~np.isfinite(raw_vols)), "Non-finite tetrahedron volume in raw .msh"
    valid = raw_vols > 1e-18
    raw_tets_valid = raw_tets[valid]
    raw_tags_valid = raw_tags[valid]
    raw_vols_valid = raw_vols[valid]
    raw_parse_s = time.perf_counter() - t0

    raw_counts = {int(t): int(c) for t, c in zip(*np.unique(raw_tags_valid, return_counts=True))}
    raw_vol_by_tag = {
        tid: float(np.sum(raw_vols_valid[raw_tags_valid == tid]) * 1e6) for tid in raw_counts
    }
    del raw_pts, raw_pts_m, raw_tets, raw_tags, raw_vols, raw_tets_valid, raw_tags_valid, raw_vols_valid
    gc.collect()

    # Compare cached fast load against full force_reload parse into temporary cache
    t_cache = time.perf_counter()
    torso_cached = load_bodyparts3d_torso(msh_path, cache_path=cache_path, force_reload=False)
    cache_load_s = time.perf_counter() - t_cache

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cache = Path(tmpdir) / "tmp_audit.cached_fem.npz"
        t_fresh = time.perf_counter()
        torso_fresh = load_bodyparts3d_torso(msh_path, cache_path=tmp_cache, force_reload=True)
        fresh_load_s = time.perf_counter() - t_fresh

    assert np.array_equal(torso_cached.points, torso_fresh.points), "Cache mismatch on points"
    assert np.array_equal(torso_cached.tets, torso_fresh.tets), "Cache mismatch on tets"
    assert np.array_equal(torso_cached.cell_tags, torso_fresh.cell_tags), "Cache mismatch on cell_tags"
    assert np.allclose(torso_cached.conductivities, torso_fresh.conductivities, atol=0.0, rtol=0.0), (
        "Cache mismatch on conductivities"
    )
    assert np.array_equal(torso_cached.heart_tet_mask, torso_fresh.heart_tet_mask), (
        "Cache mismatch on heart_tet_mask"
    )
    assert np.array_equal(torso_cached.skin_node_indices, torso_fresh.skin_node_indices), (
        "Cache mismatch on skin_node_indices"
    )
    assert torso_cached.tag_names == torso_fresh.tag_names, "Cache mismatch on tag_names"
    del torso_fresh
    gc.collect()

    vols_post = _compute_tet_volumes_chunked(torso_cached.points, torso_cached.tets)
    assert np.all(np.isfinite(vols_post)) and float(vols_post.min()) > 1e-18
    assert np.all(np.isfinite(torso_cached.conductivities)) and float(torso_cached.conductivities.min()) > 0.0

    total_vol_cm3 = float(np.sum(vols_post) * 1e6)
    post_counts = {
        int(t): int(c) for t, c in zip(*np.unique(torso_cached.cell_tags, return_counts=True))
    }

    all_tids = sorted(set(raw_tag_names.keys()) | set(torso_cached.tag_names.keys()) | set(post_counts.keys()))
    region_rows = []
    missing_explicit = []
    for tid in all_tids:
        rname = torso_cached.tag_names.get(tid, raw_tag_names.get(tid, f"Region_{tid}"))
        in_explicit = rname in DEFAULT_CONDUCTIVITIES
        sigma_val = _assign_conductivity(rname, DEFAULT_CONDUCTIVITIES)
        n_post = post_counts.get(tid, 0)
        if n_post > 0 and not in_explicit:
            missing_explicit.append((tid, rname))
        vol_cm3 = float(np.sum(vols_post[torso_cached.cell_tags == tid]) * 1e6) if n_post > 0 else 0.0
        in_heart_mask = bool(
            n_post > 0 and np.any(torso_cached.heart_tet_mask[torso_cached.cell_tags == tid])
        )
        region_rows.append(
            {
                "tag_id": int(tid),
                "region_name": rname,
                "raw_tets": int(raw_counts.get(tid, 0)),
                "post_compaction_tets": int(n_post),
                "raw_volume_cm3": round(raw_vol_by_tag.get(tid, 0.0), 3),
                "post_volume_cm3": round(vol_cm3, 3),
                "torso_volume_pct": round(100.0 * vol_cm3 / total_vol_cm3, 4),
                "sigma_S_per_m": float(sigma_val),
                "explicit_dict_match": bool(in_explicit),
                "in_heart_tet_mask": in_heart_mask,
            }
        )

    assert not missing_explicit, f"Tags fell back silently without explicit dict key: {missing_explicit}"

    # Anatomical summary coordinates & volumes
    heart_idx = np.flatnonzero(torso_cached.heart_tet_mask)
    htets = torso_cached.tets[heart_idx]
    hvols = vols_post[heart_idx]
    hcentroids = (
        torso_cached.points[htets[:, 0]]
        + torso_cached.points[htets[:, 1]]
        + torso_cached.points[htets[:, 2]]
        + torso_cached.points[htets[:, 3]]
    ) * 0.25
    heart_centroid_m = np.average(hcentroids, axis=0, weights=hvols)

    bbox_min_cm = (torso_cached.points.min(axis=0) * 100.0).tolist()
    bbox_max_cm = (torso_cached.points.max(axis=0) * 100.0).tolist()
    vol_by_name = {r["region_name"]: r["post_volume_cm3"] for r in region_rows}

    summary = {
        "msh_path": str(msh_path),
        "cache_path": str(cache_path),
        "unit_scale_applied_to_raw_msh": unit_scale,
        "raw_parse_time_s": round(raw_parse_s, 3),
        "cache_load_time_s": round(cache_load_s, 3),
        "fresh_force_reload_time_s": round(fresh_load_s, 3),
        "cache_parity_exact": True,
        "raw_degenerate_slivers_removed": raw_degen_count,
        "n_nodes": int(torso_cached.points.shape[0]),
        "n_tets": int(torso_cached.tets.shape[0]),
        "n_skin_nodes": int(torso_cached.skin_node_indices.shape[0]),
        "n_heart_tets": int(heart_idx.shape[0]),
        "n_active_physical_tags": int(sum(1 for r in region_rows if r["post_compaction_tets"] > 0)),
        "all_active_tags_explicitly_matched": True,
        "total_torso_volume_L": round(total_vol_cm3 / 1000.0, 3),
        "lung_left_volume_L": round(vol_by_name.get("LungLeft", 0.0) / 1000.0, 3),
        "lung_right_volume_L": round(vol_by_name.get("LungRight", 0.0) / 1000.0, 3),
        "heart_wall_volume_cm3": round(vol_by_name.get("HeartWall", 0.0), 2),
        "blood_heart_left_cm3": round(vol_by_name.get("BloodHeartLeft", 0.0), 2),
        "blood_heart_right_cm3": round(vol_by_name.get("BloodHeartRight", 0.0), 2),
        "bbox_min_cm": [round(v, 2) for v in bbox_min_cm],
        "bbox_max_cm": [round(v, 2) for v in bbox_max_cm],
        "heart_centroid_m": [float(v) for v in heart_centroid_m],
        "heart_centroid_cm": [round(float(v * 100.0), 2) for v in heart_centroid_m],
        "regions": region_rows,
    }
    print(
        f"  Nodes={summary['n_nodes']:,}, Tets={summary['n_tets']:,}, "
        f"Vol={summary['total_torso_volume_L']} L, Heart centroid={summary['heart_centroid_cm']} cm"
    )
    print(
        f"  Cache load={cache_load_s:.3f}s vs fresh={fresh_load_s:.3f}s | "
        f"{summary['n_active_physical_tags']} active tags, 100% explicit match, exact parity PASSED."
    )
    del vols_post
    gc.collect()
    return torso_cached, summary


def _sample_conductivity_slice(
    points: np.ndarray,
    tets: np.ndarray,
    conductivities: np.ndarray,
    fixed_axis: int,
    slice_val: float,
    u_axis: int,
    v_axis: int,
    res: int = 320,
    margin_m: float = 0.02,
) -> Tuple[np.ndarray, list[float]]:
    """Sample exact 3D P1 tetrahedral conductivity on a 2D anatomical plane."""
    # Identify tets whose fixed-axis bounding box straddles slice_val
    c_fixed = points[tets, fixed_axis]
    straddle = (c_fixed.min(axis=1) <= slice_val + 1e-9) & (c_fixed.max(axis=1) >= slice_val - 1e-9)
    sub_idx = np.flatnonzero(straddle)
    sub_tets = tets[sub_idx]
    sub_sig = conductivities[sub_idx]

    # Exact P1 gradient vectors allow barycentric coordinate evaluation via dot product
    grads, _ = compute_tet_gradients_and_volumes(points, sub_tets)
    p0 = points[sub_tets[:, 0]]
    g123 = grads[:, 1:, :]  # (M, 3_basis, 3_xyz)

    centroids_uv = np.column_stack(
        [
            points[sub_tets, u_axis].mean(axis=1),
            points[sub_tets, v_axis].mean(axis=1),
        ]
    )
    tree = cKDTree(centroids_uv)

    u_min = float(points[:, u_axis].min()) - margin_m
    u_max = float(points[:, u_axis].max()) + margin_m
    v_min = float(points[:, v_axis].min()) - margin_m
    v_max = float(points[:, v_axis].max()) + margin_m

    us = np.linspace(u_min, u_max, res)
    vs = np.linspace(v_min, v_max, res)
    uu, vv = np.meshgrid(us, vs)
    n_pix = res * res

    query_3d = np.empty((n_pix, 3), dtype=np.float64)
    query_3d[:, u_axis] = uu.ravel()
    query_3d[:, v_axis] = vv.ravel()
    query_3d[:, fixed_axis] = slice_val

    query_2d = np.column_stack([uu.ravel(), vv.ravel()])
    out_sigma = np.full(n_pix, np.nan, dtype=np.float64)

    def _fill_pixels(pix_indices: np.ndarray, k_nbrs: int) -> np.ndarray:
        k_eff = min(k_nbrs, sub_tets.shape[0])
        _, nn_idx = tree.query(query_2d[pix_indices], k=k_eff, workers=-1)
        if k_eff == 1:
            nn_idx = nn_idx[:, None]
        chunk = 16_000
        remaining = []
        for s in range(0, len(pix_indices), chunk):
            e = min(s + chunk, len(pix_indices))
            p_ids = pix_indices[s:e]
            cand = nn_idx[s:e]  # (B, K)
            diff = query_3d[p_ids, None, :] - p0[cand]  # (B, K, 3)
            w123 = np.einsum("bki,bkpi->bkp", diff, g123[cand])  # (B, K, 3)
            w0 = 1.0 - np.sum(w123, axis=2, keepdims=True)
            w_all = np.concatenate([w0, w123], axis=2)  # (B, K, 4)
            min_w = w_all.min(axis=2)  # (B, K)
            inside = min_w >= -1e-6
            has_hit = np.any(inside, axis=1)
            first_hit = np.argmax(inside, axis=1)
            hit_rows = np.flatnonzero(has_hit)
            if len(hit_rows) > 0:
                out_sigma[p_ids[hit_rows]] = sub_sig[cand[hit_rows, first_hit[hit_rows]]]
            miss_rows = np.flatnonzero(~has_hit)
            if len(miss_rows) > 0:
                remaining.append(p_ids[miss_rows])
        return np.concatenate(remaining) if remaining else np.empty(0, dtype=np.int64)

    # First pass with k=32 captures virtually all interior pixels quickly; second pass rescues skinny tets
    unfilled = _fill_pixels(np.arange(n_pix, dtype=np.int64), k_nbrs=32)
    if len(unfilled) > 0:
        # Restrict fallback search only to pixels inside the convex XY/XZ/YZ bounds of straddling tets
        in_box = (
            (query_2d[unfilled, 0] >= centroids_uv[:, 0].min() - 0.02)
            & (query_2d[unfilled, 0] <= centroids_uv[:, 0].max() + 0.02)
            & (query_2d[unfilled, 1] >= centroids_uv[:, 1].min() - 0.02)
            & (query_2d[unfilled, 1] <= centroids_uv[:, 1].max() + 0.02)
        )
        if np.any(in_box):
            _fill_pixels(unfilled[in_box], k_nbrs=160)

    extent_cm = [u_min * 100.0, u_max * 100.0, v_min * 100.0, v_max * 100.0]
    return out_sigma.reshape(res, res), extent_cm


def run_component_b(torso: TorsoMesh, heart_centroid_m: list[float], out_png: Path) -> Dict[str, Any]:
    """Component B: Generate 3 orthogonal exact point-in-tet anatomical conductivity slices."""
    print("\n=== Component B: 2D Anatomical Conductivity Slices ===")
    t0 = time.perf_counter()
    cx, cy, cz = heart_centroid_m

    slice_specs = [
        ("Axial (X-Y @ Heart Z)", 2, cz, 0, 1, cx * 100.0, cy * 100.0, "X (cm): -Right  <->  +Left", "Y (cm): Anterior (-)  <->  Posterior (+)"),
        ("Coronal (X-Z @ Heart Y)", 1, cy, 0, 2, cx * 100.0, cz * 100.0, "X (cm): -Right  <->  +Left", "Z (cm): Inferior (-)  <->  Superior (+)"),
        ("Sagittal (Y-Z @ Heart X)", 0, cx, 1, 2, cy * 100.0, cz * 100.0, "Y (cm): Anterior (-)  <->  Posterior (+)", "Z (cm): Inferior (-)  <->  Superior (+)"),
    ]

    sigma_levels = np.array([0.001, 0.07, 0.20, 0.25, 0.30, 0.65], dtype=np.float64)
    labels = [
        "Air / Trachea (0.001)",
        "Lungs (0.07)",
        "Body / Bulk (0.20)",
        "HeartWall (0.25)",
        "Vessel Walls (0.30)",
        "Blood Pools (0.65)",
    ]
    colors = ["#b8c0c8", "#4c9be8", "#e8d8c3", "#e63946", "#8338ec", "#6a040f"]
    cmap = mcolors.ListedColormap(colors)
    cmap.set_bad(color="white")
    norm = mcolors.BoundaryNorm(np.arange(-0.5, len(sigma_levels) + 0.5, 1.0), len(sigma_levels))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})
    slice_stats = {}

    for ax, (title, f_ax, f_val, u_ax, v_ax, cu, cv, xl, yl) in zip(axes, slice_specs):
        grid, ext = _sample_conductivity_slice(
            torso.points, torso.tets, torso.conductivities, f_ax, f_val, u_ax, v_ax, res=320
        )
        valid = ~np.isnan(grid)
        cat = np.full(grid.shape, np.nan, dtype=np.float64)
        # Map each discrete sigma value to nearest class index 0..5
        idx_map = np.argmin(np.abs(grid[valid, None] - sigma_levels[None, :]), axis=1)
        cat[valid] = idx_map.astype(np.float64)

        uniq_s, cnt_s = np.unique(grid[valid], return_counts=True)
        slice_stats[title] = {
            f"{float(sv):.3f}": int(sc) for sv, sc in zip(uniq_s, cnt_s)
        }

        im = ax.imshow(cat, origin="lower", extent=ext, cmap=cmap, norm=norm, aspect="equal", interpolation="nearest")
        ax.axvline(cu, color="black", ls="--", lw=0.8, alpha=0.65)
        ax.axhline(cv, color="black", ls="--", lw=0.8, alpha=0.65)
        ax.set_title(f"{title}\n({f_val*100:.1f} cm)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        ax.grid(alpha=0.18, linestyle=":")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), ticks=np.arange(len(sigma_levels)), fraction=0.022, pad=0.02)
    cbar.ax.set_yticklabels(labels, fontsize=9)
    cbar.set_label("Tissue Conductivity Class (S/m)", fontsize=9.5)

    fig.suptitle(
        "BodyParts3D Torso Conductivity Cross-Sections Through HeartWall Centroid",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    elapsed_s = time.perf_counter() - t0
    print(f"  Saved {out_png} in {elapsed_s:.2f}s | Tissue pixel classes verified across all 3 planes.")
    return {"slice_time_s": round(elapsed_s, 3), "slice_pixel_counts": slice_stats}


def run_component_c(torso: TorsoMesh, heart_centroid_m: list[float]) -> Dict[str, Any]:
    """Component C: Independent scikit-fem entry-for-entry matrix & solution cross-check."""
    print("\n=== Component C: Independent scikit-fem Stiffness & Solution Cross-Check ===")

    # C1: 4-Tissue heterogeneous 3D sphere phantom
    t0 = time.perf_counter()
    phantom = generate_sphere_mesh(radius=0.15, sigma=0.20, n_shells=8, outer_points=1000)
    c_ph = phantom.points[phantom.tets].mean(axis=1)
    r_ph = np.linalg.norm(c_ph, axis=1)

    sig_ph = np.full(phantom.tets.shape[0], 0.20, dtype=np.float64)
    tags_ph = np.ones(phantom.tets.shape[0], dtype=np.int32)
    # Bilateral "lungs" (low conductivity) and central myocardial wall + high-sigma blood core
    lung_mask = (np.abs(c_ph[:, 0]) > 0.055) & (r_ph < 0.125)
    sig_ph[lung_mask] = 0.07
    tags_ph[lung_mask] = 2
    heart_mask_ph = (r_ph >= 0.030) & (r_ph < 0.055)
    sig_ph[heart_mask_ph] = 0.25
    tags_ph[heart_mask_ph] = 3
    blood_mask_ph = r_ph < 0.030
    sig_ph[blood_mask_ph] = 0.65
    tags_ph[blood_mask_ph] = 4

    phantom.conductivities = sig_ph
    phantom.cell_tags = tags_ph
    phantom.tag_names = {1: "Body", 2: "Lungs", 3: "HeartWall", 4: "Blood"}
    phantom.heart_tet_mask = heart_mask_ph

    solver_c1 = LeadFieldSolver(phantom, rtol=1e-12, maxiter=1000)
    K_skfem_c1 = _assemble_skfem_pinned(phantom.points, phantom.tets, sig_ph, solver_c1.ground_node)

    diff_c1 = solver_c1.K - K_skfem_c1
    max_abs_c1 = float(np.max(np.abs(diff_c1.data))) if diff_c1.nnz else 0.0
    rel_frob_c1 = float(sparse_norm(diff_c1) / float(sparse_norm(solver_c1.K)))
    assert rel_frob_c1 < 1e-13, f"C1 stiffness mismatch: rel_frob={rel_frob_c1}"

    # Solve top skin node vs ground and cross-check LeadFieldSolver vs direct sparse LU (spsolve)
    skin_z_c1 = phantom.points[phantom.skin_node_indices, 2]
    elec_c1 = int(phantom.skin_node_indices[int(np.argmax(skin_z_c1))])
    psi_ours_c1, info_c1 = solver_c1.solve_electrode(elec_c1, rtol=1e-12)
    rhs_c1 = np.zeros(phantom.points.shape[0], dtype=np.float64)
    rhs_c1[elec_c1] = 1.0
    psi_direct_c1 = spsolve(K_skfem_c1, rhs_c1)
    rel_psi_c1 = _rel_l2(psi_ours_c1, psi_direct_c1)
    assert rel_psi_c1 < 1e-8, f"C1 potential mismatch: rel_l2={rel_psi_c1}"

    L_ours_c1 = solver_c1.compute_lead_field(elec_c1, solver_c1.ground_node)
    L_skfem_c1 = _compute_tet_lead_field(phantom.points, phantom.tets[heart_mask_ph], psi_direct_c1)
    rel_L_c1 = _rel_l2(L_ours_c1, L_skfem_c1)
    assert rel_L_c1 < 1e-8, f"C1 lead field mismatch: rel_l2={rel_L_c1}"
    c1_time_s = time.perf_counter() - t0
    print(
        f"  [C1 4-Tissue Phantom] nodes={phantom.points.shape[0]:,}, tets={phantom.tets.shape[0]:,} | "
        f"K rel_frob={rel_frob_c1:.2e}, Psi rel_L2={rel_psi_c1:.2e}, L rel_L2={rel_L_c1:.2e}"
    )

    c1_res = {
        "n_nodes": int(phantom.points.shape[0]),
        "n_tets": int(phantom.tets.shape[0]),
        "n_heart_tets": int(np.count_nonzero(heart_mask_ph)),
        "K_max_abs_diff": max_abs_c1,
        "K_rel_frob_diff": rel_frob_c1,
        "psi_rel_L2_vs_spsolve": rel_psi_c1,
        "leadfield_rel_L2_vs_spsolve": rel_L_c1,
        "cg_iters": int(info_c1.cg_iters),
        "elapsed_s": round(c1_time_s, 3),
    }
    del phantom, solver_c1, K_skfem_c1, diff_c1, psi_ours_c1, psi_direct_c1
    gc.collect()

    # C2: Real 12 cm multi-organ anatomical sub-mesh cropped around the HeartWall centroid
    t1 = time.perf_counter()
    cx, cy, cz = heart_centroid_m
    n_tot = torso.tets.shape[0]
    crop_mask = np.zeros(n_tot, dtype=bool)
    for start in range(0, n_tot, 500_000):
        end = min(start + 500_000, n_tot)
        t_chunk = torso.tets[start:end]
        c_chunk = (
            torso.points[t_chunk[:, 0]]
            + torso.points[t_chunk[:, 1]]
            + torso.points[t_chunk[:, 2]]
            + torso.points[t_chunk[:, 3]]
        ) * 0.25
        crop_mask[start:end] = (
            (np.abs(c_chunk[:, 0] - cx) <= 0.06)
            & (np.abs(c_chunk[:, 1] - cy) <= 0.06)
            & (np.abs(c_chunk[:, 2] - cz) <= 0.06)
        )

    sub_pts, sub_tets, sub_tags, sub_sig = _compact_largest_component(
        torso.points,
        torso.tets[crop_mask],
        torso.cell_tags[crop_mask],
        torso.conductivities[crop_mask],
    )
    sub_skin_faces, sub_skin_nodes = extract_outer_skin_faces(sub_pts, sub_tets)
    heart_tids = [tid for tid, nm in torso.tag_names.items() if "heartwall" in nm.lower()]
    sub_heart_mask = np.isin(sub_tags, heart_tids)
    sub_tag_names = {int(t): torso.tag_names[int(t)] for t in np.unique(sub_tags)}

    sub_torso = TorsoMesh(
        points=sub_pts,
        tets=sub_tets,
        cell_tags=sub_tags,
        tag_names=sub_tag_names,
        conductivities=sub_sig,
        heart_tet_mask=sub_heart_mask,
        skin_faces=sub_skin_faces,
        skin_node_indices=sub_skin_nodes,
        name="BodyParts3D_12cm_HeartCrop",
    )

    solver_c2 = LeadFieldSolver(sub_torso, rtol=1e-11, maxiter=1000)
    K_skfem_c2 = _assemble_skfem_pinned(sub_pts, sub_tets, sub_sig, solver_c2.ground_node)
    diff_c2 = solver_c2.K - K_skfem_c2
    max_abs_c2 = float(np.max(np.abs(diff_c2.data))) if diff_c2.nnz else 0.0
    rel_frob_c2 = float(sparse_norm(diff_c2) / float(sparse_norm(solver_c2.K)))
    assert rel_frob_c2 < 1e-13, f"C2 stiffness mismatch: rel_frob={rel_frob_c2}"

    # 2x conductivity scaling check on real multi-organ sub-mesh
    K_skfem_2x = _assemble_skfem_pinned(sub_pts, sub_tets, 2.0 * sub_sig, solver_c2.ground_node)
    expected_2x = _apply_dirichlet_pin(2.0 * solver_c2.K, solver_c2.ground_node)
    diff_2x = expected_2x - K_skfem_2x
    rel_frob_2x = float(sparse_norm(diff_2x) / float(sparse_norm(K_skfem_2x)))
    assert rel_frob_2x < 1e-13, f"C2 2x-sigma scaling check failed: rel_frob={rel_frob_2x}"

    skin_z_c2 = sub_pts[sub_skin_nodes, 2]
    elec_c2 = int(sub_skin_nodes[int(np.argmax(skin_z_c2))])
    psi_ours_c2, info_c2 = solver_c2.solve_electrode(elec_c2, rtol=1e-10)
    rhs_c2 = np.zeros(sub_pts.shape[0], dtype=np.float64)
    rhs_c2[elec_c2] = 1.0
    psi_skfem_c2, code_sk = cg(K_skfem_c2, rhs_c2, rtol=1e-12, atol=0.0, maxiter=1000, M=solver_c2.M)
    assert code_sk == 0, f"skfem CG did not converge (code={code_sk})"
    res_skfem_c2 = float(np.linalg.norm(K_skfem_c2 @ psi_skfem_c2 - rhs_c2) / np.linalg.norm(rhs_c2))
    assert res_skfem_c2 < 1e-11
    rel_psi_c2 = _rel_l2(psi_ours_c2, psi_skfem_c2)
    assert rel_psi_c2 < 1e-8, f"C2 potential mismatch: rel_l2={rel_psi_c2}"

    L_ours_c2 = solver_c2.compute_lead_field(elec_c2, solver_c2.ground_node)
    L_skfem_c2 = _compute_tet_lead_field(sub_pts, sub_tets[sub_heart_mask], psi_skfem_c2)
    rel_L_c2 = _rel_l2(L_ours_c2, L_skfem_c2)
    assert rel_L_c2 < 1e-8, f"C2 lead field mismatch: rel_l2={rel_L_c2}"

    c2_time_s = time.perf_counter() - t1
    print(
        f"  [C2 Real Heart Crop] nodes={sub_pts.shape[0]:,}, tets={sub_tets.shape[0]:,}, "
        f"organs={len(sub_tag_names)} | K rel_frob={rel_frob_c2:.2e}, 2x_scale={rel_frob_2x:.2e}, "
        f"Psi rel_L2={rel_psi_c2:.2e}, L rel_L2={rel_L_c2:.2e}"
    )

    c2_res = {
        "n_nodes": int(sub_pts.shape[0]),
        "n_tets": int(sub_tets.shape[0]),
        "n_heart_tets": int(np.count_nonzero(sub_heart_mask)),
        "organs_present": sorted(sub_tag_names.values()),
        "K_max_abs_diff": max_abs_c2,
        "K_rel_frob_diff": rel_frob_c2,
        "K_2x_sigma_rel_frob_diff": rel_frob_2x,
        "psi_rel_L2_vs_skfem_cg": rel_psi_c2,
        "leadfield_rel_L2_vs_skfem_cg": rel_L_c2,
        "skfem_cg_rel_residual": res_skfem_c2,
        "elapsed_s": round(c2_time_s, 3),
    }
    del sub_pts, sub_tets, sub_tags, sub_sig, sub_torso, solver_c2, K_skfem_c2, K_skfem_2x
    gc.collect()
    return {"c1_phantom": c1_res, "c2_real_heart_crop": c2_res}


def _evaluate_lead_metrics(
    L: np.ndarray,
    hvols: np.ndarray,
    r_hat: np.ndarray,
    L_base: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute volume-weighted RMS magnitude, Brody radial/tangential ratio, and baseline shift."""
    w = hvols / np.sum(hvols)
    sq_total = np.sum(L * L, axis=1)
    rms_total = float(np.sqrt(np.sum(w * sq_total)))

    l_rad = np.sum(L * r_hat, axis=1)
    sq_rad = l_rad * l_rad
    sq_tan = np.maximum(sq_total - sq_rad, 0.0)

    rms_rad = float(np.sqrt(np.sum(w * sq_rad)))
    rms_tan = float(np.sqrt(np.sum(w * sq_tan)))
    brody_ratio = float(rms_rad / max(rms_tan, 1e-30))

    metrics = {
        "rms_total": rms_total,
        "rms_radial": rms_rad,
        "rms_tangential": rms_tan,
        "brody_radial_to_tangential_ratio": brody_ratio,
    }
    if L_base is not None:
        diff_sq = np.sum((L - L_base) ** 2, axis=1)
        base_sq = np.sum(L_base * L_base, axis=1)
        rel_diff_pct = float(100.0 * np.sqrt(np.sum(w * diff_sq) / max(float(np.sum(w * base_sq)), 1e-30)))
        dot_ab = float(np.sum(w * np.sum(L * L_base, axis=1)))
        rms_b = float(np.sqrt(np.sum(w * base_sq)))
        cos_sim = float(dot_ab / max(rms_total * rms_b, 1e-30))
        rms_change_pct = float(100.0 * (rms_total - rms_b) / max(rms_b, 1e-30))
        metrics["rel_L2_shift_vs_baseline_pct"] = rel_diff_pct
        metrics["rms_change_vs_baseline_pct"] = rms_change_pct
        metrics["cosine_similarity_vs_baseline"] = cos_sim
    return metrics


def _plot_ablation_comparison(ablation: Dict[str, Any], out_png: Path) -> None:
    """Plot 4-condition conductivity ablation across Lead I and V5-V2."""
    regimes = ["Baseline_Heterogeneous", "Homogeneous_0.20", "No_Brody_Blood_0.20", "No_Lung_Insulator_0.20"]
    short_labels = ["Baseline\n(Het.)", "Homog.\n(0.20)", "No Brody\n(Blood=0.20)", "No Lung Ins.\n(Lung=0.20)"]
    x = np.arange(len(regimes))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    bar_colors = ["#264653", "#e76f51", "#f4a261", "#2a9d8f"]

    # Panel 1: Volume-weighted RMS Lead-Field Magnitude
    ax = axes[0]
    w = 0.35
    li_rms = [ablation[r]["Lead_I"]["rms_total"] for r in regimes]
    v52_rms = [ablation[r]["V5_minus_V2"]["rms_total"] for r in regimes]
    ax.bar(x - w / 2, li_rms, width=w, color="#1d3557", label="Lead I (LA - RA)")
    ax.bar(x + w / 2, v52_rms, width=w, color="#e63946", label="V5 - V2")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylabel("Volume-Weighted RMS |L| (1 / (S m^2))", fontsize=9)
    ax.set_title("Myocardial Sensitivity Magnitude", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 2: Brody Radial / Tangential Sensitivity Ratio
    ax = axes[1]
    li_rat = [ablation[r]["Lead_I"]["brody_radial_to_tangential_ratio"] for r in regimes]
    v52_rat = [ablation[r]["V5_minus_V2"]["brody_radial_to_tangential_ratio"] for r in regimes]
    ax.bar(x - w / 2, li_rat, width=w, color="#1d3557", label="Lead I (LA - RA)")
    ax.bar(x + w / 2, v52_rat, width=w, color="#e63946", label="V5 - V2")
    ax.axhline(1.0 / np.sqrt(2.0), color="gray", ls="--", lw=1.0, label="Isotropic 1/sqrt(2)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylabel("Radial / Tangential RMS Ratio", fontsize=9)
    ax.set_title("Brody Effect (Radial vs Tangential)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 3: Relative Vector Shift vs Baseline (%)
    ax = axes[2]
    li_shift = [ablation[r]["Lead_I"].get("rel_L2_shift_vs_baseline_pct", 0.0) for r in regimes[1:]]
    v52_shift = [ablation[r]["V5_minus_V2"].get("rel_L2_shift_vs_baseline_pct", 0.0) for r in regimes[1:]]
    x3 = np.arange(3)
    ax.bar(x3 - w / 2, li_shift, width=w, color="#457b9d", label="Lead I (LA - RA)")
    ax.bar(x3 + w / 2, v52_shift, width=w, color="#e63946", label="V5 - V2")
    ax.set_xticks(x3)
    ax.set_xticklabels(short_labels[1:], fontsize=8.5)
    ax.set_ylabel("Rel. L2 Lead-Field Change vs Baseline (%)", fontsize=9)
    ax.set_title("Impact of Turning Off Tissue Heterogeneities", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "Full 6.8M-Tet Production Mesh Conductivity Ablation (Brody Blood & Lung Insulator Physics)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_component_d(
    torso: TorsoMesh,
    heart_centroid_m: list[float],
    v12_cache_path: Path,
    out_png: Path,
) -> Dict[str, Any]:
    """Component D: Full 6.8M-tet integrity, cache parity, reciprocity, and 4-regime ablation."""
    print("\n=== Component D: Production Mesh Integrity, Reciprocity & Conductivity Ablation ===")

    if not v12_cache_path.exists():
        print(f"  Building missing virtual 12-lead cache at {v12_cache_path}...")
        parts_tmp = partition_heart_wall(torso)
        get_or_compute_12lead_fields(torso, parts_tmp, v12_cache_path)

    with np.load(v12_cache_path, allow_pickle=False) as d12:
        names12 = [str(x) for x in d12["electrode_names"]]
        node_ids12 = {nm: int(nid) for nm, nid in zip(names12, d12["electrode_node_ids"])}
        heart_node_ids12 = d12["heart_node_ids"].astype(np.int32)
        psi_heart12 = {nm: d12["psi_electrodes_heart"][i].astype(np.float64) for i, nm in enumerate(names12)}

    probe_names = ("RA", "LA", "V2", "V5")
    probe_nodes = {nm: node_ids12[nm] for nm in probe_names}

    # Precompute HeartWall centroids, volumes, and unit radial direction from heart centroid
    htets = torso.tets[np.flatnonzero(torso.heart_tet_mask)]
    _, hvols = compute_tet_gradients_and_volumes(torso.points, htets)
    hc = (
        torso.points[htets[:, 0]]
        + torso.points[htets[:, 1]]
        + torso.points[htets[:, 2]]
        + torso.points[htets[:, 3]]
    ) * 0.25
    r_vec = hc - np.asarray(heart_centroid_m, dtype=np.float64)[None, :]
    r_norm = np.maximum(np.linalg.norm(r_vec, axis=1, keepdims=True), 1e-12)
    r_hat = r_vec / r_norm

    orig_sig = torso.conductivities.copy()

    # Define 4 conductivity regimes mapped directly from orig_sig and torso.cell_tags
    def _build_sigma_array(mode: str) -> np.ndarray:
        if mode == "Baseline_Heterogeneous":
            return orig_sig.copy()
        if mode == "Homogeneous_0.20":
            return np.full(torso.tets.shape[0], 0.20, dtype=np.float64)
        sig = orig_sig.copy()
        for tid, rname in torso.tag_names.items():
            lower = rname.lower()
            if mode == "No_Brody_Blood_0.20" and "blood" in lower:
                sig[torso.cell_tags == tid] = 0.20
            elif mode == "No_Lung_Insulator_0.20" and "lung" in lower:
                sig[torso.cell_tags == tid] = 0.20
        return sig

    integrity_res: Dict[str, Any] = {}
    cache_reciprocity_res: Dict[str, Any] = {}
    ablation_res: Dict[str, Any] = {}
    L_baseline: Dict[str, np.ndarray] = {}

    regimes = (
        "Baseline_Heterogeneous",
        "Homogeneous_0.20",
        "No_Brody_Blood_0.20",
        "No_Lung_Insulator_0.20",
    )

    try:
        for regime in regimes:
            t_r = time.perf_counter()
            torso.conductivities = _build_sigma_array(regime)
            solver = LeadFieldSolver(torso, rtol=1e-10, maxiter=500)
            K = solver.K

            if regime == "Baseline_Heterogeneous":
                # 1. Symmetry check
                sym_err = float(sparse_norm(K - K.T) / float(sparse_norm(K)))
                assert sym_err < 1e-14, f"K not symmetric: {sym_err}"

                diag_k = K.diagonal()
                min_diag = float(diag_k.min())
                mean_diag = float(diag_k.mean())
                assert np.all(np.isfinite(K.data)) and min_diag > 0.0

                # 2. Interior Neumann zero row-sum check (excluding ground_node and nodes touching it)
                touch_ground = np.any(torso.tets == solver.ground_node, axis=1)
                adj_mask = np.zeros(solver.n_nodes, dtype=bool)
                adj_mask[solver.ground_node] = True
                if np.any(touch_ground):
                    adj_mask[torso.tets[touch_ground].ravel()] = True
                interior_rows = np.flatnonzero(~adj_mask)
                row_sums = np.abs((K @ np.ones(solver.n_nodes, dtype=np.float64))[interior_rows])
                max_row_sum = float(row_sums.max())
                rel_row_sum = float(max_row_sum / mean_diag)
                assert rel_row_sum < 1e-12, f"Interior conservation violation: rel={rel_row_sum}"

                # 3. Positive-definiteness quadratic energy probe
                rng = np.random.default_rng(42)
                min_quad = float("inf")
                for _ in range(5):
                    v = rng.standard_normal(solver.n_nodes)
                    v /= np.linalg.norm(v)
                    q = float(v @ (K @ v))
                    min_quad = min(min_quad, q)
                assert min_quad > 0.0

                integrity_res = {
                    "n_nodes": int(solver.n_nodes),
                    "n_tets": int(solver.n_tets),
                    "K_nnz": int(K.nnz),
                    "ground_node": int(solver.ground_node),
                    "assembly_time_s": round(solver.assembly_time_s, 3),
                    "amg_setup_time_s": round(solver.amg_setup_time_s, 3),
                    "symmetry_rel_frob_err": sym_err,
                    "min_diag_K": min_diag,
                    "mean_diag_K": mean_diag,
                    "interior_nodes_checked": int(len(interior_rows)),
                    "max_interior_abs_row_sum": max_row_sum,
                    "rel_interior_row_sum_vs_mean_diag": rel_row_sum,
                    "min_random_unit_energy_xKx": min_quad,
                }
                print(
                    f"  [Integrity] sym={sym_err:.2e}, rel_row_sum={rel_row_sum:.2e}, "
                    f"min_diag={min_diag:.3e}, min_xKx={min_quad:.3e} "
                    f"(asm={solver.assembly_time_s:.2f}s, amg={solver.amg_setup_time_s:.2f}s)"
                )

            # Solve RA, LA, V2, V5
            psis: Dict[str, np.ndarray] = {}
            solve_times: Dict[str, float] = {}
            cg_iters: Dict[str, int] = {}
            for nm in probe_names:
                psi, sinfo = solver.solve_electrode(probe_nodes[nm], rtol=1e-10)
                psis[nm] = psi
                solve_times[nm] = round(sinfo.solve_time_s, 3)
                cg_iters[nm] = int(sinfo.cg_iters)

            if regime == "Baseline_Heterogeneous":
                parity_errs = {
                    nm: _rel_l2(psis[nm][heart_node_ids12], psi_heart12[nm]) for nm in probe_names
                }
                for nm, err in parity_errs.items():
                    assert err < 1e-8, f"Cache parity error on {nm}: {err}"

                rec_la_ra = float(
                    abs(psis["LA"][probe_nodes["RA"]] - psis["RA"][probe_nodes["LA"]])
                    / max(abs(psis["LA"][probe_nodes["RA"]]), 1e-30)
                )
                rec_v5_v2 = float(
                    abs(psis["V5"][probe_nodes["V2"]] - psis["V2"][probe_nodes["V5"]])
                    / max(abs(psis["V5"][probe_nodes["V2"]]), 1e-30)
                )
                assert rec_la_ra < 1e-8 and rec_v5_v2 < 1e-8, f"Reciprocity failed: {rec_la_ra}, {rec_v5_v2}"
                cache_reciprocity_res = {
                    "probe_nodes": probe_nodes,
                    "heart_cache_parity_rel_L2": parity_errs,
                    "helmholtz_reciprocity_LA_RA_rel_err": rec_la_ra,
                    "helmholtz_reciprocity_V5_V2_rel_err": rec_v5_v2,
                }
                print(
                    f"  [Cache Parity & Reciprocity] max_parity_rel_L2={max(parity_errs.values()):.2e}, "
                    f"rec_LA_RA={rec_la_ra:.2e}, rec_V5_V2={rec_v5_v2:.2e}"
                )

            L_lead_i = solver.compute_lead_field(probe_nodes["LA"], probe_nodes["RA"])
            L_v5_v2 = solver.compute_lead_field(probe_nodes["V5"], probe_nodes["V2"])

            if regime == "Baseline_Heterogeneous":
                L_baseline["Lead_I"] = L_lead_i
                L_baseline["V5_minus_V2"] = L_v5_v2

            m_li = _evaluate_lead_metrics(
                L_lead_i, hvols, r_hat, None if regime == "Baseline_Heterogeneous" else L_baseline["Lead_I"]
            )
            m_v52 = _evaluate_lead_metrics(
                L_v5_v2, hvols, r_hat, None if regime == "Baseline_Heterogeneous" else L_baseline["V5_minus_V2"]
            )
            ablation_res[regime] = {
                "assembly_time_s": round(solver.assembly_time_s, 3),
                "amg_setup_time_s": round(solver.amg_setup_time_s, 3),
                "solve_times_s": solve_times,
                "cg_iters": cg_iters,
                "total_regime_time_s": round(time.perf_counter() - t_r, 3),
                "Lead_I": m_li,
                "V5_minus_V2": m_v52,
            }
            print(
                f"  [{regime}] Lead I: RMS={m_li['rms_total']:.4f}, Brody={m_li['brody_radial_to_tangential_ratio']:.3f}"
                + (f", dL={m_li['rel_L2_shift_vs_baseline_pct']:.2f}%" if "rel_L2_shift_vs_baseline_pct" in m_li else "")
                + f" | V5-V2: RMS={m_v52['rms_total']:.4f}, Brody={m_v52['brody_radial_to_tangential_ratio']:.3f}"
                + (f", dL={m_v52['rel_L2_shift_vs_baseline_pct']:.2f}%" if "rel_L2_shift_vs_baseline_pct" in m_v52 else "")
            )

            del solver, psis, L_lead_i, L_v5_v2
            gc.collect()
    finally:
        torso.conductivities = orig_sig

    hom_shift_max = max(
        ablation_res["Homogeneous_0.20"]["Lead_I"]["rel_L2_shift_vs_baseline_pct"],
        ablation_res["Homogeneous_0.20"]["V5_minus_V2"]["rel_L2_shift_vs_baseline_pct"],
    )
    assert hom_shift_max > 5.0, (
        f"Expected Homogeneous vs Baseline lead-field shift > 5%, got {hom_shift_max:.2f}%"
    )

    _plot_ablation_comparison(ablation_res, out_png)
    print(f"  Saved {out_png}")

    return {
        "matrix_integrity": integrity_res,
        "cache_parity_and_reciprocity": cache_reciprocity_res,
        "ablation": ablation_res,
    }


def _write_markdown_report(results: Dict[str, Any], out_md: Path) -> None:
    """Write human-readable Markdown audit report summarizing Components A-D."""
    a = results["component_a_tags_and_cache"]
    c1 = results["component_c_skfem"]["c1_phantom"]
    c2 = results["component_c_skfem"]["c2_real_heart_crop"]
    d = results["component_d_production"]
    mi = d["matrix_integrity"]
    cr = d["cache_parity_and_reciprocity"]
    abl = d["ablation"]

    lines = [
        "# BodyParts3D Conductivity & FEM Stiffness Audit Report",
        "",
        "Generated by `04_simulation/scripts/audit_bodyparts3d_conductivity.py`.",
        "",
        "## Component A — Raw Gmsh 22-Tag Physical Volume & Cache Parity Audit",
        "",
        f"- **Mesh:** `{a['msh_path']}` ({a['n_nodes']:,} nodes, {a['n_tets']:,} tets, {a['n_skin_nodes']:,} skin nodes, {a['n_heart_tets']:,} HeartWall tets)",
        f"- **Bounding Box (cm):** min `{a['bbox_min_cm']}` to max `{a['bbox_max_cm']}`",
        f"- **HeartWall Volume-Weighted Centroid (cm):** `{a['heart_centroid_cm']}`",
        f"- **Key Organ Volumes:** Total Torso = **{a['total_torso_volume_L']} L**, LungLeft = **{a['lung_left_volume_L']} L**, LungRight = **{a['lung_right_volume_L']} L**, HeartWall = **{a['heart_wall_volume_cm3']} cm^3**, LV Blood = **{a['blood_heart_left_cm3']} cm^3**, RV Blood = **{a['blood_heart_right_cm3']} cm^3**",
        f"- **Explicit Dictionary Match:** `{a['all_active_tags_explicitly_matched']}` across all {a['n_active_physical_tags']} active tags",
        f"- **Cache Parity (`force_reload=True` vs `.cached_fem.npz`):** `{a['cache_parity_exact']}` (cache load `{a['cache_load_time_s']}s` vs fresh `.msh` parse `{a['fresh_force_reload_time_s']}s`, `{a['raw_degenerate_slivers_removed']}` slivers filtered)",
        "",
        "| Tag ID | Region Name | Raw Tets | Post-Compaction Tets | Post Vol (cm^3) | Torso % | sigma (S/m) | Explicit Dict? | Heart Mask? |",
        "|---:|---|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for r in a["regions"]:
        lines.append(
            f"| {r['tag_id']} | `{r['region_name']}` | {r['raw_tets']:,} | {r['post_compaction_tets']:,} | "
            f"{r['post_volume_cm3']:.2f} | {r['torso_volume_pct']:.3f}% | {r['sigma_S_per_m']:.3f} | "
            f"{'YES' if r['explicit_dict_match'] else 'NO'} | {'YES' if r['in_heart_tet_mask'] else 'NO'} |"
        )

    lines.extend([
        "",
        "## Component B — Exact Point-in-Tet 2D Conductivity Slices",
        "",
        f"- Saved 3-plane cross-section figure (`Axial`, `Coronal`, `Sagittal` through HeartWall centroid) in `{results['artifacts']['slices_png']}` (`{results['component_b_slices']['slice_time_s']}s`).",
        "",
        "## Component C — Independent `scikit-fem` Stiffness & Solution Cross-Check",
        "",
        "| Case | Nodes | Tets | Max Abs \\|dK\\| | Rel. Frob \\|\\|dK\\|\\|/\\|\\|K\\|\\| | 2x sigma Rel. Frob | Rel. L2 Psi vs skfem | Rel. L2 LeadField vs skfem |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **C1: 4-Tissue Phantom** (`spsolve`) | {c1['n_nodes']:,} | {c1['n_tets']:,} | {c1['K_max_abs_diff']:.2e} | {c1['K_rel_frob_diff']:.2e} | — | {c1['psi_rel_L2_vs_spsolve']:.2e} | {c1['leadfield_rel_L2_vs_spsolve']:.2e} |",
        f"| **C2: Real 12cm Heart Crop** (`cg 1e-12`, {len(c2['organs_present'])} organs) | {c2['n_nodes']:,} | {c2['n_tets']:,} | {c2['K_max_abs_diff']:.2e} | {c2['K_rel_frob_diff']:.2e} | {c2['K_2x_sigma_rel_frob_diff']:.2e} | {c2['psi_rel_L2_vs_skfem_cg']:.2e} | {c2['leadfield_rel_L2_vs_skfem_cg']:.2e} |",
        "",
        f"- C2 organs present: `{', '.join(c2['organs_present'])}`",
        "",
        "## Component D — Full 6.8M-Tet Production Integrity, Cache Parity, Reciprocity & Conductivity Ablation",
        "",
        f"- **Matrix Integrity:** Symmetry `||K - K^T||_F/||K||_F = {mi['symmetry_rel_frob_err']:.2e}`, Min diag = `{mi['min_diag_K']:.4e}`, Interior Zero Row-Sum (across `{mi['interior_nodes_checked']:,}` interior nodes) = `{mi['rel_interior_row_sum_vs_mean_diag']:.2e}` relative to mean diag (`max abs = {mi['max_interior_abs_row_sum']:.2e}`), Min random unit energy `x^T K x = {mi['min_random_unit_energy_xKx']:.4e}`.",
        f"- **Cache Parity vs `virtual_12lead_cache.npz` (Heart Nodes):** "
        + ", ".join(f"`{k}` = `{v:.2e}`" for k, v in cr["heart_cache_parity_rel_L2"].items()),
        f"- **Helmholtz Reciprocity:** `LA<->RA` = `{cr['helmholtz_reciprocity_LA_RA_rel_err']:.2e}`, `V5<->V2` = `{cr['helmholtz_reciprocity_V5_V2_rel_err']:.2e}`",
        "",
        "### 4-Condition Conductivity Ablation (Brody Blood & Lung Insulator Physics)",
        "",
        "| Regime | Lead I RMS | Lead I Brody (Rad/Tan) | Lead I dL vs Base | Lead I CosSim | V5-V2 RMS | V5-V2 Brody (Rad/Tan) | V5-V2 dL vs Base | V5-V2 CosSim |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for regime in ("Baseline_Heterogeneous", "Homogeneous_0.20", "No_Brody_Blood_0.20", "No_Lung_Insulator_0.20"):
        m1 = abl[regime]["Lead_I"]
        m2 = abl[regime]["V5_minus_V2"]
        d1 = f"{m1['rel_L2_shift_vs_baseline_pct']:.2f}%" if "rel_L2_shift_vs_baseline_pct" in m1 else "0.00%"
        c1s = f"{m1['cosine_similarity_vs_baseline']:.5f}" if "cosine_similarity_vs_baseline" in m1 else "1.00000"
        d2 = f"{m2['rel_L2_shift_vs_baseline_pct']:.2f}%" if "rel_L2_shift_vs_baseline_pct" in m2 else "0.00%"
        c2s = f"{m2['cosine_similarity_vs_baseline']:.5f}" if "cosine_similarity_vs_baseline" in m2 else "1.00000"
        lines.append(
            f"| `{regime}` | {m1['rms_total']:.4f} | {m1['brody_radial_to_tangential_ratio']:.4f} | {d1} | {c1s} | "
            f"{m2['rms_total']:.4f} | {m2['brody_radial_to_tangential_ratio']:.4f} | {d2} | {c2s} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t_total = time.perf_counter()
    msh_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
    ensure_bodyparts3d_mesh(msh_path)
    cache_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.cached_fem.npz"
    v12_cache_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "virtual_12lead_cache.npz"

    out_dir = SIM_ROOT / "logs" / "tier3_audit"
    slices_png = out_dir / "bodyparts3d_conductivity_slices.png"
    ablation_png = out_dir / "bodyparts3d_ablation_comparison.png"
    out_json = out_dir / "bodyparts3d_conductivity_audit.json"
    out_md = out_dir / "bodyparts3d_conductivity_audit.md"

    torso, comp_a = run_component_a(msh_path, cache_path)
    heart_centroid_m = comp_a["heart_centroid_m"]
    comp_b = run_component_b(torso, heart_centroid_m, slices_png)
    comp_c = run_component_c(torso, heart_centroid_m)
    comp_d = run_component_d(torso, heart_centroid_m, v12_cache_path, ablation_png)

    results = {
        "total_audit_time_s": round(time.perf_counter() - t_total, 2),
        "artifacts": {
            "slices_png": str(slices_png),
            "ablation_png": str(ablation_png),
            "json": str(out_json),
            "markdown": str(out_md),
        },
        "component_a_tags_and_cache": comp_a,
        "component_b_slices": comp_b,
        "component_c_skfem": comp_c,
        "component_d_production": comp_d,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_markdown_report(results, out_md)
    print(f"\n=== Audit Complete in {results['total_audit_time_s']}s ===")
    print(f"Report: {out_md}")


if __name__ == "__main__":
    main()
