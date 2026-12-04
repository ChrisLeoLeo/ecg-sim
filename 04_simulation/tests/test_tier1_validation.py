"""Tier 1 validation and performance benchmarking for the 3D P1-FEM Lead-Field solver."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import urllib.error

import numpy as np
import pytest

SIM_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = SIM_ROOT / "src"
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from src.asset_manager import ensure_bodyparts3d_mesh
from src.fem_leadfield import LeadFieldSolver, compute_tet_gradients_and_volumes
from src.mesh_loader import generate_sphere_mesh, load_bodyparts3d_torso

TORSO_MSH_PATH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
LOG_PATH = SIM_ROOT / "logs" / "step1_benchmark_report.txt"


def _analytical_eccentric_dipole_sphere(
    surf_points: np.ndarray,
    radius: float,
    sigma: float,
    r0: np.ndarray,
    dipole_p: np.ndarray,
    n_terms: int = 50,
) -> np.ndarray:
    """Exact spherical-harmonic Neumann potential on sphere surface r = R for dipole p at r0."""
    r0_norm = float(np.linalg.norm(r0))
    if r0_norm < 1e-12:
        r_hat = surf_points / radius
        return (3.0 / (4.0 * np.pi * sigma * radius ** 2)) * (r_hat @ dipole_p)

    # Evaluate gradient wrt r0 analytically via central finite difference of exact Green's series
    # (1e-7 m step on smooth harmonic series gives > 12 digits precision)
    def green_series(src: np.ndarray) -> np.ndarray:
        src_r = float(np.linalg.norm(src))
        src_hat = src / src_r
        r_hat = surf_points / radius
        cos_g = np.clip(r_hat @ src_hat, -1.0, 1.0)
        # Recurrence for Legendre polynomials P_n(cos_g)
        p_prev = np.ones_like(cos_g)
        p_curr = cos_g.copy()
        ratio = src_r / radius
        r_pow = ratio
        total = ((2 * 1 + 1) / 1.0) * r_pow * p_curr
        for n in range(2, n_terms + 1):
            p_next = ((2 * n - 1) * cos_g * p_curr - (n - 1) * p_prev) / n
            r_pow *= ratio
            total += ((2 * n + 1) / float(n)) * r_pow * p_next
            p_prev, p_curr = p_curr, p_next
        return total / (4.0 * np.pi * sigma * radius)

    eps = 1e-7
    phi = np.zeros(surf_points.shape[0], dtype=np.float64)
    for axis in range(3):
        if abs(dipole_p[axis]) == 0.0:
            continue
        delta = np.zeros(3, dtype=np.float64)
        delta[axis] = eps
        dG = (green_series(r0 + delta) - green_series(r0 - delta)) / (2.0 * eps)
        phi += dipole_p[axis] * dG
    return phi


def _pick_chest_ring_nodes(mesh, n_electrodes: int = 10) -> list[int]:
    """Select n_electrodes quasi-evenly spaced around the mid-thorax outer skin circumference."""
    skin_pts = mesh.points[mesh.skin_node_indices]
    # Heart centroid y/z provides the exact anatomical thoracic level
    heart_pts = mesh.points[np.unique(mesh.tets[mesh.heart_tet_mask].ravel())]
    heart_center = heart_pts.mean(axis=0)
    z_band = np.abs(skin_pts[:, 2] - heart_center[2]) < 0.015  # within +-1.5 cm of heart z
    ring_idx = mesh.skin_node_indices[z_band]
    ring_pts = mesh.points[ring_idx]

    cx, cy = ring_pts[:, 0].mean(), ring_pts[:, 1].mean()
    angles = np.arctan2(ring_pts[:, 1] - cy, ring_pts[:, 0] - cx)
    target_angles = np.linspace(-np.pi, np.pi, n_electrodes, endpoint=False)

    chosen: list[int] = []
    for ang in target_angles:
        diff = np.abs(np.angle(np.exp(1j * (angles - ang))))
        order = np.argsort(diff)
        for cand in order:
            nid = int(ring_idx[cand])
            if nid not in chosen:
                chosen.append(nid)
                break
    return chosen


@pytest.fixture(scope="module")
def torso_bundle():
    try:
        ensure_bodyparts3d_mesh(TORSO_MSH_PATH)
    except (FileNotFoundError, OSError, ValueError, urllib.error.URLError) as exc:
        pytest.skip(f"Adult male torso mesh unavailable at {TORSO_MSH_PATH}: {exc}")
    t_load0 = time.perf_counter()
    mesh = load_bodyparts3d_torso(TORSO_MSH_PATH)
    load_time_s = time.perf_counter() - t_load0
    solver = LeadFieldSolver(mesh)
    return mesh, solver, load_time_s


def _run_sphere_ball_validation(target_center: np.ndarray, ball_radius: float, dipole_p: np.ndarray):
    """Evaluate FEM vs. exact analytical potential for a uniform spherical dipole region."""
    radius = 0.15
    sigma = 0.25
    mesh = generate_sphere_mesh(radius=radius, sigma=sigma, n_shells=12, outer_points=2500)
    solver = LeadFieldSolver(mesh)

    centroids = mesh.points[mesh.tets].mean(axis=1)
    ball_tets = np.flatnonzero(np.linalg.norm(centroids - target_center, axis=1) < ball_radius)
    assert len(ball_tets) >= 20, "Dipole ball should contain enough tets to avoid point singularity"

    _, vols = compute_tet_gradients_and_volumes(mesh.points, mesh.tets[ball_tets])
    p_density = dipole_p / vols.sum()
    dipole_moments = vols[:, None] * p_density[None, :]
    r_cm = np.average(centroids[ball_tets], axis=0, weights=vols)

    phi_fem = solver.solve_forward_dipoles(ball_tets, dipole_moments)

    skin_nodes = mesh.skin_node_indices
    surf_pts = mesh.points[skin_nodes]
    phi_fem_surf = phi_fem[skin_nodes] - phi_fem[skin_nodes].mean()
    phi_exact_surf = _analytical_eccentric_dipole_sphere(surf_pts, radius, sigma, r_cm, dipole_p)
    phi_exact_surf -= phi_exact_surf.mean()

    rel_l2 = float(np.linalg.norm(phi_fem_surf - phi_exact_surf) / np.linalg.norm(phi_exact_surf))
    corr = float(np.corrcoef(phi_fem_surf, phi_exact_surf)[0, 1])
    return rel_l2, corr, r_cm, len(ball_tets)


def test_sphere_centered_dipole_analytical():
    """Tier 1a: FEM vs. closed-form analytical dipole solution at center of homogeneous sphere."""
    dipole_p = np.array([1.2e-5, -0.7e-5, 0.9e-5], dtype=np.float64)
    rel_l2, corr, r_cm, n_tets = _run_sphere_ball_validation(
        target_center=np.zeros(3, dtype=np.float64),
        ball_radius=0.03,
        dipole_p=dipole_p,
    )
    print(
        f"\n[Tier 1a] Centered Sphere Dipole Ball (n_tets={n_tets}, |r_cm|={np.linalg.norm(r_cm)*100:.2f} cm): "
        f"rel_L2={rel_l2:.4%}, r={corr:.6f}"
    )
    assert rel_l2 < 0.015
    assert corr > 0.9999


def test_sphere_eccentric_dipole_analytical():
    """Tier 1b: FEM vs. exact 50-term spherical harmonic solution for an eccentric heart-like dipole."""
    dipole_p = np.array([0.8e-5, 1.1e-5, -0.6e-5], dtype=np.float64)
    rel_l2, corr, r_cm, n_tets = _run_sphere_ball_validation(
        target_center=np.array([0.045, 0.025, -0.015], dtype=np.float64),
        ball_radius=0.028,
        dipole_p=dipole_p,
    )
    print(
        f"\n[Tier 1b] Eccentric Sphere Dipole Ball (n_tets={n_tets}, |r_cm|={np.linalg.norm(r_cm)*100:.2f} cm): "
        f"rel_L2={rel_l2:.4%}, r={corr:.6f}"
    )
    assert rel_l2 < 0.015
    assert corr > 0.9999


def test_helmholtz_reciprocity_on_adult_male_torso(torso_bundle):
    """Tier 1c: Exact Helmholtz Reciprocity identity on the real adult male torso mesh."""
    mesh, solver, _ = torso_bundle
    ring_nodes = _pick_chest_ring_nodes(mesh, n_electrodes=6)
    heart_tets = solver.heart_tet_indices
    rng = np.random.default_rng(42)
    sample_tets = rng.choice(heart_tets, size=5, replace=False)

    # Clear cache and verify reciprocity at tighter CG tolerance (rtol=1e-12)
    solver._psi_cache.clear()
    max_rel_err = 0.0
    print("\n[Tier 1c] Helmholtz Reciprocity Checks on Adult Male Torso (rtol=1e-12):")
    for idx, tet_id in enumerate(sample_tets):
        p_vec = rng.normal(size=3)
        p_vec = (p_vec / np.linalg.norm(p_vec)) * 1e-5

        phi_fwd = solver.solve_forward_dipole(int(tet_id), p_vec, rtol=1e-12)
        node_a = ring_nodes[idx % len(ring_nodes)]
        node_b = ring_nodes[(idx + 2) % len(ring_nodes)]

        v_forward = float(phi_fwd[node_a] - phi_fwd[node_b])
        L_ab = solver.compute_lead_field(
            node_a, node_b, tet_indices=np.array([tet_id]), rtol=1e-12
        )[0]
        v_reciprocal = float(np.dot(L_ab, p_vec))

        rel_err = abs(v_forward - v_reciprocal) / max(abs(v_forward), 1e-15)
        max_rel_err = max(max_rel_err, rel_err)
        print(
            f"  tet={int(tet_id):>7d}, pair=({node_a},{node_b}): "
            f"V_fwd={v_forward:.9e}, V_rec={v_reciprocal:.9e}, rel_err={rel_err:.2e}"
        )

    assert max_rel_err < 1e-8


def test_mesh_size_and_electrode_solve_benchmark(torso_bundle):
    """Benchmark mesh size, assembly time, AMG setup time, and per-electrode solve time."""
    mesh, solver, load_time_s = torso_bundle
    ring_nodes = _pick_chest_ring_nodes(mesh, n_electrodes=10)

    # Clear cache so all 10 electrodes undergo cold CG + AMG solves for honest timing
    solver._psi_cache.clear()
    solve_infos = []
    for nid in ring_nodes:
        _, info = solver.solve_electrode(nid)
        solve_infos.append(info)

    times = np.array([s.solve_time_s for s in solve_infos], dtype=np.float64)
    iters = np.array([s.cg_iters for s in solve_infos], dtype=np.int32)
    resids = np.array([s.rel_residual for s in solve_infos], dtype=np.float64)

    bbox_span_cm = (mesh.points.max(axis=0) - mesh.points.min(axis=0)) * 100.0
    uniq_tags, tag_counts = np.unique(mesh.cell_tags, return_counts=True)

    lines = [
        "=== Build Step 1: Adult Male Torso P1-FEM Mesh & Solve Benchmark ===",
        f"Mesh File           : {mesh.name}",
        f"Total Nodes         : {mesh.points.shape[0]:,}",
        f"Total Tetrahedra    : {mesh.tets.shape[0]:,}",
        f"Heart Wall Tets     : {int(np.count_nonzero(mesh.heart_tet_mask)):,}",
        f"Outer Skin Faces    : {mesh.skin_faces.shape[0]:,}",
        f"Outer Skin Nodes    : {mesh.skin_node_indices.shape[0]:,}",
        f"Torso Span (cm)     : X={bbox_span_cm[0]:.2f}, Y={bbox_span_cm[1]:.2f}, Z={bbox_span_cm[2]:.2f}",
        f"Stiffness K NNZ     : {solver.K.nnz:,}",
        f"Mesh Load Time      : {load_time_s:.3f} s",
        f"K Assembly Time     : {solver.assembly_time_s:.3f} s",
        f"PyAMG Setup Time    : {solver.amg_setup_time_s:.3f} s",
        "",
        "Organ Compartments (Tag | Name | Tets | Conductivity S/m):",
    ]
    for tid, cnt in zip(uniq_tags, tag_counts):
        rname = mesh.tag_names.get(int(tid), f"Tag_{int(tid)}")
        sigma_val = float(mesh.conductivities[mesh.cell_tags == tid][0])
        lines.append(f"  {int(tid):>2d} | {rname:<16s} | {int(cnt):>10,d} | {sigma_val:.3f} S/m")

    lines.extend([
        "",
        "Per-Electrode Solve Benchmark (10 Mid-Thorax Ring Electrodes, rtol=1e-10):",
    ])
    for i, info in enumerate(solve_infos, start=1):
        lines.append(
            f"  Electrode {i:02d} (node={info.node_idx:>7d}): "
            f"time={info.solve_time_s:.4f} s, CG_iters={info.cg_iters:>2d}, "
            f"rel_res={info.rel_residual:.2e}"
        )
    lines.extend([
        "",
        f"Solve Time Summary  : mean={times.mean():.4f} s, min={times.min():.4f} s, "
        f"max={times.max():.4f} s, total_10={times.sum():.4f} s",
        f"CG Iterations       : mean={iters.mean():.1f}, min={iters.min()}, max={iters.max()}",
        f"Max Rel Residual    : {resids.max():.2e}",
    ])

    report = "\n".join(lines)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)

    assert np.all(resids < 1e-8)
