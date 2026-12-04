"""GCE Automated Multi-Objective Optimization & External Validation of Sub-Pectoral Chest-Strap Layouts.

Finds optimal chest-strap pad placements and referencing topologies inside the confirmed physical envelope:
  - Vertical sub-pectoral belt: Z in [111.0, 117.0] cm (Z_center = 114.0 cm, Width = 6.0 cm)
  - Back excluded: Y <= -9.5 cm (anterior chest + symmetric right/left flanks)
  - Sternum / pectus excavatum clearance: |X| >= 3.5 cm (7.0 cm central gap)
  - Minimum inter-pad center-to-center spacing: >= 3.5 cm
  - Pad counts: 4, 5, 6 pads across shared_ref, bipolar_tree, bipolar_disjoint, and avg_ref

Objectives explicitly co-optimize:
  - Inverse 8-lead reconstruction fidelity (Inv R^2 & worst per-lead r across I, II, V1..V6)
  - 3D dipole conditioning (kappa_3D, effective_rank, Z-axis energy share)
  - Regional cardiac coverage (S_geo worst ventricular wall floor, channel S_geo diversity,
    atrial/P-wave & pathology-targeted A_energy sensitivity)
  - Physical channel RMS floor (avoiding near-null pads)

Finalists + baselines are validated end-to-end on:
  - BodyParts3D (full LOO-CV Ridge, T_probes_ui_8, T_probes_loro_8, S_geo, pathology A_energy)
  - Bratislava 2026 Challenge (13 real human patients: zero-shot forward & LOPO inverse per lead)
  - KIT-20-PVC Fine-FEM Simulation (8 pacing origins) & Clinical Subject 20 (39 pacing/PVC runs)
  - +/- 1.0 cm mechanical strap-slip perturbations (4 directions)
  - MIT-BIH nstdb noise stress tests (per-channel & pre-referencing per-pad noise)

Run locally (smoke test on already-cached nodes):
    python 04_simulation/scripts/optimize_strap_layout.py --quick-test

Run full study on GCE:
    python 04_simulation/scripts/optimize_strap_layout.py --output-dir 04_simulation/tests/strap_layout_optimization
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import io
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from scripts.precache_belt import select_belt_skin_nodes
from scripts.validate_tier3_external_bspm import (
    _baseline_correct,
    _build_idw_interp_matrix,
    _compute_thorax_frame,
    _eval_pred,
    _fit_probes_only_loro,
    _lopo_tune_and_fit_ridge,
    _map_coords_anatomical,
    _summarize_channel_stats,
)
from src.cardiac_tmp_engine import (
    CardiacTMPEngine,
    HEART_REGION_NAMES,
    STANDARD_9_ELECTRODE_TARGETS,
    build_standard_12lead_channel_matrix,
    get_or_compute_12lead_fields,
    partition_heart_wall,
    project_regional_weights,
)
from src.clinical_transfer import (
    ANATOMICAL_AXIS_LABELS,
    DEFAULT_HELDOUT_SPECS,
    DEFAULT_TRAIN_PATHOLOGIES,
    HeartLeadOperator,
    IDX_8_IN_12,
    INDEPENDENT_8_LEADS,
    _evaluate_prediction_metrics,
    _regularized_pinv_dipole,
    _solve_ridge,
    build_referencing_matrix,
    compute_regional_attribution,
    find_slipped_skin_nodes,
    fit_clinical_transfer_matrices,
    get_or_solve_skin_nodes,
    project_weights_across_pathology_bank,
    select_8_from_12_leads,
    snap_points_to_skin_nodes,
)
from src.desktop_session import DEFAULT_LAYOUT_PRESETS, DEFAULT_STRAP_WIDTH_CM, DEFAULT_STRAP_Z_CM
from src.fem_leadfield import compute_tet_gradients_and_volumes
from src.mesh_loader import load_bodyparts3d_torso
from src.noise_nstdb import NSTDBNoiseGenerator


VENT_MASK = np.array([r not in ("RA", "LA") for r in HEART_REGION_NAMES], dtype=bool)
ATRIAL_MASK = ~VENT_MASK
SUBPEC_PRESET_NAME = "Legacy Sub-Pectoral 4-Pad (Sternum Baseline)"

# Global read-only worker context populated inside ProcessPoolExecutor initializer
_WCTX: Dict[str, Any] = {}


def _init_worker(ctx: Dict[str, Any]) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    _WCTX.clear()
    _WCTX.update(ctx)


def _cayley_trees(n: int) -> List[List[Tuple[int, int]]]:
    """Generate all n^(n-2) spanning trees on vertices 0..n-1 via Prufer sequences."""
    if n < 2:
        return []
    if n == 2:
        return [[(0, 1)]]
    trees: List[List[Tuple[int, int]]] = []
    for prufer in itertools.product(range(n), repeat=n - 2):
        deg = [1] * n
        for v in prufer:
            deg[v] += 1
        edges: List[Tuple[int, int]] = []
        for v in prufer:
            for u in range(n):
                if deg[u] == 1:
                    edges.append((u, v))
                    deg[u] -= 1
                    deg[v] -= 1
                    break
        rem = [u for u in range(n) if deg[u] == 1]
        edges.append((rem[0], rem[1]))
        trees.append(edges)
    return trees


def _disjoint_pairings(n: int) -> List[List[Tuple[int, int]]]:
    """Generate all (n-1)!! perfect matchings (disjoint bipolar pairs) for even n."""
    if n == 0:
        return [[]]
    if n % 2 != 0:
        return []

    def _rec(rem: Tuple[int, ...]) -> List[List[Tuple[int, int]]]:
        if not rem:
            return [[]]
        first = rem[0]
        out: List[List[Tuple[int, int]]] = []
        for i in range(1, len(rem)):
            pair = (first, rem[i])
            rest = rem[1:i] + rem[i + 1 :]
            for sub in _rec(rest):
                out.append([pair] + sub)
        return out

    return _rec(tuple(range(n)))


def _edges_to_matrix(n: int, edges: Sequence[Tuple[int, int]], orient_by_x: Optional[np.ndarray] = None) -> np.ndarray:
    """Convert undirected/directed edge list into (K, n) referencing matrix (+1 left-ish / -1 right-ish if given)."""
    R = np.zeros((len(edges), n), dtype=np.float64)
    for row, (a, b) in enumerate(edges):
        if orient_by_x is not None and orient_by_x[b] > orient_by_x[a]:
            pos, neg = b, a
        else:
            pos, neg = a, b
        R[row, pos] = 1.0
        R[row, neg] = -1.0
    return R


def _canonical_pad_order(coords_m: np.ndarray) -> np.ndarray:
    """Order pads anatomically from Right flank (-X) across front (-Y) to Left flank (+X)."""
    # Azimuth relative to chest center (0, -0.095): atan2(X, -Y) goes -pi/2 (Right) -> 0 (Front) -> +pi/2 (Left)
    az = np.arctan2(coords_m[:, 0], np.maximum(-(coords_m[:, 1] - (-0.095)), 1e-4))
    return np.lexsort((-coords_m[:, 2], az))


def _apply_node_order_to_ref(
    perm: np.ndarray,
    ref_mode: str,
    ref_spec: Dict[str, Any],
    coords_sorted: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any], Tuple[str, ...]]:
    """Reorder node indices into canonical anatomical E1..Ep and build exact R_ref & channel names."""
    p = len(perm)
    old_to_new = {int(old): new for new, old in enumerate(perm)}
    e_names = tuple(f"E{i + 1}" for i in range(p))

    if ref_mode == "shared_ref":
        new_ref = old_to_new[int(ref_spec["ref_idx"])]
        R, ch_names = build_referencing_matrix(e_names, mode="shared_ref", ref_electrode=new_ref)
        return R, {"ref_idx": new_ref}, ch_names

    if ref_mode in ("bipolar_tree", "bipolar_disjoint"):
        new_pairs: List[Tuple[int, int]] = []
        for a, b in ref_spec["pairs"]:
            na, nb = old_to_new[int(a)], old_to_new[int(b)]
            if coords_sorted[nb, 0] > coords_sorted[na, 0]:
                na, nb = nb, na
            new_pairs.append((na, nb))
        new_pairs.sort(key=lambda uv: (min(uv), max(uv)))
        R, ch_names = build_referencing_matrix(e_names, mode="bipolar", pairs=new_pairs)
        return R, {"pairs": new_pairs}, ch_names

    if ref_mode == "avg_ref":
        R, ch_names = build_referencing_matrix(e_names, mode="avg_ref")
        return R, {}, ch_names

    raise ValueError(f"Unknown ref_mode {ref_mode!r}")


def _build_ref_templates(n_pads: int, ref_mode: str) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
    """Return candidate referencing matrices (R, spec) for n_pads and ref_mode."""
    if ref_mode == "shared_ref":
        out = []
        for r in range(n_pads):
            R, _ = build_referencing_matrix([f"E{i+1}" for i in range(n_pads)], mode="shared_ref", ref_electrode=r)
            out.append((R, {"ref_idx": r}))
        return out

    if ref_mode == "avg_ref":
        R, _ = build_referencing_matrix([f"E{i+1}" for i in range(n_pads)], mode="avg_ref")
        return [(R, {})]

    if ref_mode == "bipolar_disjoint":
        return [(_edges_to_matrix(n_pads, pairs), {"pairs": pairs}) for pairs in _disjoint_pairings(n_pads)]

    if ref_mode == "bipolar_tree":
        if n_pads == 4:
            return [(_edges_to_matrix(4, edges), {"pairs": edges}) for edges in _cayley_trees(4)]
        if n_pads == 5:
            # All 125 trees exist; sample structured subset for speed + full polish later
            all_t = _cayley_trees(5)
            return [(_edges_to_matrix(5, edges), {"pairs": edges}) for edges in all_t]
        if n_pads == 6:
            # Diverse spanning tree bank: chains, hubs, bilateral bridges, mixed trees
            seeds = [
                [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
                [(0, 2), (2, 4), (1, 3), (3, 5), (2, 3)],
                [(0, 3), (1, 4), (2, 5), (0, 1), (4, 5)],
                [(0, 5), (1, 4), (2, 3), (1, 2), (3, 4)],
                [(0, 1), (2, 3), (4, 5), (1, 2), (3, 4)],
                [(0, 1), (1, 5), (5, 4), (4, 2), (2, 3)],
                [(0, 2), (1, 5), (2, 3), (3, 4), (4, 5)],
                [(0, 4), (1, 5), (2, 3), (0, 2), (3, 5)],
                [(0, 1), (0, 3), (3, 2), (3, 4), (4, 5)],
                [(1, 2), (2, 0), (2, 4), (4, 3), (4, 5)],
            ]
            # Add deterministic Prufer samples across the 1296 trees for structural breadth
            rng = np.random.default_rng(42)
            seen = {tuple(sorted((min(a, b), max(a, b)) for a, b in e)) for e in seeds}
            for _ in range(18):
                prufer = rng.integers(0, 6, size=4)
                deg = [1] * 6
                for v in prufer:
                    deg[int(v)] += 1
                edges: List[Tuple[int, int]] = []
                for v in prufer:
                    for u in range(6):
                        if deg[u] == 1:
                            edges.append((u, int(v)))
                            deg[u] -= 1
                            deg[int(v)] -= 1
                            break
                rem = [u for u in range(6) if deg[u] == 1]
                edges.append((rem[0], rem[1]))
                key = tuple(sorted((min(a, b), max(a, b)) for a, b in edges))
                if key not in seen:
                    seen.add(key)
                    seeds.append(edges)
            return [(_edges_to_matrix(6, edges), {"pairs": edges}) for edges in seeds]

    raise ValueError(f"Unsupported (n_pads={n_pads}, ref_mode={ref_mode})")


def _is_spanning_tree(n: int, edges: Sequence[Tuple[int, int]]) -> bool:
    if len(edges) != n - 1:
        return False
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[ra] = rb
    return True


def _eval_fast_candidate(
    idx: np.ndarray,
    R: np.ndarray,
    ctx: Dict[str, Any],
    ridge_alpha: float = 3e-3,
) -> Dict[str, Any]:
    """Evaluate fast exact Gram-space inverse R^2, kappa_3D, eff_rank, Z-share, S_geo, and P-wave A_energy."""
    # 1. Orthogonality metrics from L_vent (K x 3)
    L_vent = R @ ctx["L_vent_nodes"][idx]
    _, s, _ = np.linalg.svd(L_vent, full_matrices=False)
    s3 = np.zeros(3, dtype=np.float64)
    s3[: min(len(s), 3)] = s[: min(len(s), 3)]
    s0 = max(float(s3[0]), 1e-12)
    kappa_3d = float(s0 / max(float(s3[2]), 1e-12))

    sv_e = s3 ** 2
    sv_sum = max(float(sv_e.sum()), 1e-30)
    probs = sv_e / sv_sum
    pos_p = probs[probs > 1e-15]
    eff_rank = float(np.exp(-np.sum(pos_p * np.log(pos_p))))

    axis_sq = np.sum(L_vent ** 2, axis=0)
    z_share = float(axis_sq[2] / max(float(axis_sq.sum()), 1e-30))

    # 2. Exact S_geo via bilinear G_geo (10 x N x N)
    # G_geo_sub shape (10, p, p)
    G_sub = ctx["G_geo"][:, idx, :][:, :, idx]
    sq_geo = np.maximum(np.einsum("ki,mij,kj->km", R, G_sub, R), 0.0)
    L_rms = np.sqrt(sq_geo)
    geo_denom = np.maximum(L_rms.sum(axis=1, keepdims=True), 1e-30)
    S_geo = 100.0 * L_rms / geo_denom  # (K, 10)

    # Worst ventricular wall coverage (% peak across channels + absolute sensitivity floor vs median wall)
    S_vent = S_geo[:, VENT_MASK]  # (K, 8)
    sgeo_vent_peak_per_wall = S_vent.max(axis=0)  # (8,)
    sgeo_vent_min_pct = float(sgeo_vent_peak_per_wall.min())

    wall_abs_norm = np.sqrt(np.sum(sq_geo[:, VENT_MASK], axis=0))  # (8,)
    med_wall_abs = max(float(np.median(wall_abs_norm)), 1e-30)
    sgeo_abs_floor_ratio = float(wall_abs_norm.min() / med_wall_abs)

    # Channel regional specialization (diversity of rows in S_geo)
    K = S_geo.shape[0]
    row_norms = np.maximum(np.linalg.norm(S_geo, axis=1, keepdims=True), 1e-12)
    S_unit = S_geo / row_norms
    if K >= 2:
        cos_mat = S_unit @ S_unit.T
        tri_u = np.triu_indices(K, k=1)
        mean_cos_dist = float(np.mean(1.0 - np.clip(cos_mat[tri_u], -1.0, 1.0)))
    else:
        mean_cos_dist = 0.0

    _, s_sgeo, _ = np.linalg.svd(S_geo, full_matrices=False)
    sg_e = s_sgeo ** 2
    sg_p = sg_e / max(float(sg_e.sum()), 1e-30)
    sg_p = sg_p[sg_p > 1e-15]
    sgeo_eff_rank = float(np.exp(-np.sum(sg_p * np.log(sg_p))))
    sgeo_div_norm = float(
        0.5 * min(sgeo_eff_rank / max(float(min(K, 10)), 1.0), 1.0)
        + 0.5 * min(mean_cos_dist / 0.15, 1.0)
    )

    # Atrial sensitivity (S_geo on RA+LA + P-wave A_energy)
    sgeo_atrial_max = float((S_geo[:, ATRIAL_MASK].sum(axis=1)).max())
    G_pw_sub = ctx["G_dyn_pwave"][:, idx, :][:, :, idx]
    sq_pw = np.maximum(np.einsum("ki,mij,kj->km", R, G_pw_sub, R), 0.0)
    rms_pw = np.sqrt(sq_pw)
    A_pw = 100.0 * rms_pw / np.maximum(rms_pw.sum(axis=1, keepdims=True), 1e-30)
    aenergy_pwave_atrial_max = float((A_pw[:, ATRIAL_MASK].sum(axis=1)).max())

    # 3. Exact Gram-space Inverse Strap -> 8 Ridge fit & held-out evaluation
    C_VV_tr_sub = ctx["C_VV_tr"][idx, :][:, idx]
    G_VV_tr = R @ C_VV_tr_sub @ R.T  # (K, K)
    P_strap = R @ ctx["Yp_nodes"][idx]  # (K, 30)
    mean_beat_energy = float(np.trace(G_VV_tr)) / float(ctx["n_train_beats"])
    probe_energy = max(float(np.sum(P_strap * P_strap)), 1e-30)
    scale_sq = (0.35 * mean_beat_energy) / probe_energy

    gram = G_VV_tr + scale_sq * (P_strap @ P_strap.T)
    reg_scale = max(float(np.trace(gram)) / max(K, 1), 1e-30)
    gram_reg = gram + (ridge_alpha * reg_scale) * np.eye(K, dtype=np.float64)

    C_XV_tr_sub = ctx["C_XV_tr"][:, idx]
    rhs = C_XV_tr_sub @ R.T + scale_sq * (ctx["Xp_8"] @ P_strap.T)  # (8, K)
    try:
        T_inv = np.linalg.solve(gram_reg, rhs.T).T  # (8, K)
    except np.linalg.LinAlgError:
        T_inv = np.linalg.lstsq(gram_reg, rhs.T, rcond=1e-9)[0].T

    C_VV_ho_sub = ctx["C_VV_ho"][idx, :][:, idx]
    Cov_YY_ho = R @ C_VV_ho_sub @ R.T
    Cov_XY_ho = ctx["C_XV_ho"][:, idx] @ R.T
    mean_Y_ho = R @ ctx["mean_V_ho"][idx]

    T_CovY = T_inv @ Cov_YY_ho
    Cov_XhXh = T_CovY @ T_inv.T
    Cov_XXh = Cov_XY_ho @ T_inv.T

    ss_res = float(ctx["tr_XX_ho"] - 2.0 * np.trace(Cov_XXh) + np.trace(Cov_XhXh))
    inv_r2 = 1.0 - ss_res / ctx["ss_tot_X_ho"]

    T_ho = float(ctx["T_ho"])
    mean_Xh = T_inv @ mean_Y_ho
    var_xh = np.maximum(np.diag(Cov_XhXh) / T_ho - mean_Xh ** 2, 1e-24)
    cov_xxh = np.diag(Cov_XXh) / T_ho - ctx["mean_X_ho"] * mean_Xh
    lead_r = cov_xxh / np.sqrt(ctx["var_X_ho"] * var_xh)
    min_lead_r = float(np.min(lead_r))

    ch_rms_mv = np.sqrt(np.maximum(np.diag(Cov_YY_ho) / T_ho, 0.0))
    min_ch_rms_mv = float(np.min(ch_rms_mv))

    return {
        "inv_r2": float(inv_r2),
        "kappa_3d": kappa_3d,
        "eff_rank": eff_rank,
        "z_share": z_share,
        "min_lead_r": min_lead_r,
        "min_ch_rms_mv": min_ch_rms_mv,
        "sgeo_vent_min_pct": sgeo_vent_min_pct,
        "sgeo_abs_floor_ratio": sgeo_abs_floor_ratio,
        "sgeo_eff_rank": sgeo_eff_rank,
        "sgeo_mean_cos_dist": mean_cos_dist,
        "sgeo_div_norm": sgeo_div_norm,
        "sgeo_atrial_max": sgeo_atrial_max,
        "aenergy_pwave_atrial_max": aenergy_pwave_atrial_max,
    }


def _score_objective(m: Dict[str, Any], coords_m: np.ndarray, profile: str) -> float:
    """Scalarize multi-objective metrics for optimization under a specific emphasis profile."""
    inv_score = float(np.clip(m["inv_r2"], -1.0, 1.0))
    kappa_score = 1.0 / (1.0 + m["kappa_3d"] / 5.0)
    rank_score = m["eff_rank"] / 3.0
    z_score = min(m["z_share"] / 0.12, 1.0)
    lead_score = float(np.clip(m["min_lead_r"], -1.0, 1.0))
    rms_score = min(m["min_ch_rms_mv"] / 0.08, 1.0)

    sgeo_floor = 0.5 * min(m["sgeo_vent_min_pct"] / 12.0, 1.0) + 0.5 * min(m["sgeo_abs_floor_ratio"] / 0.55, 1.0)
    sgeo_div = m["sgeo_div_norm"]
    sgeo_atr = 0.5 * min(m["sgeo_atrial_max"] / 20.0, 1.0) + 0.5 * min(m["aenergy_pwave_atrial_max"] / 35.0, 1.0)

    if profile == "balanced":
        return (
            0.28 * inv_score
            + 0.18 * kappa_score
            + 0.09 * rank_score
            + 0.05 * z_score
            + 0.12 * sgeo_floor
            + 0.08 * sgeo_div
            + 0.06 * sgeo_atr
            + 0.07 * lead_score
            + 0.07 * rms_score
        )
    if profile == "max_inv_r2":
        return 0.62 * inv_score + 0.22 * lead_score + 0.08 * kappa_score + 0.08 * rms_score
    if profile == "min_kappa_3d":
        return 0.45 * kappa_score + 0.25 * rank_score + 0.15 * z_score + 0.10 * inv_score + 0.05 * rms_score
    if profile == "max_regional_sgeo":
        return 0.36 * sgeo_floor + 0.28 * sgeo_div + 0.16 * sgeo_atr + 0.12 * inv_score + 0.08 * kappa_score
    if profile == "compact_anterior":
        max_y_cm = float(np.max(coords_m[:, 1]) * 100.0)
        lat_pen = max(0.0, (max_y_cm - (-13.5)) / 5.0)
        return (
            0.28 * inv_score
            + 0.18 * kappa_score
            + 0.09 * rank_score
            + 0.05 * z_score
            + 0.12 * sgeo_floor
            + 0.08 * sgeo_div
            + 0.06 * sgeo_atr
            + 0.07 * lead_score
            + 0.07 * rms_score
            - 0.10 * lat_pen
        )
    raise ValueError(f"Unknown objective profile {profile!r}")


def _best_ref_for_subset(
    idx: np.ndarray,
    ref_mode: str,
    ref_templates: Sequence[Tuple[np.ndarray, Dict[str, Any]]],
    profile: str,
    ctx: Dict[str, Any],
    coords_sub: np.ndarray,
) -> Tuple[float, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Pick the best referencing matrix in ref_templates for node subset idx."""
    best_score = -1e18
    best_R = ref_templates[0][0]
    best_spec = ref_templates[0][1]
    best_m: Dict[str, Any] = {}
    for R, spec in ref_templates:
        m = _eval_fast_candidate(idx, R, ctx)
        sc = _score_objective(m, coords_sub, profile)
        if sc > best_score:
            best_score = sc
            best_R = R
            best_spec = spec
            best_m = m
    return best_score, best_R, best_spec, best_m


def _polish_bipolar_tree_edges(
    idx: np.ndarray,
    edges: Sequence[Tuple[int, int]],
    profile: str,
    ctx: Dict[str, Any],
) -> Tuple[float, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Exhaustive 1-edge swap polish over spanning trees on p pads (esp. helpful for p=6)."""
    p = len(idx)
    cur_edges = list(edges)
    coords_sub = ctx["pts"][idx]
    cur_R = _edges_to_matrix(p, cur_edges)
    cur_m = _eval_fast_candidate(idx, cur_R, ctx)
    cur_score = _score_objective(cur_m, coords_sub, profile)

    all_pairs = [(a, b) for a in range(p) for b in range(a + 1, p)]
    improved = True
    while improved:
        improved = False
        cur_set = {(min(a, b), max(a, b)) for a, b in cur_edges}
        for drop_i in range(len(cur_edges)):
            base_edges = [e for j, e in enumerate(cur_edges) if j != drop_i]
            for cand_edge in all_pairs:
                if cand_edge in cur_set:
                    continue
                trial = base_edges + [cand_edge]
                if not _is_spanning_tree(p, trial):
                    continue
                R_tr = _edges_to_matrix(p, trial)
                m_tr = _eval_fast_candidate(idx, R_tr, ctx)
                sc_tr = _score_objective(m_tr, coords_sub, profile)
                if sc_tr > cur_score + 1e-7:
                    cur_score = sc_tr
                    cur_edges = trial
                    cur_R = R_tr
                    cur_m = m_tr
                    improved = True
                    break
            if improved:
                break
    return cur_score, cur_R, {"pairs": cur_edges}, cur_m


def _optimize_single_cell(
    n_pads: int,
    ref_mode: str,
    n_seeds: int,
    n_restarts: int,
    seed_offset: int,
) -> Dict[str, Any]:
    """Worker routine optimizing one (n_pads, ref_mode) cell across all 5 objective profiles."""
    t0 = time.perf_counter()
    ctx = _WCTX
    N = len(ctx["pts"])
    dist_mat = ctx["dist_mat"]
    min_d = ctx["min_pad_dist_m"]
    rng = np.random.default_rng(20261130 + seed_offset)

    # Full template bank & lightweight inner template subset (for p=5 bipolar_tree speed)
    templates_full = _build_ref_templates(n_pads, ref_mode)
    if ref_mode == "bipolar_tree" and n_pads == 5:
        step = max(1, len(templates_full) // 25)
        templates_inner = templates_full[::step]
    else:
        templates_inner = templates_full

    # Pre-split pools for stratified bilateral + vertical seeding
    right_upper = np.flatnonzero((ctx["pts"][:, 0] < 0) & (ctx["pts"][:, 2] >= 1.140))
    right_lower = np.flatnonzero((ctx["pts"][:, 0] < 0) & (ctx["pts"][:, 2] < 1.140))
    left_upper = np.flatnonzero((ctx["pts"][:, 0] > 0) & (ctx["pts"][:, 2] >= 1.140))
    left_lower = np.flatnonzero((ctx["pts"][:, 0] > 0) & (ctx["pts"][:, 2] < 1.140))
    strata = [arr for arr in (right_upper, right_lower, left_upper, left_lower) if len(arr) > 0]

    valid_subsets: List[np.ndarray] = []
    seen_sets = set()
    attempts = 0
    while len(valid_subsets) < n_seeds and attempts < n_seeds * 12:
        attempts += 1
        if attempts % 2 == 0 and len(strata) >= 4:
            picks = [int(rng.choice(strata[idx_s])) for idx_s in rng.permutation(len(strata))[: min(n_pads, len(strata))]]
            while len(picks) < n_pads:
                picks.append(int(rng.integers(0, N)))
            cand = np.array(sorted(set(picks)), dtype=np.int32)
            if len(cand) != n_pads:
                continue
        else:
            cand = np.sort(rng.choice(N, size=n_pads, replace=False)).astype(np.int32)
        d_sub = dist_mat[cand, :][:, cand]
        np.fill_diagonal(d_sub, 1e9)
        if float(d_sub.min()) < min_d:
            continue
        key = tuple(cand.tolist())
        if key not in seen_sets:
            seen_sets.add(key)
            valid_subsets.append(cand)

    # Evaluate initial seed pool once across inner templates and cache metrics
    # Score under each profile
    profiles = ("balanced", "max_inv_r2", "min_kappa_3d", "max_regional_sgeo", "compact_anterior")
    profile_best_seeds: Dict[str, List[Tuple[float, np.ndarray, np.ndarray, Dict[str, Any]]]] = {
        pr: [] for pr in profiles
    }

    for cand in valid_subsets:
        coords_c = ctx["pts"][cand]
        # Evaluate all inner templates and score across profiles
        template_metrics = [(_eval_fast_candidate(cand, R, ctx), R, spec) for R, spec in templates_inner]
        for pr in profiles:
            best_sc = -1e18
            best_R = templates_inner[0][0]
            best_spec = templates_inner[0][1]
            for m_t, R_t, spec_t in template_metrics:
                sc = _score_objective(m_t, coords_c, pr)
                if sc > best_sc:
                    best_sc = sc
                    best_R = R_t
                    best_spec = spec_t
            profile_best_seeds[pr].append((best_sc, cand, best_R, best_spec))

    # Coordinate exchange + 2-opt kicks per profile
    winners: Dict[str, Dict[str, Any]] = {}
    for pr in profiles:
        ranked = sorted(profile_best_seeds[pr], key=lambda x: x[0], reverse=True)
        # Pick diverse top seeds (at least 2 node differences when possible, else take top n_restarts)
        starts: List[Tuple[float, np.ndarray, np.ndarray, Dict[str, Any]]] = []
        for item in ranked:
            if len(starts) >= n_restarts:
                break
            s_set = set(item[1].tolist())
            if all(len(s_set.symmetric_difference(st[1].tolist())) >= 2 for st in starts[: min(10, len(starts))]):
                starts.append(item)
        if len(starts) < min(n_restarts, len(ranked)):
            used_keys = {tuple(st[1].tolist()) for st in starts}
            for item in ranked:
                if len(starts) >= n_restarts:
                    break
                if tuple(item[1].tolist()) not in used_keys:
                    starts.append(item)
                    used_keys.add(tuple(item[1].tolist()))

        global_best = (-1e18, None, None, None, None)

        def _local_exchange(start_idx: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
            cur_idx = start_idx.copy()
            # Evaluate R across templates once at start and once per outer sweep (10-25x faster)
            cur_sc, cur_R, cur_spec, cur_m = _best_ref_for_subset(
                cur_idx, ref_mode, templates_inner, pr, ctx, ctx["pts"][cur_idx]
            )
            for _ in range(10):
                changed = False
                for pos in range(n_pads):
                    others = np.delete(cur_idx, pos)
                    min_other_d = dist_mat[:, others].min(axis=1)
                    valid_cands = np.flatnonzero(min_other_d >= min_d)
                    for nid in valid_cands:
                        if nid == cur_idx[pos] or nid in others:
                            continue
                        trial = cur_idx.copy()
                        trial[pos] = nid
                        m_tr = _eval_fast_candidate(trial, cur_R, ctx)
                        sc = _score_objective(m_tr, ctx["pts"][trial], pr)
                        if sc > cur_sc + 1e-6:
                            cur_sc, cur_idx, cur_m = sc, np.sort(trial), m_tr
                            # Re-optimize R after accepting a better node set
                            cur_sc, cur_R, cur_spec, cur_m = _best_ref_for_subset(
                                cur_idx, ref_mode, templates_inner, pr, ctx, ctx["pts"][cur_idx]
                            )
                            changed = True
                            break
                    if changed:
                        break
                if not changed:
                    break
            return cur_sc, cur_idx, cur_R, cur_spec, cur_m

        for _, st_idx, _, _ in starts:
            sc1, idx1, R1, sp1, m1 = _local_exchange(st_idx)
            # Small 2-pad escape kick on top candidates
            for _kick in range(2):
                kick_idx = idx1.copy()
                drop_positions = rng.choice(n_pads, size=min(2, n_pads), replace=False)
                kept = np.delete(kick_idx, drop_positions)
                avail = np.flatnonzero(dist_mat[:, kept].min(axis=1) >= min_d)
                avail = np.array([a for a in avail if a not in kept], dtype=np.int32)
                if len(avail) >= len(drop_positions):
                    new_adds: List[int] = []
                    for a in rng.permutation(avail):
                        if all(dist_mat[a, prev] >= min_d for prev in np.concatenate([kept, new_adds]).astype(int)):
                            new_adds.append(int(a))
                            if len(new_adds) == len(drop_positions):
                                break
                    if len(new_adds) == len(drop_positions):
                        sc_k, idx_k, R_k, sp_k, m_k = _local_exchange(
                            np.sort(np.concatenate([kept, new_adds]).astype(np.int32))
                        )
                        if sc_k > sc1 + 1e-6:
                            sc1, idx1, R1, sp1, m1 = sc_k, idx_k, R_k, sp_k, m_k
            if sc1 > global_best[0]:
                global_best = (sc1, idx1, R1, sp1, m1)

        # Full exact referencing polish on best subset
        b_sc, b_idx, b_R, b_sp, b_m = global_best
        assert b_idx is not None
        if ref_mode == "bipolar_tree" and n_pads == 5:
            b_sc, b_R, b_sp, b_m = _best_ref_for_subset(
                b_idx, ref_mode, templates_full, pr, ctx, ctx["pts"][b_idx]
            )
        elif ref_mode == "bipolar_tree" and n_pads == 6:
            b_sc, b_R, b_sp, b_m = _polish_bipolar_tree_edges(b_idx, b_sp["pairs"], pr, ctx)

        # Reorder selected pads anatomically E1 (Right) -> Ep (Left)
        coords_raw = ctx["pts"][b_idx]
        perm = _canonical_pad_order(coords_raw)
        ord_pool_idx = b_idx[perm]
        ord_coords = ctx["pts"][ord_pool_idx]
        ord_R, ord_spec, ord_ch_names = _apply_node_order_to_ref(perm, ref_mode, b_sp, ord_coords)
        ord_m = _eval_fast_candidate(ord_pool_idx, ord_R, ctx)

        winners[pr] = {
            "n_pads": n_pads,
            "ref_mode": ref_mode,
            "profile": pr,
            "score": float(b_sc),
            "pool_indices": ord_pool_idx.tolist(),
            "skin_node_ids": ctx["skin_ids"][ord_pool_idx].tolist(),
            "coords_m": ord_coords.tolist(),
            "ref_spec": ord_spec,
            "channel_names": list(ord_ch_names),
            "R_ref": ord_R.tolist(),
            "fast_metrics": ord_m,
        }

    return {
        "cell": f"{n_pads}pad_{ref_mode}",
        "n_pads": n_pads,
        "ref_mode": ref_mode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "winners": winners,
    }


def _evaluate_noise_stress(
    Y_ho_clean: np.ndarray,
    V_unip_ho_clean: np.ndarray,
    R_ref: np.ndarray,
    X_ho_true: np.ndarray,
    T_strap_to_8: np.ndarray,
    noise_gen: Optional[NSTDBNoiseGenerator],
    n_seeds: int = 5,
) -> Dict[str, Any]:
    """Evaluate per-channel nstdb noise and physical pre-referencing per-pad noise."""
    if noise_gen is None:
        return {"available": False}

    # Note: X_ho_true and Y_ho_clean concatenate 5 heldout 1-s beats -> process in 500-sample chunks
    n_chan, total_t = Y_ho_clean.shape
    n_pads = V_unip_ho_clean.shape[0]
    med_pad_rms = float(np.median(np.sqrt(np.mean(V_unip_ho_clean ** 2, axis=1))))

    def _run_ch_snr(snr_db: float) -> Dict[str, float]:
        inv_r2s, min_rs, glob_rs = [], [], []
        for seed in range(n_seeds):
            Y_noisy = np.zeros_like(Y_ho_clean)
            for b0 in range(0, total_t, 500):
                b1 = min(b0 + 500, total_t)
                Y_noisy[:, b0:b1] = noise_gen.apply_noise(
                    Y_ho_clean[:, b0:b1], fs=500.0, clean=False, snr_db=snr_db, seed=100 * seed + b0
                )
            X_hat = T_strap_to_8 @ Y_noisy
            r2, _ = _evaluate_prediction_metrics(X_ho_true, X_hat)
            lead_rs = [
                float(np.corrcoef(X_ho_true[i], X_hat[i])[0, 1]) if np.std(X_hat[i]) > 1e-12 else 0.0
                for i in range(8)
            ]
            glob_r = float(np.corrcoef(X_ho_true.ravel(), X_hat.ravel())[0, 1])
            inv_r2s.append(r2)
            min_rs.append(min(lead_rs))
            glob_rs.append(glob_r)
        return {
            "inv_r2": round(float(np.mean(inv_r2s)), 4),
            "min_lead_r": round(float(np.mean(min_rs)), 4),
            "global_r": round(float(np.mean(glob_rs)), 4),
        }

    def _run_pad_snr(snr_db: float) -> Dict[str, float]:
        inv_r2s, min_rs, glob_rs = [], [], []
        for seed in range(n_seeds):
            Y_noisy = np.zeros_like(Y_ho_clean)
            for b0 in range(0, total_t, 500):
                b1 = min(b0 + 500, total_t)
                pad_n = noise_gen.apply_noise(
                    np.zeros((n_pads, b1 - b0), dtype=np.float64),
                    fs=500.0,
                    clean=False,
                    snr_db=snr_db,
                    seed=500 * seed + b0,
                    reference_rms=med_pad_rms,
                )
                Y_noisy[:, b0:b1] = Y_ho_clean[:, b0:b1] + (R_ref @ pad_n)
            X_hat = T_strap_to_8 @ Y_noisy
            r2, _ = _evaluate_prediction_metrics(X_ho_true, X_hat)
            lead_rs = [
                float(np.corrcoef(X_ho_true[i], X_hat[i])[0, 1]) if np.std(X_hat[i]) > 1e-12 else 0.0
                for i in range(8)
            ]
            glob_r = float(np.corrcoef(X_ho_true.ravel(), X_hat.ravel())[0, 1])
            inv_r2s.append(r2)
            min_rs.append(min(lead_rs))
            glob_rs.append(glob_r)
        return {
            "inv_r2": round(float(np.mean(inv_r2s)), 4),
            "min_lead_r": round(float(np.mean(min_rs)), 4),
            "global_r": round(float(np.mean(glob_rs)), 4),
        }

    return {
        "available": True,
        "per_channel_snr": {f"{s}dB": _run_ch_snr(float(s)) for s in (24, 18, 12, 6)},
        "per_pad_snr": {f"{s}dB": _run_pad_snr(float(s)) for s in (18, 12)},
    }


def _run_external_validation_for_finalists(
    sim_root: Path,
    frame0: Dict[str, Any],
    L_12_reg: np.ndarray,
    L_12_vent: np.ndarray,
    std12_mv: Dict[str, np.ndarray],
    finalists: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Evaluate all finalist layouts & baselines on Bratislava 2026 and KIT-20-PVC."""
    # Precompute V1..V6 zero-shot operators from BodyParts3D
    L_v6_reg = L_12_reg[6:, :, :] - L_12_reg[6:, :, :].mean(axis=0, keepdims=True)
    L_v6_vent = L_12_vent[6:, :] - L_12_vent[6:, :].mean(axis=0, keepdims=True)
    X_v6_probes = L_v6_reg.reshape(6, -1)
    X_v6_train = [
        std12_mv[k][6:, :] - std12_mv[k][6:, :].mean(axis=0, keepdims=True)
        for k in DEFAULT_TRAIN_PATHOLOGIES
    ]

    v6_ops: Dict[str, Dict[str, np.ndarray]] = {}
    for fin in finalists:
        from src.clinical_transfer import _fit_ridge_with_loo_cv

        Y_train = [fin["_waveforms_mv"][k] for k in DEFAULT_TRAIN_PATHOLOGIES]
        Y_probes = fin["_bridge"].L_strap_reg.reshape(len(fin["channel_names"]), -1)
        T_fem_v6, _ = _fit_ridge_with_loo_cv(X_v6_train, Y_train, X_v6_probes, Y_probes)
        T_probes_ui_v6 = _solve_ridge(X_v6_probes, Y_probes, alpha=1e-2)
        T_dipole_v6 = fin["_bridge"].L_strap_vent @ _regularized_pinv_dipole(L_v6_vent)
        v6_ops[fin["id"]] = {
            "T_fem_v6": T_fem_v6,
            "T_probes_ui_v6": T_probes_ui_v6,
            "T_dipole_v6": T_dipole_v6,
        }

    tier3_dir = sim_root / "meshes" / "tier3_datasets"
    brat_dir = tier3_dir / "bratislava_2026_challenge"
    kit_dir = tier3_dir / "kit"

    # 1. Bratislava 2026 (13 humans)
    brat_out: Dict[str, Any] = {"available": False, "layouts": {}}
    if brat_dir.exists() and (brat_dir / "AllTrainingSignals.zip").exists():
        print("\n=== External Validation A: Bratislava 2026 (13 Real Humans) ===")
        prec_targets_0 = np.array(
            [STANDARD_9_ELECTRODE_TARGETS[nm] for nm in ("V1", "V2", "V3", "V4", "V5", "V6")],
            dtype=np.float64,
        )
        pairs = [
            ("Train", brat_dir / "AllTrainingSignals.zip", brat_dir / "TrainingGeometries.zip"),
            ("Test", brat_dir / "Bratislava-TestingData.zip", brat_dir / "Bratislava-TestingGeometries.zip"),
        ]
        patients: List[Dict[str, Any]] = []
        for split_name, sig_zip, geo_zip in pairs:
            with zipfile.ZipFile(sig_zip) as zs, zipfile.ZipFile(geo_zip) as zg:
                pids = sorted({n.split("-")[0] for n in zs.namelist() if n.endswith("-ts.mat")})
                for pid in pids:
                    ts = sio.loadmat(io.BytesIO(zs.read(f"{pid}-ts.mat")), simplify_cells=True)["ts"]
                    ecg = sio.loadmat(io.BytesIO(zs.read(f"{pid}-ecg.mat")), simplify_cells=True)["ts"]
                    torso_mat = sio.loadmat(io.BytesIO(zg.read(f"{pid}_torso.mat")), simplify_cells=True)["torso"]
                    epi_mat = sio.loadmat(io.BytesIO(zg.read(f"{pid}_Epi.mat")), simplify_cells=True)
                    ek = [k for k in epi_mat if not k.startswith("__")][0]

                    nodes_m = np.asarray(torso_mat["node"], dtype=np.float64) * 1e-3
                    ll = np.asarray(torso_mat["leadlinks"], dtype=np.int64).ravel() - 1
                    vest_coords_m = nodes_m[ll]
                    hctr_m = np.asarray(epi_mat[ek]["node"], dtype=np.float64).mean(axis=0) * 1e-3
                    frame_p = _compute_thorax_frame(nodes_m, hctr_m)

                    pv = _baseline_correct(np.asarray(ts["potvals"], dtype=np.float64), edge_frac=0.10)
                    pv_car = pv - pv.mean(axis=0, keepdims=True)
                    ev = _baseline_correct(np.asarray(ecg["potvals"], dtype=np.float64), edge_frac=0.10)
                    lbl_idx = {str(lbl).strip(): i for i, lbl in enumerate(ecg["leadlabels"])}

                    v16_q = _map_coords_anatomical(prec_targets_0, frame0, frame_p)
                    W_v16, _ = _build_idw_interp_matrix(v16_q, vest_coords_m)
                    V16 = W_v16 @ pv_car
                    E_8 = np.vstack([ev[lbl_idx["I"]], ev[lbl_idx["II"]], V16])

                    strap_Y: Dict[str, np.ndarray] = {}
                    dists_mm: Dict[str, List[float]] = {}
                    for fin in finalists:
                        q_st = _map_coords_anatomical(np.asarray(fin["coords_m"]), frame0, frame_p)
                        W_st, d_st = _build_idw_interp_matrix(q_st, vest_coords_m)
                        # Common average on pv first guarantees zero CMS offset even on any R_ref
                        strap_Y[fin["id"]] = np.asarray(fin["R_ref"]) @ (W_st @ pv_car)
                        dists_mm[fin["id"]] = (d_st * 1000.0).tolist()

                    patients.append({"pid": pid, "split": split_name, "E_8": E_8, "strap_Y": strap_Y, "dists_mm": dists_mm})

        brat_out["available"] = True
        brat_out["n_patients"] = len(patients)
        E_list = [p["E_8"] for p in patients]
        for fin in finalists:
            fid = fin["id"]
            bridge = fin["_bridge"]
            T_probes_ui_8 = fin["_T_probes_ui_8"]
            Y_list = [p["strap_Y"][fid] for p in patients]
            fem_ms, pui_ms, dip_ms, lopo_inv_ms = [], [], [], []
            all_d = []
            for idx_p, pat in enumerate(patients):
                Ep = pat["E_8"]
                Yp = pat["strap_Y"][fid]
                all_d.extend(pat["dists_mm"][fid])

                mf = _eval_pred(Yp, bridge.T_fem_8 @ Ep)
                mf["pid"] = pat["pid"]
                fem_ms.append(mf)

                mp = _eval_pred(Yp, T_probes_ui_8 @ Ep)
                mp["pid"] = pat["pid"]
                pui_ms.append(mp)

                md = _eval_pred(Yp, bridge.T_dipole_8 @ Ep)
                md["pid"] = pat["pid"]
                dip_ms.append(md)

                T_inv, _ = _lopo_tune_and_fit_ridge(
                    [y for i, y in enumerate(Y_list) if i != idx_p],
                    [e for i, e in enumerate(E_list) if i != idx_p],
                )
                mi = _eval_pred(Ep, T_inv @ Yp)
                mi["pid"] = pat["pid"]
                lopo_inv_ms.append(mi)

            fem_macro, fem_per_ch = _summarize_channel_stats(fem_ms, fin["channel_names"])
            inv_macro, inv_per_lead = _summarize_channel_stats(lopo_inv_ms, INDEPENDENT_8_LEADS)
            brat_out["layouts"][fid] = {
                "median_pad_vest_dist_mm": round(float(np.median(all_d)), 2),
                "max_pad_vest_dist_mm": round(float(np.max(all_d)), 2),
                "zero_shot_fem": {
                    "mean_r": round(float(np.mean([m["pearson_r_global"] for m in fem_ms])), 4),
                    "mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in fem_ms])), 4),
                    **fem_macro,
                    "per_channel_summary": fem_per_ch,
                },
                "zero_shot_probes_ui": {
                    "mean_r": round(float(np.mean([m["pearson_r_global"] for m in pui_ms])), 4),
                    "mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in pui_ms])), 4),
                },
                "zero_shot_dipole": {
                    "mean_r": round(float(np.mean([m["pearson_r_global"] for m in dip_ms])), 4),
                    "mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in dip_ms])), 4),
                },
                "lopo_inverse_strap_to_8": {
                    "mean_r": round(float(np.mean([m["pearson_r_global"] for m in lopo_inv_ms])), 4),
                    "mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in lopo_inv_ms])), 4),
                    "median_r2_raw": round(float(np.median([m["r2_raw"] for m in lopo_inv_ms])), 4),
                    "min_patient_r2_raw": round(float(np.min([m["r2_raw"] for m in lopo_inv_ms])), 4),
                    **inv_macro,
                    "per_lead_summary": inv_per_lead,
                },
            }
            print(
                f"  [{fid}] LOPO_inv R2={brat_out['layouts'][fid]['lopo_inverse_strap_to_8']['mean_r2_raw']:.4f} "
                f"(Q25_lead_r={inv_macro['unweighted_q25_r']:.3f}, min_lead_r={inv_macro['unweighted_min_r']:.3f}) | "
                f"ProbesUI_fwd r={brat_out['layouts'][fid]['zero_shot_probes_ui']['mean_r']:.3f}"
            )

    # 2. KIT Simulation (8 pacing runs, 163 electrodes)
    kit_sim_out: Dict[str, Any] = {"available": False, "layouts": {}}
    kit_clin_out: Dict[str, Any] = {"available": False, "layouts": {}}
    clin_zip = kit_dir / "KIT-20-PVC_Clinical_1906-10-30.zip"
    sim_zip = kit_dir / "KIT-20-PVC_Simulation-1906-10-30_EP_EndoEpi.zip"
    if clin_zip.exists() and sim_zip.exists():
        print("\n=== External Validation B: KIT-20-PVC Simulation (8 Pacing Origins) ===")
        with zipfile.ZipFile(clin_zip) as zc:
            tg_m = np.asarray(
                sio.loadmat(io.BytesIO(zc.read("Meshes/torso_geom.mat")), simplify_cells=True)["torso_geom"]["node"],
                dtype=np.float64,
            ) * 1e-3
            hg_m = np.asarray(
                sio.loadmat(io.BytesIO(zc.read("Meshes/heart_geom.mat")), simplify_cells=True)["heart_geom"]["node"],
                dtype=np.float64,
            ) * 1e-3
        frame_kit = _compute_thorax_frame(tg_m, hg_m.mean(axis=0))

        pref = "KIT-20-PVC_Simulation-1906-10-30_EP_EndoEpi/"
        with zipfile.ZipFile(sim_zip) as zs:
            ep_sim_m = np.loadtxt(io.StringIO(zs.read(pref + "Registration/electrode_positions.txt").decode("utf-8"))) * 1e-3
            names9 = ("RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6")
            q9 = _map_coords_anatomical(np.array([STANDARD_9_ELECTRODE_TARGETS[n] for n in names9]), frame0, frame_kit)
            W9, _ = _build_idw_interp_matrix(q9, ep_sim_m)
            M_8 = build_standard_12lead_channel_matrix(names9)[[0, 1, 6, 7, 8, 9, 10, 11], :]

            W_straps: Dict[str, np.ndarray] = {}
            d_straps: Dict[str, List[float]] = {}
            for fin in finalists:
                qs = _map_coords_anatomical(np.asarray(fin["coords_m"]), frame0, frame_kit)
                Ws, ds = _build_idw_interp_matrix(qs, ep_sim_m)
                W_straps[fin["id"]] = Ws
                d_straps[fin["id"]] = (ds * 1000.0).tolist()

            sim_files = sorted(
                n for n in zs.namelist()
                if "/Simulation_Runs-BSPM/" in n and n.endswith(".mat") and "__MACOSX" not in n
            )
            runs = []
            for fn in sim_files:
                site = fn.split("/")[-1].replace("Simulation_", "").replace(".mat", "")
                d = sio.loadmat(io.BytesIO(zs.read(fn)), struct_as_record=False, squeeze_me=True)
                k_obj = [kk for kk in d if not kk.startswith("__")][0]
                pv = _baseline_correct(np.asarray(d[k_obj].potvals, dtype=np.float64), edge_frac=0.05)
                pv_car = pv - pv.mean(axis=0, keepdims=True)
                E_8 = M_8 @ (W9 @ pv)
                sY = {fin["id"]: np.asarray(fin["R_ref"]) @ (W_straps[fin["id"]] @ pv_car) for fin in finalists}
                runs.append({"site": site, "E_8": E_8, "strap_Y": sY})

        kit_sim_out["available"] = True
        kit_sim_out["n_sites"] = len(runs)
        E_list = [r["E_8"] for r in runs]
        for fin in finalists:
            fid = fin["id"]
            Y_list = [r["strap_Y"][fid] for r in runs]
            fem_rs, pui_rs, loso_inv = [], [], []
            for idx_r, r in enumerate(runs):
                mf = _eval_pred(r["strap_Y"][fid], fin["_bridge"].T_fem_8 @ r["E_8"])
                fem_rs.append(mf)
                mp = _eval_pred(r["strap_Y"][fid], fin["_T_probes_ui_8"] @ r["E_8"])
                pui_rs.append(mp)
                T_loso, _ = _lopo_tune_and_fit_ridge(
                    [y for i, y in enumerate(Y_list) if i != idx_r],
                    [e for i, e in enumerate(E_list) if i != idx_r],
                )
                mi = _eval_pred(r["E_8"], T_loso @ r["strap_Y"][fid])
                mi["site"] = r["site"]
                loso_inv.append(mi)

            inv_macro, inv_per_lead = _summarize_channel_stats(loso_inv, INDEPENDENT_8_LEADS)
            kit_sim_out["layouts"][fid] = {
                "median_pad_vest_dist_mm": round(float(np.median(d_straps[fid])), 2),
                "max_pad_vest_dist_mm": round(float(np.max(d_straps[fid])), 2),
                "fem_mean_r": round(float(np.mean([m["pearson_r_global"] for m in fem_rs])), 4),
                "fem_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in fem_rs])), 4),
                "probes_ui_mean_r": round(float(np.mean([m["pearson_r_global"] for m in pui_rs])), 4),
                "loso_inv_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in loso_inv])), 4),
                "loso_inv_min_site_r2_raw": round(float(np.min([m["r2_raw"] for m in loso_inv])), 4),
                "loso_inv_mean_r": round(float(np.mean([m["pearson_r_global"] for m in loso_inv])), 4),
                **inv_macro,
                "per_site_r2_raw": {m["site"]: round(float(m["r2_raw"]), 4) for m in loso_inv},
                "per_lead_summary": inv_per_lead,
            }
            print(
                f"  [{fid}] LOSO_inv R2={kit_sim_out['layouts'][fid]['loso_inv_mean_r2_raw']:.4f} "
                f"(min_site={kit_sim_out['layouts'][fid]['loso_inv_min_site_r2_raw']:.3f}) | "
                f"FEM_fwd r={kit_sim_out['layouts'][fid]['fem_mean_r']:.3f}"
            )

        # 3. KIT Clinical Subject 20 (39 pacing/PVC runs, 63-electrode anterior patch)
        print("\n=== External Validation C: KIT Clinical Subject 20 (39 Runs, 63-Electrode Anterior Patch) ===")
        v6_targets_0 = np.array([STANDARD_9_ELECTRODE_TARGETS[n] for n in ("V1", "V2", "V3", "V4", "V5", "V6")])
        with zipfile.ZipFile(clin_zip) as zc:
            ep_clin_m = np.asarray(
                sio.loadmat(io.BytesIO(zc.read("Meshes/electrode_positions.mat")), simplify_cells=True)["electrode_positions"]["node"],
                dtype=np.float64,
            ) * 1e-3
            q_v6 = _map_coords_anatomical(v6_targets_0, frame0, frame_kit)
            W_v6, _ = _build_idw_interp_matrix(q_v6, ep_clin_m)

            W_st_c: Dict[str, np.ndarray] = {}
            d_st_c: Dict[str, List[float]] = {}
            for fin in finalists:
                qs = _map_coords_anatomical(np.asarray(fin["coords_m"]), frame0, frame_kit)
                Ws, ds = _build_idw_interp_matrix(qs, ep_clin_m)
                W_st_c[fin["id"]] = Ws
                d_st_c[fin["id"]] = (ds * 1000.0).tolist()

            run_files = sorted(n for n in zc.namelist() if n.startswith("Interventions/") and n.endswith(".mat"))
            c_runs = []
            for fn in run_files:
                group = fn.split("/")[1]
                bspm = sio.loadmat(io.BytesIO(zc.read(fn)), struct_as_record=False, squeeze_me=True)["bspm"]
                pv = _baseline_correct(np.asarray(bspm.potvals, dtype=np.float64), edge_frac=0.05)
                v6 = W_v6 @ pv
                X_v6 = v6 - v6.mean(axis=0, keepdims=True)
                sY = {fin["id"]: np.asarray(fin["R_ref"]) @ (W_st_c[fin["id"]] @ pv) for fin in finalists}
                c_runs.append({"group": group, "X_v6": X_v6, "strap_Y": sY})

        kit_clin_out["available"] = True
        kit_clin_out["n_runs"] = len(c_runs)
        groups = sorted({r["group"] for r in c_runs})
        for fin in finalists:
            fid = fin["id"]
            ops = v6_ops[fid]
            fem_rs, pui_rs, loso_inv = [], [], []
            for g in groups:
                tr_r = [r for r in c_runs if r["group"] != g]
                te_r = [r for r in c_runs if r["group"] == g]
                by_g: Dict[str, List[int]] = {}
                for i, rr in enumerate(tr_r):
                    by_g.setdefault(rr["group"], []).append(i)
                X_f = [np.hstack([tr_r[i]["X_v6"] for i in idxs]) for idxs in by_g.values()]
                Y_f = [np.hstack([tr_r[i]["strap_Y"][fid] for i in idxs]) for idxs in by_g.values()]
                T_loso_inv, _ = _lopo_tune_and_fit_ridge(Y_f, X_f)
                for r in te_r:
                    Yt = r["strap_Y"][fid]
                    Xr = r["X_v6"]
                    fem_rs.append(_eval_pred(Yt, ops["T_fem_v6"] @ Xr))
                    pui_rs.append(_eval_pred(Yt, ops["T_probes_ui_v6"] @ Xr))
                    loso_inv.append(_eval_pred(Xr, T_loso_inv @ Yt))

            med_d = round(float(np.median(d_st_c[fid])), 2)
            max_d = round(float(np.max(d_st_c[fid])), 2)
            kit_clin_out["layouts"][fid] = {
                "median_pad_patch_dist_mm": med_d,
                "max_pad_patch_dist_mm": max_d,
                "extrapolation_warning": bool(max_d > 30.0),
                "fem_v6_mean_r": round(float(np.mean([m["pearson_r_global"] for m in fem_rs])), 4),
                "probes_ui_v6_mean_r": round(float(np.mean([m["pearson_r_global"] for m in pui_rs])), 4),
                "loso_inv_v6_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in loso_inv])), 4),
                "loso_inv_v6_mean_r": round(float(np.mean([m["pearson_r_global"] for m in loso_inv])), 4),
            }

    return brat_out, kit_sim_out, kit_clin_out


def _make_figures(results: Dict[str, Any], out_dir: Path) -> None:
    """Generate 4 summary figures visualizing allowed zone, Pareto scaling, S_geo/A_energy, and robustness."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pts_allowed = np.asarray(results["allowed_pool_coords_cm"], dtype=np.float64)
    finalists = results["finalists"]

    # Pick balanced winners by cell + overall best 4, 5, 6 pad layouts + baseline
    balanced = [f for f in finalists if f["category"] == "cell_balanced"]
    baselines = [f for f in finalists if f["category"] == "baseline"]

    def _best_for_pads(p: int) -> Dict[str, Any]:
        # Compare full-rank (K >= p-1) layouts in visual showcase rather than reduced-DOF disjoint pairings
        cands = [f for f in balanced if f["n_pads"] == p and f["ref_mode"] != "bipolar_disjoint"]
        if not cands:
            cands = [f for f in balanced if f["n_pads"] == p]
        return max(cands, key=lambda f: f["fast_score_balanced"])

    best4 = _best_for_pads(4)
    best5 = _best_for_pads(5)
    best6 = _best_for_pads(6)
    base_shared = baselines[0] if baselines else best4

    # --- Figure 1: Allowed Zone Geometry & Top Layouts ---
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    colors = {4: "#2a9d8f", 5: "#e76f51", 6: "#1d3557"}

    # Panel 1: Anterior X vs Z
    ax = axes[0]
    ax.axvspan(-3.5, 3.5, color="#e63946", alpha=0.14, label="Sternum/Pectus Excl. (|X|<3.5 cm)")
    ax.axhspan(111.0, 117.0, color="#a8dadc", alpha=0.18, label="Belt Z=[111, 117] cm")
    ax.scatter(pts_allowed[:, 0], pts_allowed[:, 2], s=18, c="#778da9", alpha=0.55, label="Allowed Skin Grid (87)")
    pad_label_offsets = {4: (-11, 5), 5: (4, 4), 6: (4, -10)}
    for f, lbl, mk in ((best4, "Best 4-Pad", "o"), (best5, "Best 5-Pad", "s"), (best6, "Best 6-Pad", "^")):
        c = np.asarray(f["coords_cm"])
        ax.scatter(c[:, 0], c[:, 2], s=75, c=colors[f["n_pads"]], marker=mk, edgecolors="k", lw=0.8, label=f"{lbl} ({f['ref_mode']})", zorder=5)
        ox, oy = pad_label_offsets[f["n_pads"]]
        for i, row in enumerate(c):
            ax.annotate(f"E{i+1}", (row[0], row[2]), xytext=(ox, oy), textcoords="offset points", fontsize=7.0, fontweight="bold", color=colors[f["n_pads"]])
    bc = np.asarray(base_shared["coords_cm"])
    ax.scatter(bc[:, 0], bc[:, 2], s=65, facecolors="none", edgecolors="#e63946", lw=1.6, marker="D", label="Old Sub-Pec Baseline (E2 in excl.)", zorder=6)
    ax.set_xlabel("X: Right (-)  <--->  Left (+)  [cm]")
    ax.set_ylabel("Z: Height [cm]")
    ax.set_title("Anterior Chest View (Pectus Clearance)", fontweight="bold")
    ax.set_xlim(-18.5, 18.5)
    ax.set_ylim(109.5, 118.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="lower left", framealpha=0.92)

    # Panel 2: Top-down Transverse X vs Y
    ax = axes[1]
    ax.axhspan(-9.5, 5.0, color="#adb5bd", alpha=0.28, label="Back Excluded (Y > -9.5 cm)")
    ax.axvspan(-3.5, 3.5, ymin=0.0, ymax=0.58, color="#e63946", alpha=0.14)
    ax.scatter(pts_allowed[:, 0], pts_allowed[:, 1], s=18, c="#778da9", alpha=0.55)
    for f, lbl, mk in ((best4, "Best 4-Pad", "o"), (best5, "Best 5-Pad", "s"), (best6, "Best 6-Pad", "^")):
        c = np.asarray(f["coords_cm"])
        ax.scatter(c[:, 0], c[:, 1], s=75, c=colors[f["n_pads"]], marker=mk, edgecolors="k", lw=0.8, zorder=5)
    ax.scatter(bc[:, 0], bc[:, 1], s=65, facecolors="none", edgecolors="#e63946", lw=1.6, marker="D", zorder=6)
    ax.axhline(-9.5, color="#495057", ls="--", lw=1.1)
    ax.set_xlabel("X: Right (-)  <--->  Left (+)  [cm]")
    ax.set_ylabel("Y: Front (-22)  <--->  Back (+3)  [cm]")
    ax.set_title("Top-Down Cross-Section (No Back Pads)", fontweight="bold")
    ax.set_xlim(-18.5, 18.5)
    ax.set_ylim(-23.5, 4.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)

    # Panel 3: Unwrapped Azimuth vs Z
    ax = axes[2]
    az_pool = np.degrees(np.arctan2(pts_allowed[:, 0], np.maximum(-(pts_allowed[:, 1] - (-9.5)), 1e-2)))
    ax.scatter(az_pool, pts_allowed[:, 2], s=18, c="#778da9", alpha=0.55)
    for f, mk in ((best4, "o"), (best5, "s"), (best6, "^")):
        c = np.asarray(f["coords_cm"])
        az_c = np.degrees(np.arctan2(c[:, 0], np.maximum(-(c[:, 1] - (-9.5)), 1e-2)))
        ax.scatter(az_c, c[:, 2], s=75, c=colors[f["n_pads"]], marker=mk, edgecolors="k", lw=0.8, zorder=5)
        for a_i, b_i in f.get("ref_spec", {}).get("pairs", []):
            ax.plot([az_c[a_i], az_c[b_i]], [c[a_i, 2], c[b_i, 2]], color=colors[f["n_pads"]], lw=1.4, alpha=0.7)
    ax.axvline(-15.5, color="#e63946", ls=":", lw=1.0)
    ax.axvline(15.5, color="#e63946", ls=":", lw=1.0)
    ax.set_xlabel("Thoracic Azimuth [deg] (-90=Right Flank, 0=Sternum, +90=Left Flank)")
    ax.set_ylabel("Z: Height [cm]")
    ax.set_title("Unwrapped Belt Span & Differential Wiring", fontweight="bold")
    ax.set_xlim(-95, 95)
    ax.set_ylim(109.5, 118.5)
    ax.grid(alpha=0.25)

    fig.suptitle("Sub-Pectoral Belt Envelope (Z = 114 +/- 3 cm, |X| >= 3.5 cm, Y <= -9.5 cm) & Winning Layouts", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig1_allowed_zone_and_top_layouts.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Pad Count x Referencing Mode Pareto Comparison ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6))
    labels = [f"{f['n_pads']}P\n{f['ref_mode']}" for f in balanced] + [b["short_label"] for b in baselines]
    rows_plot = balanced + baselines
    x = np.arange(len(rows_plot))
    bar_cols = [colors.get(f["n_pads"], "#457b9d") if f["category"] == "cell_balanced" else "#adb5bd" for f in rows_plot]

    ax = axes[0, 0]
    vals_sim = [r["exact_sim"]["heldout_inverse_r2"] for r in rows_plot]
    vals_brat = [
        results["external_bratislava"]["layouts"].get(r["id"], {}).get("lopo_inverse_strap_to_8", {}).get("mean_r2_raw", np.nan)
        for r in rows_plot
    ]
    w = 0.38
    ax.bar(x - w / 2, vals_sim, w, color="#1d3557", label="BodyParts3D Held-Out Inv R2")
    ax.bar(x + w / 2, vals_brat, w, color="#2a9d8f", label="Bratislava 2026 LOPO Inv R2 (13 humans)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=25)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Inverse 8-Lead R^2")
    ax.set_title("8-Lead Reconstruction Accuracy by Pad Count & Referencing", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2)

    ax = axes[0, 1]
    kappas = [r["exact_sim"]["kappa_3d"] for r in rows_plot]
    k_plot = [min(k, 17.5) for k in kappas]
    ax.bar(x, k_plot, color=bar_cols, edgecolor="k", lw=0.6)
    for xi, (kv, kp) in enumerate(zip(kappas, k_plot)):
        if kv > 18.0:
            ax.text(
                xi,
                16.6,
                "2D only\n(rank 2)",
                ha="center",
                va="center",
                fontsize=6.5,
                color="#e63946",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#e63946", lw=0.6, alpha=0.92),
            )
        else:
            ax.text(xi, kp + 0.35, f"{kv:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(6.0, color="#2a9d8f", ls="--", lw=1.1, label="Green target (< 6.0)")
    ax.axhline(15.0, color="#e63946", ls="--", lw=1.1, label="Red limit (15.0)")
    ax.set_ylim(0.0, 20.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=25)
    ax.set_ylabel("kappa_3D (lower is better; clipped at 17.5)")
    ax.set_title("3D Dipole Conditioning (kappa_3D)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right")

    ax = axes[1, 0]
    sg_floor = [r["regional"]["sgeo_vent_min_pct"] for r in rows_plot]
    sg_atr = [r["regional"]["sgeo_atrial_max_pct"] for r in rows_plot]
    ax.bar(x - w / 2, sg_floor, w, color="#e76f51", label="Worst Ventricular Wall Peak S_geo (%)")
    ax.bar(x + w / 2, sg_atr, w, color="#e9c46a", label="Max Atrial (RA+LA) S_geo (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=25)
    ax.set_ylabel("S_geo Sensitivity (%)")
    ax.set_title("Regional Cardiac Coverage (S_geo Floor & Atrial View)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2)

    ax = axes[1, 1]
    k_vals_3d = []
    scatter_offsets = {
        "4pad_shared_ref_balanced": (5, 2),
        "4pad_bipolar_tree_balanced": (-48, 5),
        "4pad_avg_ref_balanced": (5, -8),
        "5pad_shared_ref_balanced": (5, 2),
        "5pad_bipolar_tree_balanced": (5, -2),
        "5pad_avg_ref_balanced": (5, -7),
        "6pad_shared_ref_balanced": (5, -9),
        "6pad_bipolar_tree_balanced": (5, -5),
        "6pad_bipolar_disjoint_balanced": (-62, -10),
        "6pad_avg_ref_balanced": (5, 4),
    }
    for r in balanced:
        kv = r["exact_sim"]["kappa_3d"]
        if kv > 18.0:
            continue
        k_vals_3d.append(kv)
        br = results["external_bratislava"]["layouts"].get(r["id"], {}).get("lopo_inverse_strap_to_8", {}).get("mean_r2_raw", r["exact_sim"]["heldout_inverse_r2"])
        ax.scatter(
            kv,
            br,
            s=80 + 25 * (r["n_pads"] - 4),
            c=colors[r["n_pads"]],
            edgecolors="k",
            alpha=0.88,
        )
        ox, oy = scatter_offsets.get(r["id"], (4, 3))
        short_tag = f"{r['n_pads']}P-{r['ref_mode'].replace('bipolar_', 'bip_')}"
        ax.annotate(short_tag, (kv, br), xytext=(ox, oy), textcoords="offset points", fontsize=7.2)
    for b in baselines:
        kv = b["exact_sim"]["kappa_3d"]
        if kv > 18.0:
            continue
        k_vals_3d.append(kv)
        br = results["external_bratislava"]["layouts"].get(b["id"], {}).get("lopo_inverse_strap_to_8", {}).get("mean_r2_raw", b["exact_sim"]["heldout_inverse_r2"])
        ax.scatter(kv, br, s=90, c="#adb5bd", marker="D", edgecolors="#e63946", lw=1.3)
        ax.annotate(b["short_label"], (kv, br), xytext=(4, -10), textcoords="offset points", fontsize=7.5, color="#e63946")
    ax.axvline(6.0, color="#2a9d8f", ls="--", lw=1.0)
    ax.set_xlim(0.5, max([6.5] + [v + 0.8 for v in k_vals_3d]))
    ax.set_xlabel("kappa_3D (Left is better; excludes 2-ch planar layouts)")
    ax.set_ylabel("Bratislava LOPO Inv R^2 (Up is better)")
    ax.set_title("Pareto Frontier: Conditioning vs. Real-Human Reconstruction", fontweight="bold")
    ax.grid(alpha=0.25)

    fig.suptitle("Multi-Pad (4, 5, 6) x Referencing Mode Performance Trade-offs", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig2_pareto_padcount_and_referencing.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: S_geo & Pathology-Targeted A_energy Heatmaps ---
    show_list = [
        (f"Old Baseline ({base_shared['ref_mode']})", base_shared),
        (f"Best 4-Pad ({best4['ref_mode']})", best4),
        (f"Best 5-Pad ({best5['ref_mode']})", best5),
        (f"Best 6-Pad ({best6['ref_mode']})", best6),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.2))
    reg_short = ["RA", "LA", "Sept", "RVOT", "RV_FW", "LV_Ap", "LV_Ant", "LV_Lat", "LV_Inf", "LV_Post"]
    for col, (title, fobj) in enumerate(show_list):
        sg = np.asarray(fobj["regional"]["S_geo_pct"])
        im1 = axes[0, col].imshow(sg, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=26.0)
        axes[0, col].set_title(f"{title}\nS_geo (%) | minVent={fobj['regional']['sgeo_vent_min_pct']:.1f}%", fontsize=9.2, fontweight="bold")
        axes[0, col].set_xticks(range(10))
        axes[0, col].set_xticklabels(reg_short, rotation=45, fontsize=7.2)
        axes[0, col].set_yticks(range(len(fobj["channel_names"])))
        axes[0, col].set_yticklabels(fobj["channel_names"], fontsize=7.5)
        for i in range(sg.shape[0]):
            for j in range(sg.shape[1]):
                axes[0, col].text(j, i, f"{sg[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if sg[i, j] > 15 else "black")

        ae = np.asarray(fobj["regional"]["A_energy_normal_pct"])
        im2 = axes[1, col].imshow(ae, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=35.0)
        pw_ptp = fobj["regional"]["pwave_max_ch_ptp_mv"]
        prv = fobj["regional"]["pvc_rv_total_aenergy_max_pct"]
        axes[1, col].set_title(f"Normal Beat A_energy (%)\nP-wave ptp={pw_ptp:.3f}mV | pvc_rv RV={prv:.1f}%", fontsize=8.8)
        axes[1, col].set_xticks(range(10))
        axes[1, col].set_xticklabels(reg_short, rotation=45, fontsize=7.2)
        axes[1, col].set_yticks(range(len(fobj["channel_names"])))
        axes[1, col].set_yticklabels(fobj["channel_names"], fontsize=7.5)
        for i in range(ae.shape[0]):
            for j in range(ae.shape[1]):
                axes[1, col].text(j, i, f"{ae[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if ae[i, j] > 20 else "black")

    fig.suptitle("Regional HeartWall Sensitivity: Geometric Proximity (S_geo) vs. Dynamic Beat Energy (A_energy)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig3_sgeo_aenergy_heatmaps.png", dpi=180)
    plt.close(fig)

    # --- Figure 4: Per-Lead Reconstruction, Slip Stability & NSTDB Noise ---
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.5))
    comp_list = [base_shared, best4, best5, best6]
    comp_labels = [
        f"Old Baseline ({base_shared['ref_mode']})",
        f"Best 4-Pad ({best4['ref_mode']})",
        f"Best 5-Pad ({best5['ref_mode']})",
        f"Best 6-Pad ({best6['ref_mode']})",
    ]
    comp_cols = ["#adb5bd", "#2a9d8f", "#e76f51", "#1d3557"]

    # Panel 1: Per-lead median r on Bratislava (or BodyParts3D fallback if unavailable)
    ax = axes[0]
    lx = np.arange(8)
    bw = 0.20
    brat_avail = results["external_bratislava"].get("available", False)
    for idx_c, (fobj, lbl, ccol) in enumerate(zip(comp_list, comp_labels, comp_cols)):
        if brat_avail and fobj["id"] in results["external_bratislava"]["layouts"]:
            per_l = results["external_bratislava"]["layouts"][fobj["id"]]["lopo_inverse_strap_to_8"]["per_lead_summary"]
            ys = [row["median_r"] for row in per_l]
            ttl = "Bratislava 2026 LOPO Per-Lead Median r"
        else:
            ys = [fobj["exact_sim"]["per_lead_heldout_r"][ld] for ld in INDEPENDENT_8_LEADS]
            ttl = "BodyParts3D Held-Out Per-Lead r"
        ax.bar(lx + (idx_c - 1.5) * bw, ys, bw, color=ccol, label=lbl)
    ax.set_xticks(lx)
    ax.set_xticklabels(INDEPENDENT_8_LEADS)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Median Pearson r")
    ax.set_title(ttl, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    # Panel 2: +/- 1 cm Strap Slip Robustness
    ax = axes[1]
    sl_x = np.arange(len(comp_list))
    corr_clean = [f.get("slip_1cm", {}).get("min_corr_vs_clean", np.nan) for f in comp_list]
    uncal_inv = [f.get("slip_1cm", {}).get("min_uncalibrated_inv_r2", np.nan) for f in comp_list]
    ax.bar(sl_x - 0.19, corr_clean, 0.36, color="#2a9d8f", label="Worst-dir corr_vs_clean (Target >0.98)")
    ax.bar(sl_x + 0.19, uncal_inv, 0.36, color="#e76f51", label="Worst-dir uncalibrated slipped Inv R2")
    ax.axhline(0.98, color="#2a9d8f", ls="--", lw=1.0)
    ax.axhline(0.90, color="#1d3557", ls=":", lw=1.0)
    ax.set_xticks(sl_x)
    ax.set_xticklabels([l.replace(" (", "\n(") for l in comp_labels], fontsize=7.8)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Score")
    ax.set_title("+/- 1.0 cm Mechanical Strap-Slip Stability", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel 3: MIT-BIH nstdb Noise Curves
    ax = axes[2]
    snrs = ["24dB", "18dB", "12dB", "6dB"]
    sx = [24, 18, 12, 6]
    for fobj, lbl, ccol in zip(comp_list, comp_labels, comp_cols):
        ns = fobj.get("noise_nstdb", {})
        if ns.get("available"):
            ys = [ns["per_channel_snr"][s]["inv_r2"] for s in snrs]
            ax.plot(sx, ys, marker="o", lw=1.8, color=ccol, label=lbl)
    ax.invert_xaxis()
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Per-Channel MIT-BIH nstdb SNR [dB] (Clean -> Noisy)")
    ax.set_ylabel("Held-Out Inverse 8-Lead R^2")
    ax.set_title("Noise Amplification Under Conditioning", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle("Per-Lead Clinical Fidelity & Real-World Robustness (Slip & MIT-BIH Noise)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig4_per_lead_and_robustness.png", dpi=180)
    plt.close(fig)


def run_study(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    msh_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
    cache_12_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "virtual_12lead_cache.npz"
    cache_skin_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "skin_electrode_cache.npz"

    print("=== Phase A: Loading BodyParts3D Mesh & Assembling Exact Gram Operators ===")
    mesh = load_bodyparts3d_torso(msh_path)
    partitions = partition_heart_wall(mesh)
    operator = HeartLeadOperator(mesh, partitions)
    engine = CardiacTMPEngine(mesh, partitions)
    cache_12 = get_or_compute_12lead_fields(mesh, partitions, cache_12_path)

    # Heart centroid & thoracic frame
    htets = mesh.tets[np.flatnonzero(mesh.heart_tet_mask)]
    _, hvols = compute_tet_gradients_and_volumes(mesh.points, htets)
    hc = (mesh.points[htets[:, 0]] + mesh.points[htets[:, 1]] + mesh.points[htets[:, 2]] + mesh.points[htets[:, 3]]) * 0.25
    frame0 = _compute_thorax_frame(mesh.points[mesh.skin_node_indices], np.average(hc, axis=0, weights=hvols))

    M_12 = build_standard_12lead_channel_matrix(cache_12.electrode_names)
    psi_12_heart = M_12 @ cache_12.psi_electrodes_heart
    W_12, _ = operator.compute_weights(psi_12_heart)
    L_12_reg, L_12_vent, _ = operator.compute_lead_vectors(psi_12_heart)
    L_8_reg = L_12_reg[list(IDX_8_IN_12), :, :]
    Xp_8 = L_8_reg.reshape(8, -1)

    # Allowed candidate pool
    pool_ids = select_belt_skin_nodes(
        mesh,
        z_center_cm=DEFAULT_STRAP_Z_CM,
        width_cm=DEFAULT_STRAP_WIDTH_CM,
        spacing_cm=args.spacing_cm,
        y_max_cm=args.y_max_cm,
        sternum_excl_cm=args.sternum_excl_cm,
    )
    if args.quick_test:
        # In quick-test mode, prefer already-cached nodes and fall back cleanly on cold clones
        cached_ids = set()
        if cache_skin_path.exists():
            with np.load(cache_skin_path, allow_pickle=False) as d:
                rt_arr = d["skin_rtols"] if "skin_rtols" in d else np.full(len(d["skin_node_ids"]), 1e-9)
                cached_ids = {int(nid) for nid, rt in zip(d["skin_node_ids"], rt_arr) if float(rt) <= float(args.rtol) * 1.05}
        in_pool = [int(n) for n in pool_ids if int(n) in cached_ids]
        if len(in_pool) < 16 and cached_ids:
            cand_c = sorted(cached_ids)
            pts_c = mesh.points[cand_c]
            keep_c = (pts_c[:, 2] >= 1.08) & (pts_c[:, 2] <= 1.26) & (pts_c[:, 1] <= -0.05) & (np.abs(pts_c[:, 0]) >= 0.02)
            in_pool = [int(n) for n, m in zip(cand_c, keep_c) if m]
        if len(in_pool) < 16:
            coarse_ids = select_belt_skin_nodes(
                mesh,
                z_center_cm=DEFAULT_STRAP_Z_CM,
                width_cm=DEFAULT_STRAP_WIDTH_CM,
                spacing_cm=6.0,
                y_max_cm=args.y_max_cm,
                sternum_excl_cm=args.sternum_excl_cm,
            )
            in_pool = [int(n) for n in coarse_ids][:24]
            if len(in_pool) < 16:
                in_pool = [int(n) for n in pool_ids[:16]]
            print(f"  [quick-test] Cold cache fallback: using {len(in_pool)} coarse belt skin nodes.")
        else:
            print(f"  [quick-test] Restricted candidate pool to {len(in_pool)} already-cached skin nodes.")
        pool_ids = np.array(in_pool, dtype=np.int32)

    pool_pts = mesh.points[pool_ids].copy()
    N = len(pool_ids)
    diff = pool_pts[:, None, :] - pool_pts[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=2))
    print(f"  Allowed candidate pool: N={N} skin nodes (R={int((pool_pts[:,0]<0).sum())}, L={int((pool_pts[:,0]>0).sum())})")

    psi_pool, solver = get_or_solve_skin_nodes(
        mesh, partitions, pool_ids.tolist(), cache_path=cache_skin_path, rtol=float(args.rtol)
    )
    n_hnodes = len(partitions.heart_node_ids)
    fs = 500.0
    t = np.arange(int(fs), dtype=np.float64) / fs
    U_norm_pw = engine._build_chamber_potentials("normal", t, ischemia_severity=1.0)[:, 37:95]

    # Stream region-by-region to avoid allocating a (N, 10, 403k) 2.8 GB W_reg_pool tensor
    W_pool = np.zeros((N, n_hnodes), dtype=np.float64)
    G_geo = np.zeros((10, N, N), dtype=np.float64)
    G_dyn_pwave = np.zeros((10, N, N), dtype=np.float64)
    for m in range(10):
        W_m = -(operator.K_reg[m] @ psi_pool.T).T  # (N, n_hnodes)
        W_pool += W_m
        A_m = psi_pool @ W_m.T
        G_geo[m] = (-0.5 * (A_m + A_m.T)) / max(float(operator.reg_weight_sum[m]), 1e-30)
        v_pw_m = (W_m @ U_norm_pw) * 1e3
        G_dyn_pwave[m] = (v_pw_m @ v_pw_m.T) / float(v_pw_m.shape[1])
        del W_m, A_m, v_pw_m
    del U_norm_pw

    L_reg_pool = np.einsum("kn,man->kma", psi_pool, operator.D_reg)
    L_vent_pool = L_reg_pool[:, operator.vent_reg_mask, :].sum(axis=1) / operator.vent_total_weight

    # Exact self-verification of bilinear S_geo identity
    rng_chk = np.random.default_rng(1)
    test_idx = np.sort(rng_chk.choice(N, size=4, replace=False))
    test_R, _ = build_referencing_matrix(["E1", "E2", "E3", "E4"], mode="shared_ref")
    _, _, exact_rms = operator.compute_lead_vectors(test_R @ psi_pool[test_idx])
    gram_rms = np.sqrt(np.maximum(np.einsum("ki,mij,kj->km", test_R, G_geo[:, test_idx][:, :, test_idx], test_R), 0.0))
    max_sgeo_diff = float(np.max(np.abs(exact_rms - gram_rms)))
    print(f"  Bilinear S_geo exactness check max|diff| = {max_sgeo_diff:.3e} m^-1")
    if max_sgeo_diff > 1e-8:
        raise RuntimeError(f"Exact bilinear S_geo equivalence failed: {max_sgeo_diff}")

    # Stream through all 13 pathology beats ONCE to populate node waveforms
    specs: List[Tuple[str, float, str]] = [(p, 1.0, p) for p in DEFAULT_TRAIN_PATHOLOGIES] + list(DEFAULT_HELDOUT_SPECS)

    V_pool_mv: Dict[str, np.ndarray] = {}
    std12_mv: Dict[str, np.ndarray] = {}

    for path_name, sev, key in specs:
        U = engine._build_chamber_potentials(path_name, t, ischemia_severity=sev)
        V_pool_mv[key] = (W_pool @ U) * 1e3
        std12_mv[key] = (W_12 @ U) * 1e3
        del U

    # Assemble fast Ridge Gram matrices across train & heldout banks
    V_tr = np.hstack([V_pool_mv[k] for k in DEFAULT_TRAIN_PATHOLOGIES])
    X_tr = np.hstack([select_8_from_12_leads(std12_mv[k]) for k in DEFAULT_TRAIN_PATHOLOGIES])
    heldout_keys = [spec[2] for spec in DEFAULT_HELDOUT_SPECS]
    V_ho = np.hstack([V_pool_mv[k] for k in heldout_keys])
    X_ho = np.hstack([select_8_from_12_leads(std12_mv[k]) for k in heldout_keys])

    mean_X_ho = X_ho.mean(axis=1)
    Xc_ho = X_ho - mean_X_ho[:, None]
    ss_tot_X_ho = max(float(np.sum(Xc_ho * Xc_ho)), 1e-30)
    var_X_ho = np.maximum(np.mean(Xc_ho * Xc_ho, axis=1), 1e-24)

    worker_ctx = {
        "pts": pool_pts,
        "skin_ids": pool_ids,
        "dist_mat": dist_mat,
        "min_pad_dist_m": float(args.min_pad_dist_cm) / 100.0,
        "L_vent_nodes": L_vent_pool,
        "Yp_nodes": L_reg_pool.reshape(N, 30),
        "Xp_8": Xp_8,
        "G_geo": G_geo,
        "G_dyn_pwave": G_dyn_pwave,
        "C_VV_tr": V_tr @ V_tr.T,
        "C_XV_tr": X_tr @ V_tr.T,
        "n_train_beats": len(DEFAULT_TRAIN_PATHOLOGIES),
        "C_VV_ho": V_ho @ V_ho.T,
        "C_XV_ho": X_ho @ V_ho.T,
        "tr_XX_ho": float(np.sum(X_ho * X_ho)),
        "ss_tot_X_ho": ss_tot_X_ho,
        "mean_X_ho": mean_X_ho,
        "var_X_ho": var_X_ho,
        "mean_V_ho": V_ho.mean(axis=1),
        "T_ho": V_ho.shape[1],
    }

    # --- Phase B: Multi-Pad x Multi-Referencing Search ---
    print(f"\n=== Phase B: Optimizing 11 (Pad Count x Referencing) Cells ({args.n_seeds} seeds, {args.n_restarts} restarts) ===")
    cells: List[Tuple[int, str]] = []
    for p in (4, 5, 6):
        cells.append((p, "shared_ref"))
        cells.append((p, "bipolar_tree"))
        if p in (4, 6):
            cells.append((p, "bipolar_disjoint"))
        cells.append((p, "avg_ref"))

    cell_results: Dict[str, Dict[str, Any]] = {}
    max_workers = max(1, min(int(args.workers), len(cells)))
    phase_b_cache_path = out_dir / "phase_b_cache.json"
    if args.reuse_phase_b and phase_b_cache_path.exists():
        print(f"  Reusing Phase B results from {phase_b_cache_path}")
        cell_results = json.loads(phase_b_cache_path.read_text(encoding="utf-8"))
    elif args.quick_test or max_workers == 1:
        _init_worker(worker_ctx)
        for idx_c, (p, rmode) in enumerate(cells):
            res_c = _optimize_single_cell(p, rmode, int(args.n_seeds), int(args.n_restarts), idx_c * 31)
            cell_results[res_c["cell"]] = res_c
            wb = res_c["winners"]["balanced"]
            fm = wb["fast_metrics"]
            print(
                f"  [{res_c['cell']}] ({res_c['elapsed_s']}s) fast_InvR2={fm['inv_r2']:.4f}, "
                f"kappa_3D={fm['kappa_3d']:.2f}, Sgeo_vent_min={fm['sgeo_vent_min_pct']:.1f}%, "
                f"min_lead_r={fm['min_lead_r']:.3f}"
            )
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(worker_ctx,),
        ) as pool:
            futs = {
                pool.submit(_optimize_single_cell, p, rmode, int(args.n_seeds), int(args.n_restarts), idx_c * 31): f"{p}pad_{rmode}"
                for idx_c, (p, rmode) in enumerate(cells)
            }
            for fut in as_completed(futs):
                res_c = fut.result()
                cell_results[res_c["cell"]] = res_c
                wb = res_c["winners"]["balanced"]
                fm = wb["fast_metrics"]
                print(
                    f"  [{res_c['cell']}] ({res_c['elapsed_s']}s) fast_InvR2={fm['inv_r2']:.4f}, "
                    f"kappa_3D={fm['kappa_3d']:.2f}, Sgeo_vent_min={fm['sgeo_vent_min_pct']:.1f}%, "
                    f"min_lead_r={fm['min_lead_r']:.3f}"
                )
        phase_b_cache_path.write_text(json.dumps(cell_results, indent=2), encoding="utf-8")

    # Assemble deduplicated finalist list:
    # 1) All 11 balanced winners
    # 2) Distinct specialist profile winners (max_inv_r2, min_kappa_3d, max_regional_sgeo, compact_anterior) if node set or ref differs
    # 3) Two existing Sub-Pectoral 4-pad baselines
    finalists: List[Dict[str, Any]] = []
    seen_sigs = set()

    def _add_candidate(w: Dict[str, Any], cid: str, short_lbl: str, category: str, sternum_excl_cm: float) -> None:
        sig = (tuple(sorted(w["skin_node_ids"])), w["ref_mode"], tuple(map(tuple, np.round(w["R_ref"], 6))))
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        coords_m = np.asarray(w["coords_m"], dtype=np.float64)
        coords_cm = coords_m * 100.0
        sternum_ok = bool(np.all(np.abs(coords_cm[:, 0]) >= sternum_excl_cm - 1e-6))
        back_ok = bool(np.all(coords_cm[:, 1] <= (args.y_max_cm + 0.05)))
        finalists.append(
            {
                "id": cid,
                "short_label": short_lbl,
                "category": category,
                "n_pads": int(w["n_pads"]),
                "n_channels": len(w["channel_names"]),
                "ref_mode": w["ref_mode"],
                "profile": w["profile"],
                "skin_node_ids": [int(n) for n in w["skin_node_ids"]],
                "electrode_names": [f"E{i+1}" for i in range(int(w["n_pads"]))],
                "channel_names": list(w["channel_names"]),
                "coords_m": coords_m.tolist(),
                "coords_cm": np.round(coords_cm, 2).tolist(),
                "R_ref": w["R_ref"],
                "ref_spec": w["ref_spec"],
                "sternum_clearance_ok": sternum_ok,
                "back_excluded_ok": back_ok,
                "fast_score_balanced": float(_score_objective(w["fast_metrics"], coords_m, "balanced")),
            }
        )

    for p, rmode in cells:
        w = cell_results[f"{p}pad_{rmode}"]["winners"]["balanced"]
        _add_candidate(w, f"{p}pad_{rmode}_balanced", f"{p}P {rmode}", "cell_balanced", args.sternum_excl_cm)

    # Add distinct Pareto specialists from shared_ref & bipolar_tree across 4, 5, 6 pads
    for p, rmode in cells:
        if rmode not in ("shared_ref", "bipolar_tree"):
            continue
        for pr in ("max_inv_r2", "min_kappa_3d", "max_regional_sgeo", "compact_anterior"):
            w = cell_results[f"{p}pad_{rmode}"]["winners"][pr]
            _add_candidate(w, f"{p}pad_{rmode}_{pr}", f"{p}P {rmode[:3]} ({pr[:4]})", "specialist", args.sternum_excl_cm)

    # Baselines: Sub-Pectoral Staggered 3D Strap (4 pads) in shared_ref & bipolar
    base_specs = DEFAULT_LAYOUT_PRESETS[SUBPEC_PRESET_NAME]
    base_names = tuple(nm for nm, _ in base_specs)
    base_nids, _ = snap_points_to_skin_nodes(mesh, np.array([xyz for _, xyz in base_specs], dtype=np.float64))
    base_coords = mesh.points[base_nids].copy()
    psi_base, solver = get_or_solve_skin_nodes(mesh, partitions, base_nids.tolist(), cache_path=cache_skin_path, solver=solver, rtol=float(args.rtol))
    for bmode in ("shared_ref", "bipolar"):
        R_b, ch_b = build_referencing_matrix(base_names, mode=bmode)
        spec_b = {"ref_idx": 0} if bmode == "shared_ref" else {"pairs": [(0, 1), (1, 2), (2, 3)]}
        bw = {
            "n_pads": 4,
            "ref_mode": bmode,
            "profile": "baseline",
            "skin_node_ids": base_nids.tolist(),
            "coords_m": base_coords.tolist(),
            "R_ref": R_b.tolist(),
            "ref_spec": spec_b,
            "channel_names": list(ch_b),
            "fast_metrics": {
                "inv_r2": 0.0,
                "kappa_3d": 10.0,
                "eff_rank": 1.5,
                "z_share": 0.1,
                "min_lead_r": 0.0,
                "min_ch_rms_mv": 0.1,
                "sgeo_vent_min_pct": 5.0,
                "sgeo_abs_floor_ratio": 0.5,
                "sgeo_div_norm": 0.5,
                "sgeo_atrial_max": 10.0,
                "aenergy_pwave_atrial_max": 10.0,
            },
        }
        _add_candidate(bw, f"baseline_subpec4_{bmode}", f"Base4 ({bmode[:6]})", "baseline", args.sternum_excl_cm)

    print(f"\n=== Phase C: Exact Simulation, Regional S_geo/A_energy, Noise & Slip Checks ({len(finalists)} candidates) ===")

    # Exact simulation evaluation for every finalist
    noise_dir = SIM_ROOT / "meshes" / "nstdb"
    try:
        noise_gen = NSTDBNoiseGenerator(noise_dir) if not args.quick_test or (noise_dir / "bw.dat").exists() else None
    except Exception:
        noise_gen = None

    all_needed_nids = sorted({nid for fin in finalists for nid in fin["skin_node_ids"]})
    psi_all, solver = get_or_solve_skin_nodes(
        mesh, partitions, all_needed_nids, cache_path=cache_skin_path, solver=solver, rtol=float(args.rtol)
    )
    nid_to_psi = {nid: psi_all[i] for i, nid in enumerate(all_needed_nids)}
    pool_pos_map = {int(nid): i for i, nid in enumerate(pool_ids)}

    # Precompute unipolar waveforms for any non-pool nodes (e.g., old baselines) once
    extra_nids = [nid for nid in all_needed_nids if nid not in pool_pos_map]
    extra_waves_mv: Dict[str, np.ndarray] = {}
    extra_pos_map: Dict[int, int] = {nid: i for i, nid in enumerate(extra_nids)}
    if extra_nids:
        psi_extra = np.vstack([nid_to_psi[nid] for nid in extra_nids])
        W_extra, _ = operator.compute_weights(psi_extra)
        _, tmp_ex, _ = project_weights_across_pathology_bank(engine, {"ex": W_extra})
        extra_waves_mv = tmp_ex["ex"]
        del W_extra, psi_extra

    # Stack channel potentials across all finalists & stream regional beat projections via K_reg[m] @ U_rk
    psi_chan_list: List[np.ndarray] = []
    ch_slices: List[slice] = []
    ch_cursor = 0
    for fin in finalists:
        R_ref = np.asarray(fin["R_ref"], dtype=np.float64)
        psi_u = np.vstack([nid_to_psi[nid] for nid in fin["skin_node_ids"]])
        psi_c = R_ref @ psi_u
        psi_chan_list.append(psi_c)
        ch_slices.append(slice(ch_cursor, ch_cursor + psi_c.shape[0]))
        ch_cursor += psi_c.shape[0]
    psi_all_ch = np.vstack(psi_chan_list)
    del psi_chan_list

    reg_eval_keys = list(dict.fromkeys(("normal", "pvc_rv", "ischemia_inferior", "ischemia_posterior", *DEFAULT_TRAIN_PATHOLOGIES)))
    reg_waves_all: Dict[str, np.ndarray] = {
        rk: np.zeros((ch_cursor, 10, len(t)), dtype=np.float64) for rk in reg_eval_keys
    }
    for rk in reg_eval_keys:
        U_rk = engine._build_chamber_potentials(rk, t, ischemia_severity=1.0)
        for m in range(10):
            # K_reg[m] is symmetric, so psi_all_ch @ (-(K_reg[m] @ U_rk)) == -(K_reg[m] @ psi_all_ch.T).T @ U_rk
            KU_m = -(operator.K_reg[m] @ U_rk) * 1e3
            reg_waves_all[rk][:, m, :] = psi_all_ch @ KU_m
            del KU_m
        del U_rk
    del psi_all_ch

    # Batch-precompute all +/- 1 cm slip unipolar waveforms ONCE across the 106 unique slip nodes
    # (40x faster than re-running 13-beat TMP projections per layout x direction)
    slip_specs = (
        ("sup_1cm", "superior", 1.0),
        ("inf_1cm", "inferior", 1.0),
        ("circ_left_1cm", "circumferential_left", 1.0),
        ("circ_right_1cm", "circumferential_right", 1.0),
    )
    slip_plan: Dict[int, List[Tuple[str, np.ndarray, np.ndarray]]] = {}
    slip_waves_u: Dict[str, np.ndarray] = {}
    slip_nid_to_psi: Dict[int, np.ndarray] = {}
    slip_pos_map: Dict[int, int] = {}
    if not args.quick_test:
        all_slip_nids_set = set()
        for fin_idx, fin in enumerate(finalists):
            if fin["category"] not in ("cell_balanced", "baseline"):
                continue
            rows_p: List[Tuple[str, np.ndarray, np.ndarray]] = []
            for sc_name, d_name, sh_cm in slip_specs:
                s_ids, s_cm = find_slipped_skin_nodes(
                    mesh, fin["skin_node_ids"], shift_cm=sh_cm, direction=d_name
                )
                rows_p.append((sc_name, s_ids, s_cm))
                all_slip_nids_set.update(int(x) for x in s_ids)
            slip_plan[fin_idx] = rows_p
        slip_unique_nids = sorted(all_slip_nids_set)
        if slip_unique_nids:
            psi_slip_u, solver = get_or_solve_skin_nodes(
                mesh, partitions, slip_unique_nids, cache_path=cache_skin_path, solver=solver, rtol=float(args.rtol)
            )
            slip_nid_to_psi = {nid: psi_slip_u[i] for i, nid in enumerate(slip_unique_nids)}
            slip_pos_map = {nid: i for i, nid in enumerate(slip_unique_nids)}
            W_slip_u, _ = operator.compute_weights(psi_slip_u)
            _, tmp_sl, _ = project_weights_across_pathology_bank(engine, {"su": W_slip_u})
            slip_waves_u = tmp_sl["su"]
            del W_slip_u, psi_slip_u

    for fin_idx, fin in enumerate(finalists):
        nids = fin["skin_node_ids"]
        R_ref = np.asarray(fin["R_ref"], dtype=np.float64)
        psi_unip = np.vstack([nid_to_psi[nid] for nid in nids])
        psi_chan = R_ref @ psi_unip
        L_reg, L_vent, L_rms = operator.compute_lead_vectors(psi_chan)

        # Unipolar waveforms from pool_ids or extra_nids -> multiply by R_ref
        unip_by_key: Dict[str, np.ndarray] = {}
        for k in V_pool_mv:
            rows_u = [
                V_pool_mv[k][pool_pos_map[nid]] if nid in pool_pos_map else extra_waves_mv[k][extra_pos_map[nid]]
                for nid in nids
            ]
            unip_by_key[k] = np.vstack(rows_u)
        waves_mv = {k: R_ref @ unip_by_key[k] for k in V_pool_mv}
        V_unip_ho = np.hstack([unip_by_key[k] for k in heldout_keys])

        sl = ch_slices[fin_idx]
        reg_waves_mv: Dict[str, np.ndarray] = {rk: reg_waves_all[rk][sl] for rk in reg_eval_keys}

        bridge = fit_clinical_transfer_matrices(
            layout_name=fin["id"],
            referencing_mode=fin["ref_mode"],
            electrode_names=fin["electrode_names"],
            electrode_node_ids=np.asarray(nids, dtype=np.int32),
            electrode_coords_m=np.asarray(fin["coords_m"], dtype=np.float64),
            channel_names=fin["channel_names"],
            referencing_matrix=R_ref,
            L_strap_reg=L_reg,
            L_strap_vent=L_vent,
            L_strap_reg_rms=L_rms,
            L_12_reg=L_12_reg,
            L_12_vent=L_12_vent,
            strap_waveforms_mv=waves_mv,
            std12_waveforms_mv=std12_mv,
            strap_reg_waveforms_mv=reg_waves_mv,
        )

        # Probes-only 8-lead matrices (alpha=1e-2 UI & LORO-CV)
        T_probes_ui_8 = _solve_ridge(Xp_8, L_reg.reshape(len(fin["channel_names"]), -1), alpha=1e-2)
        T_probes_loro_8, alpha_ploro = _fit_probes_only_loro(L_8_reg, L_reg)

        # Exact heldout per-lead inverse metrics & strap channel RMS
        Y_ho_clean = np.hstack([waves_mv[k] for k in heldout_keys])
        X_ho_hat = bridge.T_strap_to_8 @ Y_ho_clean
        per_lead_r = {
            ld: round(float(np.corrcoef(X_ho[i], X_ho_hat[i])[0, 1]), 4) for i, ld in enumerate(INDEPENDENT_8_LEADS)
        }
        ch_rms_ho = [round(float(np.sqrt(np.mean(Y_ho_clean[k] ** 2))), 4) for k in range(Y_ho_clean.shape[0])]

        # Detailed regional S_geo & pathology A_energy
        S_geo, A_bank = compute_regional_attribution(L_rms, [reg_waves_mv[k] for k in DEFAULT_TRAIN_PATHOLOGIES])
        _, A_norm = compute_regional_attribution(L_rms, [reg_waves_mv["normal"]])
        _, A_pwave = compute_regional_attribution(L_rms, [reg_waves_mv["normal"][:, :, 37:95]])
        _, A_pvc_rv = compute_regional_attribution(L_rms, [reg_waves_mv["pvc_rv"]])
        _, A_inf = compute_regional_attribution(L_rms, [reg_waves_mv["ischemia_inferior"]])
        _, A_post = compute_regional_attribution(L_rms, [reg_waves_mv["ischemia_posterior"]])

        pwave_tot = waves_mv["normal"][:, 37:95]
        pwave_rms_max = float(np.max(np.sqrt(np.mean(pwave_tot ** 2, axis=1))))
        pwave_ptp_max = float(np.max(np.ptp(pwave_tot, axis=1)))

        _, s_sg, _ = np.linalg.svd(S_geo, full_matrices=False)
        sg_e = s_sg ** 2
        sg_p = sg_e / max(float(sg_e.sum()), 1e-30)
        sg_p = sg_p[sg_p > 1e-15]
        sg_erank = float(np.exp(-np.sum(sg_p * np.log(sg_p))))
        if S_geo.shape[0] >= 2:
            su = S_geo / np.maximum(np.linalg.norm(S_geo, axis=1, keepdims=True), 1e-12)
            cm = su @ su.T
            mean_cd = float(np.mean(1.0 - np.clip(cm[np.triu_indices(S_geo.shape[0], k=1)], -1.0, 1.0)))
        else:
            mean_cd = 0.0

        vent_names = [r for r in HEART_REGION_NAMES if r not in ("RA", "LA")]
        vent_peaks = S_geo[:, VENT_MASK].max(axis=0)
        i_min_w = int(np.argmin(vent_peaks))

        # Distance stats
        c_cm = np.asarray(fin["coords_cm"])
        if len(c_cm) >= 2:
            d_c = np.sqrt(np.sum((c_cm[:, None, :] - c_cm[None, :, :]) ** 2, axis=2))
            np.fill_diagonal(d_c, 1e9)
            min_pad_sp_cm = float(d_c.min())
        else:
            min_pad_sp_cm = 0.0

        fin["_bridge"] = bridge
        fin["_T_probes_ui_8"] = T_probes_ui_8
        fin["_T_probes_loro_8"] = T_probes_loro_8
        fin["_waveforms_mv"] = waves_mv
        fin["min_interpad_cm"] = round(min_pad_sp_cm, 2)
        fin["exact_sim"] = {
            "kappa_3d": round(float(bridge.orthogonality.kappa_3d), 3),
            "kappa_2d": round(float(bridge.orthogonality.kappa_2d), 3),
            "effective_rank": round(float(bridge.orthogonality.effective_rank), 3),
            "axis_energy_share_pct": {
                k: round(float(v * 100.0), 2) for k, v in bridge.orthogonality.axis_energy_share.items()
            },
            "heldout_forward_r2": round(float(bridge.heldout_forward_r2), 4),
            "heldout_dipole_r2": round(float(bridge.heldout_dipole_r2), 4),
            "heldout_inverse_r2": round(float(bridge.heldout_inverse_r2), 4),
            "heldout_inverse_nrmse": round(float(bridge.heldout_inverse_nrmse), 4),
            "per_lead_heldout_r": per_lead_r,
            "min_lead_heldout_r": round(float(min(per_lead_r.values())), 4),
            "per_channel_rms_mv": ch_rms_ho,
            "min_channel_rms_mv": round(float(min(ch_rms_ho)), 4),
            "alpha_probes_loro": float(alpha_ploro),
        }
        fin["regional"] = {
            "region_names": list(HEART_REGION_NAMES),
            "S_geo_pct": np.round(S_geo, 2).tolist(),
            "A_energy_train_bank_pct": np.round(A_bank, 2).tolist(),
            "A_energy_normal_pct": np.round(A_norm, 2).tolist(),
            "A_energy_pwave_pct": np.round(A_pwave, 2).tolist(),
            "sgeo_vent_min_wall": vent_names[i_min_w],
            "sgeo_vent_min_pct": round(float(vent_peaks[i_min_w]), 2),
            "sgeo_vent_wall_peaks_pct": {vn: round(float(vp), 2) for vn, vp in zip(vent_names, vent_peaks)},
            "sgeo_atrial_max_pct": round(float((S_geo[:, ATRIAL_MASK].sum(axis=1)).max()), 2),
            "sgeo_channel_eff_rank": round(sg_erank, 3),
            "sgeo_mean_cos_dist": round(mean_cd, 4),
            "pwave_atrial_aenergy_max_pct": round(float((A_pwave[:, ATRIAL_MASK].sum(axis=1)).max()), 2),
            "pwave_max_ch_rms_mv": round(pwave_rms_max, 4),
            "pwave_max_ch_ptp_mv": round(pwave_ptp_max, 4),
            "pvc_rv_total_aenergy_max_pct": round(float((A_pvc_rv[:, [3, 4]].sum(axis=1)).max()), 2),
            "ischemia_inferior_lvinferior_max_pct": round(float(A_inf[:, 8].max()), 2),
            "ischemia_posterior_lvpost_max_pct": round(float(A_post[:, 9].max()), 2),
        }

        fin["noise_nstdb"] = _evaluate_noise_stress(
            Y_ho_clean, V_unip_ho, R_ref, X_ho, bridge.T_strap_to_8, noise_gen, n_seeds=2 if args.quick_test else 5
        )

        # Mechanical slip (+/- 1.0 cm in 4 directions) on all balanced cell winners + baselines (unless quick_test)
        if not args.quick_test and fin_idx in slip_plan:
            Y_clean_ho_mat = np.hstack([waves_mv[k] for k in heldout_keys])
            slip_rows = []
            for sc_name, s_ids, s_cm in slip_plan[fin_idx]:
                psi_sv = np.vstack([slip_nid_to_psi[int(nid)] for nid in s_ids])
                psi_ch_sv = R_ref @ psi_sv
                L_reg_s, L_vent_s, L_rms_s = operator.compute_lead_vectors(psi_ch_sv)
                row_i = [slip_pos_map[int(nid)] for nid in s_ids]
                waves_sv = {k: R_ref @ slip_waves_u[k][row_i] for k in slip_waves_u}
                res_s = fit_clinical_transfer_matrices(
                    layout_name=f"{fin['id']}__{sc_name}",
                    referencing_mode=fin["ref_mode"],
                    electrode_names=fin["electrode_names"],
                    electrode_node_ids=s_ids,
                    electrode_coords_m=mesh.points[s_ids],
                    channel_names=fin["channel_names"],
                    referencing_matrix=R_ref,
                    L_strap_reg=L_reg_s,
                    L_strap_vent=L_vent_s,
                    L_strap_reg_rms=L_rms_s,
                    L_12_reg=L_12_reg,
                    L_12_vent=L_12_vent,
                    strap_waveforms_mv=waves_sv,
                    std12_waveforms_mv=std12_mv,
                )
                Y_sv_ho = np.hstack([waves_sv[k] for k in heldout_keys])
                yc = Y_clean_ho_mat - Y_clean_ho_mat.mean(axis=1, keepdims=True)
                ys = Y_sv_ho - Y_sv_ho.mean(axis=1, keepdims=True)
                corr_clean = float(
                    np.sum(yc * ys) / max(float(np.linalg.norm(yc) * np.linalg.norm(ys)), 1e-12)
                )
                mat_rel = float(
                    np.linalg.norm(res_s.T_fem_8 - bridge.T_fem_8)
                    / max(float(np.linalg.norm(bridge.T_fem_8)), 1e-12)
                )
                uncal_inv_r2, _ = _evaluate_prediction_metrics(X_ho, bridge.T_strap_to_8 @ Y_sv_ho)
                slip_rows.append(
                    {
                        "scenario": sc_name,
                        "mean_shift_cm": round(float(np.mean(s_cm)), 2),
                        "corr_vs_clean": round(corr_clean, 4),
                        "heldout_forward_r2": round(float(res_s.heldout_forward_r2), 4),
                        "matrix_rel_diff": round(mat_rel, 4),
                        "uncalibrated_inv_r2": round(float(uncal_inv_r2), 4),
                    }
                )
            fin["slip_1cm"] = {
                "min_corr_vs_clean": min(r["corr_vs_clean"] for r in slip_rows),
                "min_uncalibrated_inv_r2": min(r["uncalibrated_inv_r2"] for r in slip_rows),
                "scenarios": slip_rows,
            }
        else:
            fin["slip_1cm"] = {"skipped": True}
        print(
            f"  [{fin_idx + 1}/{len(finalists)}] {fin['id']}: "
            f"InvR2={bridge.heldout_inverse_r2:.4f}, k3d={bridge.orthogonality.kappa_3d:.2f}, "
            f"Sgeo_min={fin['regional']['sgeo_vent_min_pct']:.1f}%"
        )

    del reg_waves_all, slip_waves_u, slip_nid_to_psi
    del solver
    gc.collect()

    # External real-human & KIT validation
    if args.quick_test:
        brat_res = {"available": False, "layouts": {}}
        kit_sim_res = {"available": False, "layouts": {}}
        kit_clin_res = {"available": False, "layouts": {}}
    else:
        brat_res, kit_sim_res, kit_clin_res = _run_external_validation_for_finalists(
            SIM_ROOT, frame0, L_12_reg, L_12_vent, std12_mv, finalists
        )

    # Strip non-serializable internal handles before JSON dump
    clean_finalists = []
    for fin in finalists:
        clean_finalists.append({k: v for k, v in fin.items() if not k.startswith("_")})

    summary_payload = {
        "config": {
            "z_center_cm": DEFAULT_STRAP_Z_CM,
            "width_cm": DEFAULT_STRAP_WIDTH_CM,
            "spacing_cm": float(args.spacing_cm),
            "y_max_cm": float(args.y_max_cm),
            "sternum_excl_cm": float(args.sternum_excl_cm),
            "min_pad_dist_cm": float(args.min_pad_dist_cm),
            "n_seeds": int(args.n_seeds),
            "n_restarts": int(args.n_restarts),
            "rtol": float(args.rtol),
            "quick_test": bool(args.quick_test),
            "n_allowed_nodes": N,
            "bilinear_sgeo_max_diff": max_sgeo_diff,
            "runtime_s": round(time.perf_counter() - t_start, 2),
        },
        "allowed_pool_coords_cm": np.round(pool_pts * 100.0, 2).tolist(),
        "allowed_pool_skin_node_ids": pool_ids.tolist(),
        "finalists": clean_finalists,
        "external_bratislava": brat_res,
        "external_kit_sim": kit_sim_res,
        "external_kit_clinical": kit_clin_res,
    }

    json_path = out_dir / "optimization_results.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON results -> {json_path}")

    _make_figures(summary_payload, out_dir)
    print(f"Saved 4 figures -> {out_dir}")
    print(f"Total runtime: {time.perf_counter() - t_start:.1f} s")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Optimize sub-pectoral chest-strap electrode layout & referencing")
    parser.add_argument("--output-dir", type=str, default=str(SIM_ROOT / "tests" / "strap_layout_optimization"))
    parser.add_argument("--rtol", type=float, default=1e-9)
    parser.add_argument("--spacing-cm", type=float, default=1.5)
    parser.add_argument("--y-max-cm", type=float, default=-9.5)
    parser.add_argument("--sternum-excl-cm", type=float, default=3.5)
    parser.add_argument("--min-pad-dist-cm", type=float, default=3.5)
    parser.add_argument("--n-seeds", type=int, default=2000)
    parser.add_argument("--n-restarts", type=int, default=40)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--reuse-phase-b", action="store_true", help="Reuse existing phase_b_cache.json in output-dir")
    parser.add_argument("--replot-json", action="store_true", help="Regenerate figures from optimization_results.json only")
    parser.add_argument("--quick-test", action="store_true", help="Fast local smoke verification on cached nodes only")
    args = parser.parse_args(argv)

    if args.replot_json:
        out_dir = Path(args.output_dir)
        payload = json.loads((out_dir / "optimization_results.json").read_text(encoding="utf-8"))
        _make_figures(payload, out_dir)
        print(f"Replotted figures from {out_dir / 'optimization_results.json'}")
        return 0

    if args.quick_test:
        args.n_seeds = min(args.n_seeds, 60)
        args.n_restarts = min(args.n_restarts, 2)
    return run_study(args)


if __name__ == "__main__":
    raise SystemExit(main())
