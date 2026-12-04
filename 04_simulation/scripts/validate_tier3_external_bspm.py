"""Tier-3 Pillar 1 External Validation: Bratislava (13 Humans), KIT Simulation (8 FEM Sites),
and KIT Clinical Subject 20 (39 Pacing/PVC Runs).

Evaluates our BodyParts3D 3D P1-FEM Lead-Field Simulator transfer operators zero-shot
against external clinical & independent fine-FEM body-surface potential maps (BSPMs),
and validates simulated strap layout design rankings (kappa_3D, effective rank, simulated R^2)
against real-human LOPO 12-lead reconstruction performance.

Run headless on GCP VM or locally:
    python 04_simulation/scripts/validate_tier3_external_bspm.py
"""

from __future__ import annotations

import gc
import io
import itertools
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from src.asset_manager import check_tier3_datasets, format_missing_tier3_message
from src.cardiac_tmp_engine import (
    CardiacTMPEngine,
    STANDARD_9_ELECTRODE_TARGETS,
    build_standard_12lead_channel_matrix,
    get_or_compute_12lead_fields,
    partition_heart_wall,
)
from src.clinical_transfer import (
    DEFAULT_HELDOUT_SPECS,
    DEFAULT_TRAIN_PATHOLOGIES,
    HeartLeadOperator,
    _evaluate_prediction_metrics,
    _fit_ridge_with_loo_cv,
    _regularized_pinv_dipole,
    _solve_ridge,
    build_referencing_matrix,
    fit_clinical_transfer_matrices,
    get_or_solve_skin_nodes,
    project_weights_across_pathology_bank,
    select_8_from_12_leads,
    snap_points_to_skin_nodes,
)
from src.fem_leadfield import compute_tet_gradients_and_volumes
from src.mesh_loader import load_bodyparts3d_torso


SUBPEC_6_PAD_NAME = "Sub-Pectoral 6-Pad Wrap (6 pads)"
WIDE_6_PAD_NAME = "Wide 3D 6-Pad Thoracic Belt (8 cm)"

EXTRA_LAYOUT_COORDS: Dict[str, List[Tuple[str, Tuple[float, float, float]]]] = {
    "Sub-Pectoral Staggered 3D Strap (4 pads)": [
        ("E1", (-0.058, -0.219, 1.163)),
        ("E2", (-0.013, -0.218, 1.120)),
        ("E3", (0.065, -0.217, 1.160)),
        ("E4", (0.130, -0.179, 1.141)),
    ],
    "Staggered 5 cm Mid-Chest (Layout B — 4 pads)": [
        ("E1", (-0.060, -0.215, 1.220)),
        ("E2", (0.015, -0.223, 1.170)),
        ("E3", (0.085, -0.215, 1.225)),
        ("E4", (0.165, -0.145, 1.170)),
    ],
    "Flat Horizontal Mid-Chest (Layout A — 4 pads)": [
        ("E1", (-0.060, -0.215, 1.195)),
        ("E2", (0.015, -0.223, 1.195)),
        ("E3", (0.085, -0.215, 1.195)),
        ("E4", (0.165, -0.145, 1.195)),
    ],
    "Compact Horizontal 3-Pad (6 cm)": [
        ("E1", (-0.025, -0.220, 1.195)),
        ("E2", (0.005, -0.223, 1.195)),
        ("E3", (0.035, -0.222, 1.195)),
    ],
    "Flat Narrow Anterior 4-Pad (12 cm)": [
        ("E1", (-0.045, -0.218, 1.195)),
        ("E2", (-0.005, -0.223, 1.195)),
        ("E3", (0.035, -0.221, 1.195)),
        ("E4", (0.075, -0.212, 1.195)),
    ],
    "Sub-Pectoral Flat 4-Pad": [
        ("E1", (-0.056, -0.220, 1.155)),
        ("E2", (-0.012, -0.218, 1.155)),
        ("E3", (0.064, -0.219, 1.155)),
        ("E4", (0.148, -0.143, 1.155)),
    ],
    SUBPEC_6_PAD_NAME: [
        ("E1", (-0.105, -0.195, 1.135)),
        ("E2", (-0.030, -0.220, 1.178)),
        ("E3", (0.055, -0.218, 1.132)),
        ("E4", (0.130, -0.175, 1.178)),
        ("E5", (0.178, -0.095, 1.138)),
        ("E6", (0.125, -0.005, 1.175)),
    ],
    WIDE_6_PAD_NAME: [
        ("E1", (-0.105, -0.195, 1.140)),
        ("E2", (-0.025, -0.222, 1.225)),
        ("E3", (0.055, -0.220, 1.140)),
        ("E4", (0.130, -0.175, 1.220)),
        ("E5", (0.175, -0.095, 1.145)),
        ("E6", (0.120, -0.005, 1.220)),
    ],
}

PRIMARY_LAYOUT_ORDER: Tuple[str, ...] = (
    "Flat Horizontal Mid-Chest (Layout A — 4 pads)",
    "Sub-Pectoral Staggered 3D Strap (4 pads)",
    "Staggered 5 cm Mid-Chest (Layout B — 4 pads)",
    SUBPEC_6_PAD_NAME,
)

LAYOUT_ORDER: Tuple[str, ...] = (
    "Compact Horizontal 3-Pad (6 cm)",
    "Flat Narrow Anterior 4-Pad (12 cm)",
    "Sub-Pectoral Flat 4-Pad",
    "Flat Horizontal Mid-Chest (Layout A — 4 pads)",
    "Sub-Pectoral Staggered 3D Strap (4 pads)",
    "Staggered 5 cm Mid-Chest (Layout B — 4 pads)",
    SUBPEC_6_PAD_NAME,
    WIDE_6_PAD_NAME,
)

SHORT_LAYOUT_LABELS: Dict[str, str] = {
    "Compact Horizontal 3-Pad (6 cm)": "Compact 3 (6cm)",
    "Flat Narrow Anterior 4-Pad (12 cm)": "Narrow Flat 4",
    "Sub-Pectoral Flat 4-Pad": "Sub-Pec Flat 4",
    "Flat Horizontal Mid-Chest (Layout A — 4 pads)": "Layout A (Flat 4)",
    "Sub-Pectoral Staggered 3D Strap (4 pads)": "Sub-Pec 4 (Stag)",
    "Staggered 5 cm Mid-Chest (Layout B — 4 pads)": "Layout B (Stag 4)",
    SUBPEC_6_PAD_NAME: "Sub-Pec 6 Wrap",
    WIDE_6_PAD_NAME: "Wide 3D 6 (8cm)",
}


def _baseline_correct(X: np.ndarray, edge_frac: float = 0.10) -> np.ndarray:
    """Subtract per-channel quiet baseline using median of first/last edge windows."""
    arr = np.asarray(X, dtype=np.float64).copy()
    n_t = arr.shape[1]
    n_edge = max(5, int(round(edge_frac * n_t)))
    edge = np.hstack([arr[:, :n_edge], arr[:, -n_edge:]])
    return arr - np.median(edge, axis=1, keepdims=True)


def _eval_pred(Y_true: np.ndarray, Y_pred: np.ndarray) -> Dict[str, float]:
    """Compute scale-free Pearson r, raw R^2/nRMSE, and single-scalar gain-calibrated R^2."""
    r2_raw, nrmse_raw = _evaluate_prediction_metrics(Y_true, Y_pred)
    yt = Y_true.ravel()
    yp = Y_pred.ravel()
    if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        r_global = float(np.corrcoef(yt, yp)[0, 1])
    else:
        r_global = 0.0

    ch_rs: List[float] = []
    ch_rms: List[float] = []
    for k in range(Y_true.shape[0]):
        s_t = float(np.std(Y_true[k]))
        s_p = float(np.std(Y_pred[k]))
        ch_rms.append(round(float(np.sqrt(np.mean(Y_true[k] ** 2))), 6))
        if s_t > 1e-12 and s_p > 1e-12:
            ch_rs.append(float(np.corrcoef(Y_true[k], Y_pred[k])[0, 1]))
        else:
            ch_rs.append(0.0)
    r_mean_ch = float(np.mean(ch_rs)) if ch_rs else 0.0

    denom_g = max(float(np.sum(Y_pred * Y_pred)), 1e-30)
    gain = float(np.sum(Y_true * Y_pred) / denom_g)
    gain_pos = max(gain, 0.0)
    r2_gain, nrmse_gain = _evaluate_prediction_metrics(Y_true, gain_pos * Y_pred)

    return {
        "pearson_r_global": r_global,
        "pearson_r_mean_ch": r_mean_ch,
        "per_channel_r": [round(float(x), 6) for x in ch_rs],
        "per_channel_rms_mv": ch_rms,
        "r2_raw": float(r2_raw),
        "nrmse_raw": float(nrmse_raw),
        "gain_scalar": gain,
        "r2_gain": float(r2_gain),
        "nrmse_gain": float(nrmse_gain),
    }


def _fit_probes_only_loro(
    L_in_reg: np.ndarray,
    L_out_reg: np.ndarray,
    alpha_grid: Tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
) -> Tuple[np.ndarray, float]:
    """Fit Ridge purely on the 30 regional unit dipole probes (10 regions x 3 axes) via LORO-CV."""
    n_reg = L_in_reg.shape[1]
    best_alpha = alpha_grid[2]
    best_mse = float("inf")
    for alpha in alpha_grid:
        sq = 0.0
        cnt = 0
        for hold in range(n_reg):
            keep = [r for r in range(n_reg) if r != hold]
            X_tr = L_in_reg[:, keep, :].reshape(L_in_reg.shape[0], -1)
            Y_tr = L_out_reg[:, keep, :].reshape(L_out_reg.shape[0], -1)
            T_cv = _solve_ridge(X_tr, Y_tr, alpha)
            err = L_out_reg[:, hold, :] - (T_cv @ L_in_reg[:, hold, :])
            sq += float(np.sum(err * err))
            cnt += err.size
        mse = sq / max(cnt, 1)
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
    X_all = L_in_reg.reshape(L_in_reg.shape[0], -1)
    Y_all = L_out_reg.reshape(L_out_reg.shape[0], -1)
    return _solve_ridge(X_all, Y_all, best_alpha), best_alpha


def _summarize_channel_stats(
    metrics_list: Sequence[Dict[str, Any]],
    channel_names: Sequence[str],
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Compute unweighted macro stats and per-channel median/IQR/min/max across patients."""
    all_rs = [r for m in metrics_list for r in m["per_channel_r"]]
    q25_all, med_all, q75_all = np.percentile(all_rs, [25, 50, 75])
    macro = {
        "unweighted_mean_r": round(float(np.mean(all_rs)), 4),
        "unweighted_median_r": round(float(med_all), 4),
        "unweighted_q25_r": round(float(q25_all), 4),
        "unweighted_q75_r": round(float(q75_all), 4),
        "unweighted_iqr_r": round(float(q75_all - q25_all), 4),
        "unweighted_min_r": round(float(np.min(all_rs)), 4),
        "unweighted_max_r": round(float(np.max(all_rs)), 4),
    }
    per_ch: List[Dict[str, Any]] = []
    for k, cname in enumerate(channel_names):
        rs = np.array([m["per_channel_r"][k] for m in metrics_list], dtype=np.float64)
        rmss = np.array([m["per_channel_rms_mv"][k] for m in metrics_list], dtype=np.float64)
        pids = [m.get("pid", f"idx{i}") for i, m in enumerate(metrics_list)]
        q25, med, q75 = np.percentile(rs, [25, 50, 75])
        i_min = int(np.argmin(rs))
        i_max = int(np.argmax(rs))
        i_min_rms = int(np.argmin(rmss))
        per_ch.append(
            {
                "channel": str(cname),
                "mean_r": round(float(np.mean(rs)), 4),
                "median_r": round(float(med), 4),
                "q25_r": round(float(q25), 4),
                "q75_r": round(float(q75), 4),
                "iqr_r": round(float(q75 - q25), 4),
                "min_r": round(float(rs[i_min]), 4),
                "min_pid": str(pids[i_min]),
                "max_r": round(float(rs[i_max]), 4),
                "max_pid": str(pids[i_max]),
                "median_rms_mv": round(float(np.median(rmss)), 4),
                "min_rms_mv": round(float(rmss[i_min_rms]), 4),
                "min_rms_pid": str(pids[i_min_rms]),
            }
        )
    return macro, per_ch


def _compute_thorax_frame(
    torso_nodes_m: np.ndarray,
    heart_centroid_m: np.ndarray,
) -> Dict[str, Any]:
    """Extract heart centroid and thoracic slab bounding center & semi-axes (m)."""
    hz = float(heart_centroid_m[2])
    slab = np.abs(torso_nodes_m[:, 2] - hz) <= 0.12
    pts = torso_nodes_m[slab] if int(np.count_nonzero(slab)) >= 50 else torso_nodes_m
    xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    return {
        "heart_centroid_m": np.asarray(heart_centroid_m, dtype=np.float64),
        "x_mid": 0.5 * (xmin + xmax),
        "y_mid": 0.5 * (ymin + ymax),
        "Rx": max(0.5 * (xmax - xmin), 0.05),
        "Ry": max(0.5 * (ymax - ymin), 0.05),
    }


def _map_coords_anatomical(
    src_coords_m: np.ndarray,
    frame_src: Dict[str, Any],
    frame_dst: Dict[str, Any],
) -> np.ndarray:
    """Heart-centered anatomical LPS coordinate transfer from BodyParts3D to external torso."""
    p = np.atleast_2d(np.asarray(src_coords_m, dtype=np.float64))
    hz0 = float(frame_src["heart_centroid_m"][2])
    hz1 = float(frame_dst["heart_centroid_m"][2])

    qx = frame_dst["x_mid"] + ((p[:, 0] - frame_src["x_mid"]) / frame_src["Rx"]) * frame_dst["Rx"]
    qy = frame_dst["y_mid"] + ((p[:, 1] - frame_src["y_mid"]) / frame_src["Ry"]) * frame_dst["Ry"]
    qz = hz1 + ((p[:, 2] - hz0) / frame_src["Rx"]) * frame_dst["Rx"]
    return np.column_stack([qx, qy, qz])


def _build_idw_interp_matrix(
    target_coords_m: np.ndarray,
    vest_coords_m: np.ndarray,
    k_nbrs: int = 4,
    snap_tol_m: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return sparse interpolation matrix W (N_tgt, N_vest) and nearest distances (m)."""
    tree = cKDTree(vest_coords_m)
    k_eff = min(k_nbrs, vest_coords_m.shape[0])
    dists, idx = tree.query(target_coords_m, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    n_tgt = target_coords_m.shape[0]
    W = np.zeros((n_tgt, vest_coords_m.shape[0]), dtype=np.float64)
    for i in range(n_tgt):
        if dists[i, 0] < snap_tol_m:
            W[i, idx[i, 0]] = 1.0
        else:
            w = 1.0 / (dists[i] + 1e-3) ** 2
            w /= float(np.sum(w))
            for col, weight in zip(idx[i], w):
                W[i, int(col)] += float(weight)
    return W, dists[:, 0]


def _lopo_tune_and_fit_ridge(
    X_list: Sequence[np.ndarray],
    Y_list: Sequence[np.ndarray],
    alpha_grid: Tuple[float, ...] = (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0),
) -> Tuple[np.ndarray, float]:
    """Select Ridge regularization inside training folds (zero held-out leakage)."""
    n = len(X_list)
    if n >= 3:
        best_alpha = alpha_grid[2]
        best_mse = float("inf")
        for alpha in alpha_grid:
            sq = 0.0
            cnt = 0
            for h in range(n):
                X_tr = np.hstack([x for i, x in enumerate(X_list) if i != h])
                Y_tr = np.hstack([y for i, y in enumerate(Y_list) if i != h])
                T_h = _solve_ridge(X_tr, Y_tr, alpha)
                err = Y_list[h] - (T_h @ X_list[h])
                sq += float(np.sum(err * err))
                cnt += err.size
            mse = sq / max(cnt, 1)
            if mse < best_mse:
                best_mse = mse
                best_alpha = float(alpha)
    else:
        best_alpha = alpha_grid[2]

    T_full = _solve_ridge(np.hstack(list(X_list)), np.hstack(list(Y_list)), best_alpha)
    return T_full, float(best_alpha)


def _prepare_simulator_models(
    sim_root: Path,
) -> Dict[str, Any]:
    """Load BodyParts3D FEM simulator, solve/cache all 4 layouts, and build zero-shot bridges."""
    print("=== Building BodyParts3D Simulator Transfer Operators (8-lead & V1-V6) ===")
    t0 = time.perf_counter()
    msh_path = sim_root / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
    cache_12_path = sim_root / "meshes" / "bodyparts3d_torso" / "virtual_12lead_cache.npz"
    cache_skin_path = sim_root / "meshes" / "bodyparts3d_torso" / "skin_electrode_cache.npz"

    mesh = load_bodyparts3d_torso(msh_path)
    partitions = partition_heart_wall(mesh)
    operator = HeartLeadOperator(mesh, partitions)
    engine = CardiacTMPEngine(mesh, partitions)
    cache_12 = get_or_compute_12lead_fields(mesh, partitions, cache_12_path)

    # Volume-weighted HeartWall centroid + BodyParts3D thoracic frame
    htets = mesh.tets[np.flatnonzero(mesh.heart_tet_mask)]
    _, hvols = compute_tet_gradients_and_volumes(mesh.points, htets)
    hc = (
        mesh.points[htets[:, 0]]
        + mesh.points[htets[:, 1]]
        + mesh.points[htets[:, 2]]
        + mesh.points[htets[:, 3]]
    ) * 0.25
    heart_centroid_0 = np.average(hc, axis=0, weights=hvols)
    frame_bp3d = _compute_thorax_frame(mesh.points[mesh.skin_node_indices], heart_centroid_0)

    M_12 = build_standard_12lead_channel_matrix(cache_12.electrode_names)
    psi_12_heart = M_12 @ cache_12.psi_electrodes_heart
    W_12, _ = operator.compute_weights(psi_12_heart)
    L_12_reg, L_12_vent, _ = operator.compute_lead_vectors(psi_12_heart)

    lead_weights: Dict[str, np.ndarray] = {"std12": W_12}
    regional_weights: Dict[str, np.ndarray] = {}
    layout_meta: Dict[str, Dict[str, Any]] = {}

    solver = None
    for lname in LAYOUT_ORDER:
        specs = EXTRA_LAYOUT_COORDS[lname]
        e_names = tuple(nm for nm, _ in specs)
        targets_m = np.array([xyz for _, xyz in specs], dtype=np.float64)
        node_ids, _ = snap_points_to_skin_nodes(mesh, targets_m)
        coords_m = mesh.points[node_ids].copy()

        psi_skin_heart, solver = get_or_solve_skin_nodes(
            mesh, partitions, node_ids, cache_path=cache_skin_path, solver=solver, rtol=1e-9
        )
        R_ref, ch_names = build_referencing_matrix(e_names, mode="shared_ref")
        psi_strap = R_ref @ psi_skin_heart
        W_strap, W_strap_reg = operator.compute_weights(psi_strap)
        L_strap_reg, L_strap_vent, L_strap_reg_rms = operator.compute_lead_vectors(
            psi_strap, W_regional=W_strap_reg
        )

        lead_weights[lname] = W_strap
        regional_weights[lname] = W_strap_reg
        layout_meta[lname] = {
            "electrode_names": e_names,
            "node_ids": node_ids,
            "coords_m": coords_m,
            "channel_names": ch_names,
            "R_ref": R_ref,
            "L_strap_reg": L_strap_reg,
            "L_strap_vent": L_strap_vent,
            "L_strap_reg_rms": L_strap_reg_rms,
        }

    del solver
    gc.collect()

    # Project full training + heldout beat bank across W_12 and all 4 layouts in one pass
    _, waveforms_mv, reg_waveforms_mv = project_weights_across_pathology_bank(
        engine, lead_weights=lead_weights, regional_weights=regional_weights, fs=500.0, duration_s=1.0
    )

    std12_mv = waveforms_mv["std12"]
    L_v6_reg = L_12_reg[6:, :, :] - L_12_reg[6:, :, :].mean(axis=0, keepdims=True)
    L_v6_vent = L_12_vent[6:, :] - L_12_vent[6:, :].mean(axis=0, keepdims=True)
    X_v6_probes = L_v6_reg.reshape(6, -1)

    layouts_fit: Dict[str, Dict[str, Any]] = {}
    for lname in LAYOUT_ORDER:
        lm = layout_meta[lname]
        bridge = fit_clinical_transfer_matrices(
            layout_name=lname,
            referencing_mode="shared_ref",
            electrode_names=lm["electrode_names"],
            electrode_node_ids=lm["node_ids"],
            electrode_coords_m=lm["coords_m"],
            channel_names=lm["channel_names"],
            referencing_matrix=lm["R_ref"],
            L_strap_reg=lm["L_strap_reg"],
            L_strap_vent=lm["L_strap_vent"],
            L_strap_reg_rms=lm["L_strap_reg_rms"],
            L_12_reg=L_12_reg,
            L_12_vent=L_12_vent,
            strap_waveforms_mv=waveforms_mv[lname],
            std12_waveforms_mv=std12_mv,
            strap_reg_waveforms_mv=reg_waveforms_mv[lname],
        )

        # Probes-only 8-lead transfer matrices (zero synthetic waveforms; source-covariance ablation)
        L_8_reg = L_12_reg[[0, 1, 6, 7, 8, 9, 10, 11], :, :]
        X_8_probes = L_8_reg.reshape(8, -1)
        Y_probes = lm["L_strap_reg"].reshape(len(lm["channel_names"]), -1)
        T_probes_ui_8 = _solve_ridge(X_8_probes, Y_probes, alpha=1e-2)
        T_probes_loro_8, alpha_probes_8 = _fit_probes_only_loro(L_8_reg, lm["L_strap_reg"])

        # Zero-shot avg-ref [V1..V6] -> strap matrix for anterior/lateral KIT Clinical array
        X_v6_train = [
            std12_mv[k][6:, :] - std12_mv[k][6:, :].mean(axis=0, keepdims=True)
            for k in DEFAULT_TRAIN_PATHOLOGIES
        ]
        Y_train = [waveforms_mv[lname][k] for k in DEFAULT_TRAIN_PATHOLOGIES]
        T_fem_v6, alpha_v6 = _fit_ridge_with_loo_cv(X_v6_train, Y_train, X_v6_probes, Y_probes)
        T_probes_ui_v6 = _solve_ridge(X_v6_probes, Y_probes, alpha=1e-2)
        T_probes_loro_v6, alpha_probes_v6 = _fit_probes_only_loro(L_v6_reg, lm["L_strap_reg"])
        T_dipole_v6 = lm["L_strap_vent"] @ _regularized_pinv_dipole(L_v6_vent)

        layouts_fit[lname] = {
            "bridge": bridge,
            "coords_m": lm["coords_m"],
            "R_ref": lm["R_ref"],
            "channel_names": lm["channel_names"],
            "T_probes_ui_8": T_probes_ui_8,
            "T_probes_loro_8": T_probes_loro_8,
            "alpha_probes_8": float(alpha_probes_8),
            "T_fem_v6": T_fem_v6,
            "T_probes_ui_v6": T_probes_ui_v6,
            "T_probes_loro_v6": T_probes_loro_v6,
            "alpha_probes_v6": float(alpha_probes_v6),
            "T_dipole_v6": T_dipole_v6,
            "alpha_v6": float(alpha_v6),
        }
        print(
            f"  [{SHORT_LAYOUT_LABELS[lname]}] kappa_3D={bridge.orthogonality.kappa_3d:.3f}, "
            f"eff_rank={bridge.orthogonality.effective_rank:.3f}, "
            f"sim_fwd_R2={bridge.heldout_forward_r2:.4f}, sim_inv_R2={bridge.heldout_inverse_r2:.4f}"
        )

    del engine, operator, mesh, partitions, waveforms_mv, reg_waveforms_mv
    gc.collect()
    print(f"  Simulator preparation finished in {time.perf_counter() - t0:.2f}s.")
    return {
        "frame_bp3d": frame_bp3d,
        "layouts": layouts_fit,
    }


def _run_bratislava_validation(
    dataset_dir: Path,
    sim_models: Dict[str, Any],
) -> Dict[str, Any]:
    """Test 3A & part of 3D: Validate zero-shot + LOPO empirical across 13 Bratislava patients."""
    print("\n=== Test 3A: Bratislava 2026 Challenge (13 Real Human Patients) ===")
    frame0 = sim_models["frame_bp3d"]
    prec_targets_0 = np.array(
        [STANDARD_9_ELECTRODE_TARGETS[nm] for nm in ("V1", "V2", "V3", "V4", "V5", "V6")],
        dtype=np.float64,
    )

    pairs = [
        ("Train", dataset_dir / "AllTrainingSignals.zip", dataset_dir / "TrainingGeometries.zip"),
        ("Test", dataset_dir / "Bratislava-TestingData.zip", dataset_dir / "Bratislava-TestingGeometries.zip"),
    ]

    patients_raw: List[Dict[str, Any]] = []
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

                # Baseline subtract then common-average re-reference 128-vest potentials (cancels unknown CMS)
                pv = _baseline_correct(np.asarray(ts["potvals"], dtype=np.float64), edge_frac=0.10)
                pv_car = pv - pv.mean(axis=0, keepdims=True)
                ev = _baseline_correct(np.asarray(ecg["potvals"], dtype=np.float64), edge_frac=0.10)
                lbl_idx = {str(lbl).strip(): i for i, lbl in enumerate(ecg["leadlabels"])}

                v16_q = _map_coords_anatomical(prec_targets_0, frame0, frame_p)
                W_v16, d_v16 = _build_idw_interp_matrix(v16_q, vest_coords_m)
                V16 = W_v16 @ pv_car
                E_8 = np.vstack([ev[lbl_idx["I"]], ev[lbl_idx["II"]], V16])

                strap_Y: Dict[str, np.ndarray] = {}
                strap_dists_mm: Dict[str, List[float]] = {}
                for lname, linfo in sim_models["layouts"].items():
                    q_strap = _map_coords_anatomical(linfo["coords_m"], frame0, frame_p)
                    W_st, d_st = _build_idw_interp_matrix(q_strap, vest_coords_m)
                    strap_Y[lname] = linfo["R_ref"] @ (W_st @ pv)  # shared_ref cancels CMS identically
                    strap_dists_mm[lname] = (d_st * 1000.0).tolist()

                patients_raw.append(
                    {
                        "pid": pid,
                        "split": split_name,
                        "E_8": E_8,
                        "strap_Y": strap_Y,
                        "v16_nearest_mm": (d_v16 * 1000.0).tolist(),
                        "strap_nearest_mm": strap_dists_mm,
                    }
                )

    per_layout_summary: Dict[str, Any] = {}
    for lname in LAYOUT_ORDER:
        linfo = sim_models["layouts"][lname]
        bridge = linfo["bridge"]
        T_fem_8 = bridge.T_fem_8
        T_probes_ui_8 = linfo["T_probes_ui_8"]
        T_probes_loro_8 = linfo["T_probes_loro_8"]
        T_dip_8 = bridge.T_dipole_8
        ch_names = linfo["channel_names"]

        E_list = [p["E_8"] for p in patients_raw]
        Y_list = [p["strap_Y"][lname] for p in patients_raw]
        n_pat = len(patients_raw)

        fem_metrics: List[Dict[str, Any]] = []
        p_ui_metrics: List[Dict[str, Any]] = []
        p_loro_metrics: List[Dict[str, Any]] = []
        dip_metrics: List[Dict[str, Any]] = []
        lopo_fwd_metrics: List[Dict[str, Any]] = []
        oracle_metrics: List[Dict[str, Any]] = []
        lopo_inv_metrics: List[Dict[str, Any]] = []
        all_dists_mm: List[float] = []

        for idx_p, pat in enumerate(patients_raw):
            E_p = pat["E_8"]
            Y_p = pat["strap_Y"][lname]
            all_dists_mm.extend(pat["strap_nearest_mm"][lname])

            m_fem = _eval_pred(Y_p, T_fem_8 @ E_p)
            m_fem["pid"] = pat["pid"]
            m_fem["split"] = pat["split"]
            fem_metrics.append(m_fem)

            m_pui = _eval_pred(Y_p, T_probes_ui_8 @ E_p)
            m_pui["pid"] = pat["pid"]
            p_ui_metrics.append(m_pui)

            m_ploro = _eval_pred(Y_p, T_probes_loro_8 @ E_p)
            m_ploro["pid"] = pat["pid"]
            p_loro_metrics.append(m_ploro)

            m_dip = _eval_pred(Y_p, T_dip_8 @ E_p)
            m_dip["pid"] = pat["pid"]
            dip_metrics.append(m_dip)

            # LOPO empirical forward (train on remaining 12 patients)
            T_lopo_f, _ = _lopo_tune_and_fit_ridge(
                [e for i, e in enumerate(E_list) if i != idx_p],
                [y for i, y in enumerate(Y_list) if i != idx_p],
            )
            m_lf = _eval_pred(Y_p, T_lopo_f @ E_p)
            m_lf["pid"] = pat["pid"]
            lopo_fwd_metrics.append(m_lf)

            # Within-patient linear ceiling (Oracle)
            T_or = _solve_ridge(E_p, Y_p, alpha=1e-4)
            m_or = _eval_pred(Y_p, T_or @ E_p)
            m_or["pid"] = pat["pid"]
            oracle_metrics.append(m_or)

            # LOPO empirical INVERSE reconstruction: Strap(K) -> Clinical 8 leads
            T_lopo_inv, _ = _lopo_tune_and_fit_ridge(
                [y for i, y in enumerate(Y_list) if i != idx_p],
                [e for i, e in enumerate(E_list) if i != idx_p],
            )
            m_inv = _eval_pred(E_p, T_lopo_inv @ Y_p)
            m_inv["pid"] = pat["pid"]
            lopo_inv_metrics.append(m_inv)

        def _agg(ms: List[Dict[str, Any]], key: str) -> Tuple[float, float]:
            vals = [m[key] for m in ms]
            return round(float(np.mean(vals)), 4), round(float(np.median(vals)), 4)

        fem_r_m, fem_r_med = _agg(fem_metrics, "pearson_r_global")
        fem_rg_m, fem_rg_med = _agg(fem_metrics, "r2_gain")
        fem_rraw_m, fem_rraw_med = _agg(fem_metrics, "r2_raw")
        fem_ch_macro, fem_per_channel = _summarize_channel_stats(fem_metrics, ch_names)
        pui_ch_macro, _ = _summarize_channel_stats(p_ui_metrics, ch_names)
        ploro_ch_macro, _ = _summarize_channel_stats(p_loro_metrics, ch_names)
        dip_ch_macro, _ = _summarize_channel_stats(dip_metrics, ch_names)
        dip_r_m, dip_r_med = _agg(dip_metrics, "pearson_r_global")
        dip_rg_m, dip_rg_med = _agg(dip_metrics, "r2_gain")
        lf_r_m, lf_r_med = _agg(lopo_fwd_metrics, "pearson_r_global")
        lf_rg_m, lf_rg_med = _agg(lopo_fwd_metrics, "r2_gain")
        or_rg_m, or_rg_med = _agg(oracle_metrics, "r2_raw")
        inv_r_m, inv_r_med = _agg(lopo_inv_metrics, "pearson_r_global")
        inv_r2_m, inv_r2_med = _agg(lopo_inv_metrics, "r2_raw")

        # Keep waveform sample for median-r patient on sub-pectoral 4-pad layout
        order_idx = np.argsort([m["pearson_r_global"] for m in fem_metrics])
        med_p_idx = int(order_idx[len(order_idx) // 2])
        med_pat = patients_raw[med_p_idx]

        per_layout_summary[lname] = {
            "n_patients": n_pat,
            "channel_names": list(ch_names),
            "median_pad_vest_dist_mm": round(float(np.median(all_dists_mm)), 2),
            "max_pad_vest_dist_mm": round(float(np.max(all_dists_mm)), 2),
            "zero_shot_fem": {
                "mean_r": fem_r_m,
                "median_r": fem_r_med,
                "mean_r_ch": fem_ch_macro["unweighted_mean_r"],
                **fem_ch_macro,
                "mean_r2_raw": fem_rraw_m,
                "median_r2_raw": fem_rraw_med,
                "mean_r2_gain": fem_rg_m,
                "median_r2_gain": fem_rg_med,
                "per_channel_summary": fem_per_channel,
            },
            "zero_shot_probes_ui": {
                "alpha": 1e-2,
                "mean_r": _agg(p_ui_metrics, "pearson_r_global")[0],
                "median_r": _agg(p_ui_metrics, "pearson_r_global")[1],
                **pui_ch_macro,
                "mean_r2_raw": _agg(p_ui_metrics, "r2_raw")[0],
                "mean_r2_gain": _agg(p_ui_metrics, "r2_gain")[0],
            },
            "zero_shot_probes_loro": {
                "alpha": linfo["alpha_probes_8"],
                "mean_r": _agg(p_loro_metrics, "pearson_r_global")[0],
                "median_r": _agg(p_loro_metrics, "pearson_r_global")[1],
                **ploro_ch_macro,
                "mean_r2_raw": _agg(p_loro_metrics, "r2_raw")[0],
                "mean_r2_gain": _agg(p_loro_metrics, "r2_gain")[0],
            },
            "zero_shot_dipole": {
                "mean_r": dip_r_m,
                "median_r": dip_r_med,
                **dip_ch_macro,
                "mean_r2_raw": _agg(dip_metrics, "r2_raw")[0],
                "mean_r2_gain": dip_rg_m,
                "median_r2_gain": dip_rg_med,
            },
            "lopo_empirical_forward": {
                "mean_r": lf_r_m,
                "median_r": lf_r_med,
                "mean_r2_raw": _agg(lopo_fwd_metrics, "r2_raw")[0],
                "mean_r2_gain": lf_rg_m,
                "median_r2_gain": lf_rg_med,
            },
            "within_patient_oracle": {
                "mean_r": _agg(oracle_metrics, "pearson_r_global")[0],
                "mean_r2_raw": or_rg_m,
                "median_r2_raw": or_rg_med,
            },
            "lopo_inverse_strap_to_8": {
                "mean_r": inv_r_m,
                "median_r": inv_r_med,
                "mean_r2_raw": inv_r2_m,
                "median_r2_raw": inv_r2_med,
            },
            "per_patient_fem": fem_metrics,
            "per_patient_lopo_inv": lopo_inv_metrics,
            "median_patient_example": {
                "pid": med_pat["pid"],
                "Y_true": med_pat["strap_Y"][lname].tolist(),
                "Y_pred_fem": (T_fem_8 @ med_pat["E_8"]).tolist(),
                "gain": fem_metrics[med_p_idx]["gain_scalar"],
            },
        }
        print(
            f"  [{SHORT_LAYOUT_LABELS[lname]}] vest_med={per_layout_summary[lname]['median_pad_vest_dist_mm']:.1f}mm | "
            f"FEM pooled_r={fem_r_m:.3f}, ch_med_r={fem_ch_macro['unweighted_median_r']:.3f} (IQR={fem_ch_macro['unweighted_iqr_r']:.3f}), "
            f"ProbesUI r={per_layout_summary[lname]['zero_shot_probes_ui']['mean_r']:.3f}, "
            f"ProbesLORO r={per_layout_summary[lname]['zero_shot_probes_loro']['mean_r']:.3f} | "
            f"LOPO_inv R2={inv_r2_m:.3f}"
        )

    all_v16_mm = [d for p in patients_raw for d in p["v16_nearest_mm"]]
    return {
        "n_patients": len(patients_raw),
        "patient_ids": [p["pid"] for p in patients_raw],
        "v16_median_vest_dist_mm": round(float(np.median(all_v16_mm)), 2),
        "v16_max_vest_dist_mm": round(float(np.max(all_v16_mm)), 2),
        "layouts": per_layout_summary,
    }


def _run_kit_simulation_validation(
    kit_dir: Path,
    sim_models: Dict[str, Any],
) -> Dict[str, Any]:
    """Test 3B & part of 3D: Validate zero-shot + LOSO across 8 inhomogeneous KIT fine-FEM pacing runs."""
    print("\n=== Test 3B: KIT Simulation (8 Fine-FEM Ventricular Pacing Origins, 163 Electrodes) ===")
    frame0 = sim_models["frame_bp3d"]
    clinical_zip = kit_dir / "KIT-20-PVC_Clinical_1906-10-30.zip"
    sim_zip = kit_dir / "KIT-20-PVC_Simulation-1906-10-30_EP_EndoEpi.zip"
    pref = "KIT-20-PVC_Simulation-1906-10-30_EP_EndoEpi/"

    # Subject 20 CT thorax & heart centroid (shared coordinate system verified < 6.5 mm median surface fit)
    with zipfile.ZipFile(clinical_zip) as zc:
        tg_m = np.asarray(
            sio.loadmat(io.BytesIO(zc.read("Meshes/torso_geom.mat")), simplify_cells=True)["torso_geom"]["node"],
            dtype=np.float64,
        ) * 1e-3
        hg_m = np.asarray(
            sio.loadmat(io.BytesIO(zc.read("Meshes/heart_geom.mat")), simplify_cells=True)["heart_geom"]["node"],
            dtype=np.float64,
        ) * 1e-3

    frame_kit = _compute_thorax_frame(tg_m, hg_m.mean(axis=0))

    with zipfile.ZipFile(sim_zip) as zs:
        ep_sim_m = np.loadtxt(
            io.StringIO(zs.read(pref + "Registration/electrode_positions.txt").decode("utf-8"))
        ) * 1e-3
        d_reg, _ = cKDTree(tg_m).query(ep_sim_m)
        reg_med_mm = round(float(np.median(d_reg) * 1000.0), 2)

        # Clinical 9 electrodes in torso LPS space mapped onto the 163-electrode jacket
        names9 = ("RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6")
        targets9_0 = np.array([STANDARD_9_ELECTRODE_TARGETS[n] for n in names9], dtype=np.float64)
        q9 = _map_coords_anatomical(targets9_0, frame0, frame_kit)
        W9, d9 = _build_idw_interp_matrix(q9, ep_sim_m)
        M_12 = build_standard_12lead_channel_matrix(names9)
        M_8 = M_12[[0, 1, 6, 7, 8, 9, 10, 11], :]  # I, II, V1..V6

        sim_files = sorted(
            n for n in zs.namelist()
            if "/Simulation_Runs-BSPM/" in n and n.endswith(".mat") and "__MACOSX" not in n
        )

        # Precompute strap mapping matrices
        W_straps: Dict[str, np.ndarray] = {}
        strap_dists: Dict[str, List[float]] = {}
        for lname, linfo in sim_models["layouts"].items():
            qs = _map_coords_anatomical(linfo["coords_m"], frame0, frame_kit)
            W_s, d_s = _build_idw_interp_matrix(qs, ep_sim_m)
            W_straps[lname] = W_s
            strap_dists[lname] = (d_s * 1000.0).tolist()

        runs: List[Dict[str, Any]] = []
        for fn in sim_files:
            site = fn.split("/")[-1].replace("Simulation_", "").replace(".mat", "")
            d = sio.loadmat(io.BytesIO(zs.read(fn)), struct_as_record=False, squeeze_me=True)
            k_obj = [kk for kk in d if not kk.startswith("__")][0]
            pv = _baseline_correct(np.asarray(d[k_obj].potvals, dtype=np.float64), edge_frac=0.05)

            E_8 = M_8 @ (W9 @ pv)
            strap_Y = {
                lname: sim_models["layouts"][lname]["R_ref"] @ (W_straps[lname] @ pv)
                for lname in LAYOUT_ORDER
            }
            runs.append({"site": site, "E_8": E_8, "strap_Y": strap_Y})

    per_layout: Dict[str, Any] = {}
    for lname in LAYOUT_ORDER:
        linfo = sim_models["layouts"][lname]
        T_fem_8 = linfo["bridge"].T_fem_8
        T_probes_ui_8 = linfo["T_probes_ui_8"]
        T_probes_loro_8 = linfo["T_probes_loro_8"]
        T_dip_8 = linfo["bridge"].T_dipole_8

        E_list = [r["E_8"] for r in runs]
        Y_list = [r["strap_Y"][lname] for r in runs]

        fem_runs: List[Dict[str, Any]] = []
        pui_runs: List[Dict[str, Any]] = []
        ploro_runs: List[Dict[str, Any]] = []
        dip_runs: List[Dict[str, Any]] = []
        loso_inv_runs: List[Dict[str, Any]] = []
        for idx_r, r in enumerate(runs):
            mf = _eval_pred(r["strap_Y"][lname], T_fem_8 @ r["E_8"])
            mf["site"] = r["site"]
            fem_runs.append(mf)

            mp1 = _eval_pred(r["strap_Y"][lname], T_probes_ui_8 @ r["E_8"])
            mp1["site"] = r["site"]
            pui_runs.append(mp1)

            mp2 = _eval_pred(r["strap_Y"][lname], T_probes_loro_8 @ r["E_8"])
            mp2["site"] = r["site"]
            ploro_runs.append(mp2)

            md = _eval_pred(r["strap_Y"][lname], T_dip_8 @ r["E_8"])
            md["site"] = r["site"]
            dip_runs.append(md)

            T_loso_inv, _ = _lopo_tune_and_fit_ridge(
                [y for i, y in enumerate(Y_list) if i != idx_r],
                [e for i, e in enumerate(E_list) if i != idx_r],
            )
            mi = _eval_pred(r["E_8"], T_loso_inv @ r["strap_Y"][lname])
            mi["site"] = r["site"]
            loso_inv_runs.append(mi)

        per_layout[lname] = {
            "median_pad_vest_dist_mm": round(float(np.median(strap_dists[lname])), 2),
            "fem_mean_r": round(float(np.mean([m["pearson_r_global"] for m in fem_runs])), 4),
            "fem_median_r": round(float(np.median([m["pearson_r_global"] for m in fem_runs])), 4),
            "fem_unweighted_mean_r": round(float(np.mean([m["pearson_r_mean_ch"] for m in fem_runs])), 4),
            "fem_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in fem_runs])), 4),
            "fem_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in fem_runs])), 4),
            "probes_ui_mean_r": round(float(np.mean([m["pearson_r_global"] for m in pui_runs])), 4),
            "probes_ui_unweighted_mean_r": round(float(np.mean([m["pearson_r_mean_ch"] for m in pui_runs])), 4),
            "probes_ui_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in pui_runs])), 4),
            "probes_ui_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in pui_runs])), 4),
            "probes_loro_mean_r": round(float(np.mean([m["pearson_r_global"] for m in ploro_runs])), 4),
            "probes_loro_unweighted_mean_r": round(float(np.mean([m["pearson_r_mean_ch"] for m in ploro_runs])), 4),
            "probes_loro_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in ploro_runs])), 4),
            "probes_loro_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in ploro_runs])), 4),
            "dipole_mean_r": round(float(np.mean([m["pearson_r_global"] for m in dip_runs])), 4),
            "dipole_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in dip_runs])), 4),
            "dipole_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in dip_runs])), 4),
            "loso_inv_mean_r": round(float(np.mean([m["pearson_r_global"] for m in loso_inv_runs])), 4),
            "loso_inv_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in loso_inv_runs])), 4),
            "per_site_fem": fem_runs,
        }
        print(
            f"  [{SHORT_LAYOUT_LABELS[lname]}] FEM r={per_layout[lname]['fem_mean_r']:.3f} (R2_raw={per_layout[lname]['fem_mean_r2_raw']:.3f}), "
            f"ProbesUI r={per_layout[lname]['probes_ui_mean_r']:.3f} (R2_raw={per_layout[lname]['probes_ui_mean_r2_raw']:.3f}), "
            f"ProbesLORO r={per_layout[lname]['probes_loro_mean_r']:.3f} vs Dipole r={per_layout[lname]['dipole_mean_r']:.3f} | "
            f"LOSO_inv R2={per_layout[lname]['loso_inv_mean_r2_raw']:.3f}"
        )

    return {
        "n_pacing_sites": len(runs),
        "ep_to_torso_median_mm": reg_med_mm,
        "v16_median_vest_dist_mm": round(float(np.median(d9[3:] * 1000.0)), 2),
        "limb_targets_vest_dist_mm": [round(float(x * 1000.0), 1) for x in d9[:3]],
        "layouts": per_layout,
    }


def _run_kit_clinical_validation(
    kit_dir: Path,
    sim_models: Dict[str, Any],
) -> Dict[str, Any]:
    """Test 3C: Validate precordial [V1..V6] -> anterior strap across 39 real KIT Clinical runs."""
    print("\n=== Test 3C: KIT Clinical Subject 20 (39 Runs: 7 Pacing Sites + 9 Spontaneous PVCs) ===")
    frame0 = sim_models["frame_bp3d"]
    clinical_zip = kit_dir / "KIT-20-PVC_Clinical_1906-10-30.zip"

    # Evaluate all anterior/lateral layouts inside the 63-electrode clinical chest patch
    ant_layouts = [
        lname for lname in LAYOUT_ORDER if lname not in (SUBPEC_6_PAD_NAME, WIDE_6_PAD_NAME)
    ]
    v6_targets_0 = np.array(
        [STANDARD_9_ELECTRODE_TARGETS[n] for n in ("V1", "V2", "V3", "V4", "V5", "V6")],
        dtype=np.float64,
    )

    with zipfile.ZipFile(clinical_zip) as zc:
        tg_m = np.asarray(
            sio.loadmat(io.BytesIO(zc.read("Meshes/torso_geom.mat")), simplify_cells=True)["torso_geom"]["node"],
            dtype=np.float64,
        ) * 1e-3
        hg_m = np.asarray(
            sio.loadmat(io.BytesIO(zc.read("Meshes/heart_geom.mat")), simplify_cells=True)["heart_geom"]["node"],
            dtype=np.float64,
        ) * 1e-3
        ep_clin_m = np.asarray(
            sio.loadmat(io.BytesIO(zc.read("Meshes/electrode_positions.mat")), simplify_cells=True)["electrode_positions"]["node"],
            dtype=np.float64,
        ) * 1e-3

        frame_clin = _compute_thorax_frame(tg_m, hg_m.mean(axis=0))
        q_v6 = _map_coords_anatomical(v6_targets_0, frame0, frame_clin)
        W_v6, d_v6 = _build_idw_interp_matrix(q_v6, ep_clin_m)

        W_straps: Dict[str, np.ndarray] = {}
        d_straps_mm: Dict[str, List[float]] = {}
        for lname in ant_layouts:
            qs = _map_coords_anatomical(sim_models["layouts"][lname]["coords_m"], frame0, frame_clin)
            Ws, ds = _build_idw_interp_matrix(qs, ep_clin_m)
            W_straps[lname] = Ws
            d_straps_mm[lname] = (ds * 1000.0).tolist()

        run_files = sorted(
            n for n in zc.namelist() if n.startswith("Interventions/") and n.endswith(".mat")
        )
        runs: List[Dict[str, Any]] = []
        for fn in run_files:
            parts = fn.split("/")
            group = parts[1]  # InterventionPace1..7 or PVC
            bspm = sio.loadmat(io.BytesIO(zc.read(fn)), struct_as_record=False, squeeze_me=True)["bspm"]
            pv = _baseline_correct(np.asarray(bspm.potvals, dtype=np.float64), edge_frac=0.05)

            v6 = W_v6 @ pv
            # Common average across V1..V6 eliminates arbitrary clinical reference offset
            X_v6 = v6 - v6.mean(axis=0, keepdims=True)
            strap_Y = {
                lname: sim_models["layouts"][lname]["R_ref"] @ (W_straps[lname] @ pv)
                for lname in ant_layouts
            }
            runs.append({"file": parts[-1], "group": group, "X_v6": X_v6, "strap_Y": strap_Y})

    groups = sorted({r["group"] for r in runs})
    per_layout: Dict[str, Any] = {}
    for lname in ant_layouts:
        linfo = sim_models["layouts"][lname]
        T_fem_v6 = linfo["T_fem_v6"]
        T_pui_v6 = linfo["T_probes_ui_v6"]
        T_ploro_v6 = linfo["T_probes_loro_v6"]
        T_dip_v6 = linfo["T_dipole_v6"]

        fem_runs: List[Dict[str, Any]] = []
        pui_runs: List[Dict[str, Any]] = []
        ploro_runs: List[Dict[str, Any]] = []
        dip_runs: List[Dict[str, Any]] = []
        loso_runs: List[Dict[str, Any]] = []

        for g in groups:
            train_runs = [r for r in runs if r["group"] != g]
            test_runs = [r for r in runs if r["group"] == g]
            # Group-balanced training samples per pacing site
            by_g: Dict[str, List[int]] = {}
            for i, tr in enumerate(train_runs):
                by_g.setdefault(tr["group"], []).append(i)
            X_folds = [np.hstack([train_runs[i]["X_v6"] for i in idxs]) for idxs in by_g.values()]
            Y_folds = [np.hstack([train_runs[i]["strap_Y"][lname] for i in idxs]) for idxs in by_g.values()]
            T_loso, _ = _lopo_tune_and_fit_ridge(X_folds, Y_folds)

            for r in test_runs:
                Yt = r["strap_Y"][lname]
                Xr = r["X_v6"]
                mf = _eval_pred(Yt, T_fem_v6 @ Xr)
                mf["group"] = g
                fem_runs.append(mf)

                mp1 = _eval_pred(Yt, T_pui_v6 @ Xr)
                mp1["group"] = g
                pui_runs.append(mp1)

                mp2 = _eval_pred(Yt, T_ploro_v6 @ Xr)
                mp2["group"] = g
                ploro_runs.append(mp2)

                md = _eval_pred(Yt, T_dip_v6 @ Xr)
                md["group"] = g
                dip_runs.append(md)

                ml = _eval_pred(Yt, T_loso @ Xr)
                ml["group"] = g
                loso_runs.append(ml)

        pvc_fem = [m for m in fem_runs if m["group"] == "PVC"]
        pace_fem = [m for m in fem_runs if m["group"] != "PVC"]
        per_layout[lname] = {
            "median_pad_vest_dist_mm": round(float(np.median(d_straps_mm[lname])), 2),
            "fem_mean_r": round(float(np.mean([m["pearson_r_global"] for m in fem_runs])), 4),
            "fem_unweighted_mean_r": round(float(np.mean([m["pearson_r_mean_ch"] for m in fem_runs])), 4),
            "fem_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in fem_runs])), 4),
            "fem_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in fem_runs])), 4),
            "fem_pacing_mean_r": round(float(np.mean([m["pearson_r_global"] for m in pace_fem])), 4),
            "fem_pvc_mean_r": round(float(np.mean([m["pearson_r_global"] for m in pvc_fem])), 4),
            "probes_ui_mean_r": round(float(np.mean([m["pearson_r_global"] for m in pui_runs])), 4),
            "probes_ui_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in pui_runs])), 4),
            "probes_ui_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in pui_runs])), 4),
            "probes_loro_mean_r": round(float(np.mean([m["pearson_r_global"] for m in ploro_runs])), 4),
            "probes_loro_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in ploro_runs])), 4),
            "probes_loro_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in ploro_runs])), 4),
            "dipole_mean_r": round(float(np.mean([m["pearson_r_global"] for m in dip_runs])), 4),
            "dipole_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in dip_runs])), 4),
            "loso_mean_r": round(float(np.mean([m["pearson_r_global"] for m in loso_runs])), 4),
            "loso_mean_r2_raw": round(float(np.mean([m["r2_raw"] for m in loso_runs])), 4),
            "loso_mean_r2_gain": round(float(np.mean([m["r2_gain"] for m in loso_runs])), 4),
        }
        print(
            f"  [{SHORT_LAYOUT_LABELS[lname]}] pad_med={per_layout[lname]['median_pad_vest_dist_mm']:.1f}mm | "
            f"FEM_V1-6 r={per_layout[lname]['fem_mean_r']:.3f}, ProbesUI r={per_layout[lname]['probes_ui_mean_r']:.3f}, "
            f"ProbesLORO r={per_layout[lname]['probes_loro_mean_r']:.3f} | LOSO R2={per_layout[lname]['loso_mean_r2_raw']:.3f}"
        )

    return {
        "n_runs": len(runs),
        "n_groups": len(groups),
        "v16_median_vest_dist_mm": round(float(np.median(d_v6 * 1000.0)), 2),
        "layouts": per_layout,
    }


def _plot_bratislava_summary(
    brat: Dict[str, Any],
    out_png: Path,
) -> None:
    """Plot Test 3A multi-method comparison, per-patient performance, and real vs predicted strap beat."""
    sub_name = "Sub-Pectoral Staggered 3D Strap (4 pads)"
    fig = plt.figure(figsize=(16.0, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.22)

    # Panel 1: Primary 4 layouts — Pearson r by method
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(PRIMARY_LAYOUT_ORDER))
    w = 0.21
    r_dip = [brat["layouts"][l]["zero_shot_dipole"]["mean_r"] for l in PRIMARY_LAYOUT_ORDER]
    r_fem = [brat["layouts"][l]["zero_shot_fem"]["mean_r"] for l in PRIMARY_LAYOUT_ORDER]
    r_lopo = [brat["layouts"][l]["lopo_empirical_forward"]["mean_r"] for l in PRIMARY_LAYOUT_ORDER]
    r_or = [brat["layouts"][l]["within_patient_oracle"]["mean_r"] for l in PRIMARY_LAYOUT_ORDER]

    ax1.bar(x - 1.5 * w, r_dip, w, color="#8d99ae", label="Zero-Shot Dipole (T_dipole_8)")
    ax1.bar(x - 0.5 * w, r_fem, w, color="#1d3557", label="Zero-Shot FEM (T_fem_8)")
    ax1.bar(x + 0.5 * w, r_lopo, w, color="#2a9d8f", label="LOPO Real-Human Empirical (12-pat)")
    ax1.bar(x + 1.5 * w, r_or, w, color="#e9c46a", label="Within-Patient Linear Ceiling")
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LAYOUT_LABELS[l] for l in PRIMARY_LAYOUT_ORDER], fontsize=8.5)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Mean Pearson r (13 Patients)", fontsize=9.5)
    ax1.set_title("Test 3A Forward Accuracy Across 13 Real Patients", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.8, loc="lower right")

    # Panel 2: Per-patient Pearson r & R2_gain on Sub-Pectoral 4-Pad Strap
    ax2 = fig.add_subplot(gs[0, 1])
    pm = brat["layouts"][sub_name]["per_patient_fem"]
    pids = [m["pid"] for m in pm]
    xp = np.arange(len(pids))
    prs = [m["pearson_r_global"] for m in pm]
    r2gs = [m["r2_gain"] for m in pm]
    cols_p = ["#457b9d" if m["split"] == "Train" else "#e63946" for m in pm]
    ax2.bar(xp - 0.18, prs, width=0.36, color=cols_p, label="Zero-Shot r (Blue=Archive-Train, Red=Archive-Test)")
    ax2.bar(xp + 0.18, np.clip(r2gs, -0.2, 1.0), width=0.36, color="#2a9d8f", alpha=0.85, label="Gain-Calibrated R^2")
    ax2.axhline(np.mean(prs), color="#1d3557", ls="--", lw=1.1, label=f"Mean Pooled r = {np.mean(prs):.3f}")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(pids, rotation=35, fontsize=8)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Score", fontsize=9.5)
    ax2.set_title("Zero-Shot T_fem_8 Across All 13 Patients (Sub-Pec 4-Pad)", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="lower right")

    # Panel 3 & 4: Median patient real vs zero-shot predicted waveforms (Sub-Pectoral 4-pad)
    med = brat["layouts"][sub_name]["median_patient_example"]
    Yt = np.asarray(med["Y_true"], dtype=np.float64)
    Yp = np.asarray(med["Y_pred_fem"], dtype=np.float64) * max(float(med["gain"]), 0.0)
    t_ms = np.arange(Yt.shape[1], dtype=np.float64)
    ch_names = sim_ch = ["E2 - E1", "E3 - E1", "E4 - E1"]
    ax3 = fig.add_subplot(gs[1, :])
    offset_step = 1.6
    for k in range(Yt.shape[0]):
        base = (Yt.shape[0] - 1 - k) * offset_step
        ax3.plot(t_ms, Yt[k] + base, color="#1d3557", lw=1.4, label="Real Measured Patient Strap" if k == 0 else None)
        ax3.plot(t_ms, Yp[k] + base, color="#e63946", ls="--", lw=1.35, label="Zero-Shot Physics T_fem_8 * E_8" if k == 0 else None)
        rk = float(np.corrcoef(Yt[k], Yp[k])[0, 1])
        ax3.text(12, base + 0.35, f"{ch_names[k]} (r={rk:.3f})", fontsize=8.5, fontweight="bold", color="#222222")
    ax3.set_xlim(0, t_ms[-1])
    ax3.set_xlabel("Time (ms @ 1 kHz)", fontsize=9.5)
    ax3.set_ylabel("Channel Potential + Offset (mV)", fontsize=9.5)
    ax3.set_title(
        f"Median Real Human Patient ({med['pid']}) — Sub-Pectoral Strap Real vs. Zero-Shot Physics Prediction",
        fontsize=10.5,
        fontweight="bold",
    )
    ax3.grid(alpha=0.22)
    ax3.legend(fontsize=8.8, loc="upper right")

    fig.suptitle(
        "Tier-3 Validation (Test 3A): Zero-Shot 3D FEM Clinical Transfer Across 13 Real Bratislava Patients",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_kit_and_ranking(
    kit_sim: Dict[str, Any],
    kit_clin: Dict[str, Any],
    ranking_summary: Dict[str, Any],
    out_png: Path,
) -> None:
    """Plot Tests 3B (KIT 8-site FEM), 3C (KIT Clinical 39 runs), and 3D (8-Layout Design Ranking)."""
    ranking = ranking_summary["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.6), gridspec_kw={"width_ratios": [1.0, 0.95, 1.35]})

    # Panel 1: KIT 8-site Fine-FEM Simulation (primary 4 layouts)
    ax = axes[0]
    x = np.arange(len(PRIMARY_LAYOUT_ORDER))
    w = 0.34
    ax.bar(x - w / 2, [kit_sim["layouts"][l]["dipole_mean_r"] for l in PRIMARY_LAYOUT_ORDER], w, color="#8d99ae", label="Zero-Shot Dipole")
    ax.bar(x + w / 2, [kit_sim["layouts"][l]["fem_mean_r"] for l in PRIMARY_LAYOUT_ORDER], w, color="#1d3557", label="Zero-Shot FEM (T_fem_8)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LAYOUT_LABELS[l] for l in PRIMARY_LAYOUT_ORDER], fontsize=8.2, rotation=12)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Mean Pearson r (8 Pacing Origins)", fontsize=9)
    ax.set_title("Test 3B: KIT Fine-FEM (8 Sites)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.92)

    # Panel 2: KIT Clinical Subject 20 (39 pacing/PVC runs, primary 3 anterior layouts)
    ax = axes[1]
    ant_layouts = [l for l in PRIMARY_LAYOUT_ORDER if l != SUBPEC_6_PAD_NAME]
    xa = np.arange(len(ant_layouts))
    w3 = 0.25
    ax.bar(xa - w3, [kit_clin["layouts"][l]["dipole_mean_r"] for l in ant_layouts], w3, color="#8d99ae", label="Dipole V1-6")
    ax.bar(xa, [kit_clin["layouts"][l]["fem_mean_r"] for l in ant_layouts], w3, color="#1d3557", label="FEM V1-6 Zero-Shot")
    ax.bar(xa + w3, [kit_clin["layouts"][l]["loso_mean_r"] for l in ant_layouts], w3, color="#2a9d8f", label="LOSO Patient Empirical")
    ax.set_xticks(xa)
    ax.set_xticklabels([SHORT_LAYOUT_LABELS[l] for l in ant_layouts], fontsize=8.5, rotation=10)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Mean Pearson r (39 Runs)", fontsize=9)
    ax.set_title("Test 3C: KIT Clinical (7 Pace + 9 PVC)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

    # Panel 3: 8-Layout Design Ranking (sorted horizontal paired bars for clean zero-overlap labeling)
    ax = axes[2]
    sorted_rows = sorted(ranking, key=lambda r: r["bratislava_lopo_inv_r2"])
    yr = np.arange(len(sorted_rows))
    h = 0.25
    ax.barh(yr - h, [r["kit_sim_loso_inv_r2"] for r in sorted_rows], h, color="#2a9d8f", label="KIT Fine-FEM LOSO Inv R^2")
    ax.barh(yr, [r["bratislava_lopo_inv_r2"] for r in sorted_rows], h, color="#e63946", label="Bratislava Real LOPO Inv R^2")
    ax.barh(yr + h, [r["sim_heldout_inv_r2"] for r in sorted_rows], h, color="#457b9d", label="BodyParts3D Sim Inv R^2")
    for idx_r, r in enumerate(sorted_rows):
        top_x = max(r["sim_heldout_inv_r2"], r["bratislava_lopo_inv_r2"], r["kit_sim_loso_inv_r2"])
        k_lbl = f"k3D={r['sim_kappa_3d']:.1e}" if r["sim_kappa_3d"] >= 1000.0 else f"k3D={r['sim_kappa_3d']:.1f}"
        ax.text(
            min(1.06, top_x + 0.015),
            idx_r,
            k_lbl,
            va="center",
            fontsize=7.6,
            fontweight="bold",
        )
    ax.set_yticks(yr)
    ax.set_yticklabels([SHORT_LAYOUT_LABELS[r["layout"]] for r in sorted_rows], fontsize=8.3)
    ax.set_xlim(0.0, 1.28)
    ax.set_xlabel("8-Lead Reconstruction R^2", fontsize=9)
    kb = ranking_summary["neg_kappa_3d_vs_bratislava_lopo"]
    sk = ranking_summary["sim_inv_r2_vs_kit_loso"]
    ax.set_title(
        f"Test 3D: 8-Layout Ranking (40,320 perms)\n"
        f"k3D vs Real rho={kb['rho']:.3f} (p={kb['p_exact_two_sided']:.4f}) | Sim vs KIT rho={sk['rho']:.3f} (p={sk['p_exact_two_sided']:.4f})",
        fontsize=9.3,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=7.4, loc="lower right", framealpha=0.92)

    fig.suptitle(
        "Tier-3 Validation (Tests 3B–3D): KIT Independent Benchmarks & 8-Layout Design Ranking",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _exact_spearman_permutation(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Compute exact Spearman rank correlation and vectorized discrete permutation p-values."""
    rx = rankdata(np.asarray(x, dtype=np.float64))
    ry = rankdata(np.asarray(y, dtype=np.float64))
    n = len(rx)
    if n <= 1:
        return {
            "n": n,
            "n_permutations": 1,
            "rho": 0.0,
            "p_exact_one_sided": 1.0,
            "p_exact_two_sided": 1.0,
        }
    rxc = rx - rx.mean()
    ryc = ry - ry.mean()
    rxc_norm = max(float(np.linalg.norm(rxc)), 1e-30)
    ryc_norm = max(float(np.linalg.norm(ryc)), 1e-30)
    rho_obs = float(np.dot(rxc, ryc) / (rxc_norm * ryc_norm))
    if n <= 8:
        perms = np.asarray(list(itertools.permutations(rxc)), dtype=np.float64)
        total = int(perms.shape[0])
        rhos = (perms @ ryc) / (rxc_norm * ryc_norm)
        p_one = float(np.mean(rhos >= rho_obs - 1e-12))
        p_two = float(np.mean(np.abs(rhos) >= abs(rho_obs) - 1e-12))
        return {
            "n": n,
            "n_permutations": total,
            "rho": round(rho_obs, 4),
            "p_exact_one_sided": round(p_one, 6),
            "p_exact_two_sided": round(p_two, 6),
        }
    sp = spearmanr(x, y)
    return {
        "n": n,
        "n_permutations": None,
        "rho": round(float(sp.statistic), 4),
        "p_exact_one_sided": None,
        "p_exact_two_sided": round(float(sp.pvalue), 6),
    }


def _compute_ranking_summary(ranking_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact discrete permutation rank statistics across all evaluated strap layouts."""
    n = len(ranking_rows)
    sim_inv = [r["sim_heldout_inv_r2"] for r in ranking_rows]
    neg_kap = [-r["sim_kappa_3d"] for r in ranking_rows]
    brat_inv = [r["bratislava_lopo_inv_r2"] for r in ranking_rows]
    kit_inv = [r["kit_sim_loso_inv_r2"] for r in ranking_rows]
    sb = _exact_spearman_permutation(sim_inv, brat_inv)
    n_perm = sb["n_permutations"] or 0
    return {
        "rows": ranking_rows,
        "p_value_method": f"exact_permutation_{n}_factorial_{n_perm}",
        "sim_inv_r2_vs_bratislava_lopo": sb,
        "neg_kappa_3d_vs_bratislava_lopo": _exact_spearman_permutation(neg_kap, brat_inv),
        "sim_inv_r2_vs_kit_loso": _exact_spearman_permutation(sim_inv, kit_inv),
        "neg_kappa_3d_vs_kit_loso": _exact_spearman_permutation(neg_kap, kit_inv),
    }


def _write_markdown(summary: Dict[str, Any], out_md: Path) -> None:
    """Write readable Markdown Tier-3 external validation summary."""
    brat = summary["test_3a_bratislava"]
    ksim = summary["test_3b_kit_simulation"]
    kclin = summary["test_3c_kit_clinical"]
    rank = summary["test_3d_layout_ranking"]

    lines = [
        "# Tier-3 Pillar 1 External BSPM & Clinical Transfer Validation Report",
        "",
        "Generated by `04_simulation/scripts/validate_tier3_external_bspm.py`.",
        "",
        "## Test 3A — Bratislava 2026 Challenge (13 Real Human Patients: `P001`–`P036`)",
        "",
        f"- Precordial `V1..V6` mapping median vest distance: **{brat['v16_median_vest_dist_mm']} mm** (max `{brat['v16_max_vest_dist_mm']} mm`)",
        "",
        "| Layout | Vest Med Dist | Dipole Mean r | FEM Pooled r (Med) | FEM Unweighted Ch Med r (IQR) | FEM R^2_raw (Med) | FEM R^2_gain (Med) | LOPO Empirical r / R^2_gain | Oracle R^2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for l in LAYOUT_ORDER:
        bl = brat["layouts"][l]
        zf = bl["zero_shot_fem"]
        zd = bl["zero_shot_dipole"]
        lf = bl["lopo_empirical_forward"]
        oc = bl["within_patient_oracle"]
        lines.append(
            f"| {SHORT_LAYOUT_LABELS[l]} | {bl['median_pad_vest_dist_mm']} mm | {zd['mean_r']:.3f} | "
            f"**{zf['mean_r']:.3f}** ({zf['median_r']:.3f}) | **{zf['unweighted_median_r']:.3f}** ({zf['unweighted_q25_r']:.3f}–{zf['unweighted_q75_r']:.3f}, IQR {zf['unweighted_iqr_r']:.3f}) | "
            f"{zf['mean_r2_raw']:.3f} ({zf['median_r2_raw']:.3f}) | "
            f"**{zf['mean_r2_gain']:.3f}** ({zf['median_r2_gain']:.3f}) | {lf['mean_r']:.3f} / {lf['mean_r2_gain']:.3f} | {oc['mean_r2_raw']:.3f} |"
        )

    # Per-channel breakdown for the 4 primary presets + full 13-patient Sub-Pec 4 diagnostic table
    lines.extend([
        "",
        "### Test 3A-ii — Per-Channel Unweighted Pearson r Across All 13 Bratislava Patients",
        "",
        "| Layout | Channel | Median r | IQR (Q25–Q75) | Min r (Patient) | Max r (Patient) | Median True RMS (mV) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for l in PRIMARY_LAYOUT_ORDER:
        for ch in brat["layouts"][l]["zero_shot_fem"]["per_channel_summary"]:
            lines.append(
                f"| {SHORT_LAYOUT_LABELS[l]} | `{ch['channel']}` | **{ch['median_r']:.3f}** | "
                f"{ch['iqr_r']:.3f} ({ch['q25_r']:.3f}–{ch['q75_r']:.3f}) | "
                f"{ch['min_r']:.3f} (`{ch['min_pid']}`) | {ch['max_r']:.3f} (`{ch['max_pid']}`) | {ch['median_rms_mv']:.3f} |"
            )

    sub_key = "Sub-Pectoral Staggered 3D Strap (4 pads)"
    lines.extend([
        "",
        "### Test 3A-iii — Per-Patient Diagnostic on `Sub-Pec 4 (Stag)` (Checking `P027 E3-E1`)",
        "",
        "| Patient | Archive Split | Pooled r | `E2 - E1` r (RMS mV) | `E3 - E1` r (RMS mV) | `E4 - E1` r (RMS mV) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for m in brat["layouts"][sub_key]["per_patient_fem"]:
        rs = m["per_channel_r"]
        rm = m["per_channel_rms_mv"]
        lines.append(
            f"| `{m['pid']}` | {m['split']} | {m['pearson_r_global']:.3f} | "
            f"{rs[0]:.3f} ({rm[0]:.3f}) | {rs[1]:.3f} ({rm[1]:.3f}) | {rs[2]:.3f} ({rm[2]:.3f}) |"
        )

    # Probes-only vs Probes + 8 synthetic beats ablation table
    lines.extend([
        "",
        "### Test 3A/3B/3C Ablation — 30 Probes Only vs. 30 Probes + 8 Synthetic Beats (Zero-Shot)",
        "",
        "| Cohort & Layout | Probes-Only UI (`a=1e-2`) r / ChMed / R^2_raw / R^2_gain | Probes-Only LORO r / ChMed / R^2_raw / R^2_gain | Full `T_fem` (30 Probes + 8 Beats) r / ChMed / R^2_raw / R^2_gain | Dipole r / R^2_gain |",
        "|---|---|---|---|---|",
    ])
    for l in PRIMARY_LAYOUT_ORDER:
        bl = brat["layouts"][l]
        pui = bl["zero_shot_probes_ui"]
        plo = bl["zero_shot_probes_loro"]
        zf = bl["zero_shot_fem"]
        zd = bl["zero_shot_dipole"]
        lines.append(
            f"| Bratislava — {SHORT_LAYOUT_LABELS[l]} | "
            f"{pui['mean_r']:.3f} / {pui['unweighted_median_r']:.3f} / {pui['mean_r2_raw']:.3f} / {pui['mean_r2_gain']:.3f} | "
            f"{plo['mean_r']:.3f} / {plo['unweighted_median_r']:.3f} / {plo['mean_r2_raw']:.3f} / {plo['mean_r2_gain']:.3f} | "
            f"**{zf['mean_r']:.3f}** / {zf['unweighted_median_r']:.3f} / {zf['mean_r2_raw']:.3f} / {zf['mean_r2_gain']:.3f} | "
            f"{zd['mean_r']:.3f} / {zd['mean_r2_gain']:.3f} |"
        )
    for l in PRIMARY_LAYOUT_ORDER:
        kl = ksim["layouts"][l]
        lines.append(
            f"| KIT Fine-FEM — {SHORT_LAYOUT_LABELS[l]} | "
            f"{kl['probes_ui_mean_r']:.3f} / {kl['probes_ui_unweighted_mean_r']:.3f} / {kl['probes_ui_mean_r2_raw']:.3f} / {kl['probes_ui_mean_r2_gain']:.3f} | "
            f"{kl['probes_loro_mean_r']:.3f} / {kl['probes_loro_unweighted_mean_r']:.3f} / {kl['probes_loro_mean_r2_raw']:.3f} / {kl['probes_loro_mean_r2_gain']:.3f} | "
            f"**{kl['fem_mean_r']:.3f}** / {kl['fem_unweighted_mean_r']:.3f} / {kl['fem_mean_r2_raw']:.3f} / {kl['fem_mean_r2_gain']:.3f} | "
            f"{kl['dipole_mean_r']:.3f} / {kl['dipole_mean_r2_gain']:.3f} |"
        )
    for l in PRIMARY_LAYOUT_ORDER:
        if l not in kclin["layouts"]:
            continue
        cl = kclin["layouts"][l]
        lines.append(
            f"| KIT Clinical — {SHORT_LAYOUT_LABELS[l]} | "
            f"{cl['probes_ui_mean_r']:.3f} / — / {cl['probes_ui_mean_r2_raw']:.3f} / {cl['probes_ui_mean_r2_gain']:.3f} | "
            f"{cl['probes_loro_mean_r']:.3f} / — / {cl['probes_loro_mean_r2_raw']:.3f} / {cl['probes_loro_mean_r2_gain']:.3f} | "
            f"**{cl['fem_mean_r']:.3f}** / {cl['fem_unweighted_mean_r']:.3f} / {cl['fem_mean_r2_raw']:.3f} / {cl['fem_mean_r2_gain']:.3f} | "
            f"{cl['dipole_mean_r']:.3f} / {cl['dipole_mean_r2_gain']:.3f} |"
        )

    lines.extend([
        "",
        "## Test 3B — KIT Fine-FEM Simulation (8 Ventricular Pacing Origins, 163 Electrodes)",
        "",
        f"- Subject 20 registration: `electrode_positions.txt` -> `torso_geom.mat` median distance = **{ksim['ep_to_torso_median_mm']} mm** (`V1..V6` vest median = `{ksim['v16_median_vest_dist_mm']} mm`)",
        "",
        "| Layout | Pad Vest Med | Dipole Mean r | FEM Mean r (Med) | FEM R^2_raw | FEM R^2_gain | Dipole R^2_gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for l in LAYOUT_ORDER:
        kl = ksim["layouts"][l]
        lines.append(
            f"| {SHORT_LAYOUT_LABELS[l]} | {kl['median_pad_vest_dist_mm']} mm | {kl['dipole_mean_r']:.3f} | "
            f"**{kl['fem_mean_r']:.3f}** ({kl['fem_median_r']:.3f}) | {kl['fem_mean_r2_raw']:.3f} | "
            f"**{kl['fem_mean_r2_gain']:.3f}** | {kl['dipole_mean_r2_gain']:.3f} |"
        )

    lines.extend([
        "",
        "## Test 3C — KIT Clinical Subject 20 (39 Real Clinical Runs: 7 Pacing Sites + 9 PVCs)",
        "",
        f"- Anterior/lateral 63-electrode patch (`V1..V6` median dist = `{kclin['v16_median_vest_dist_mm']} mm`), zero-shot avg-ref `[V1..V6] -> strap`:",
        "",
        "| Layout | Pad Vest Med | Dipole Mean r | FEM Mean r | Pace r / PVC r | FEM R^2_gain | LOSO Empirical r / R^2_raw |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for l in LAYOUT_ORDER:
        if l not in kclin["layouts"]:
            continue
        cl = kclin["layouts"][l]
        lines.append(
            f"| {SHORT_LAYOUT_LABELS[l]} | {cl['median_pad_vest_dist_mm']} mm | {cl['dipole_mean_r']:.3f} | "
            f"**{cl['fem_mean_r']:.3f}** | {cl['fem_pacing_mean_r']:.3f} / {cl['fem_pvc_mean_r']:.3f} | "
            f"**{cl['fem_mean_r2_gain']:.3f}** | {cl['loso_mean_r']:.3f} / {cl['loso_mean_r2_raw']:.3f} |"
        )

    sb = rank["sim_inv_r2_vs_bratislava_lopo"]
    kb = rank["neg_kappa_3d_vs_bratislava_lopo"]
    sk = rank["sim_inv_r2_vs_kit_loso"]
    kk = rank["neg_kappa_3d_vs_kit_loso"]
    n_layouts = kb["n"]
    n_perms = kb["n_permutations"]
    lines.extend([
        "",
        f"## Test 3D — {n_layouts}-Layout Strap Design Ranking (Simulated vs. Real Human & Independent FEM)",
        "",
        f"- **Exact Permutation Spearman Tests** (`n = {n_layouts}` layouts, `{n_perms:,}` exact permutations):",
        f"  - `-kappa_3D` vs. Real-Human `Bratislava LOPO inv_r2`: **rho = {kb['rho']:.3f}** (exact 1-sided `p = {kb['p_exact_one_sided']:.5f}`, 2-sided `p = {kb['p_exact_two_sided']:.5f}`)",
        f"  - `sim_heldout_inv_r2` vs. Independent `KIT Fine-FEM LOSO inv_r2`: **rho = {sk['rho']:.3f}** (exact 1-sided `p = {sk['p_exact_one_sided']:.5f}`, 2-sided `p = {sk['p_exact_two_sided']:.5f}`)",
        f"  - `sim_heldout_inv_r2` vs. Real-Human `Bratislava LOPO inv_r2`: **rho = {sb['rho']:.3f}** (exact 1-sided `p = {sb['p_exact_one_sided']:.5f}`, 2-sided `p = {sb['p_exact_two_sided']:.5f}`)",
        f"  - `-kappa_3D` vs. Independent `KIT Fine-FEM LOSO inv_r2`: **rho = {kk['rho']:.3f}** (exact 1-sided `p = {kk['p_exact_one_sided']:.5f}`, 2-sided `p = {kk['p_exact_two_sided']:.5f}`)",
        "",
        "| Layout | Sim kappa_3D | Sim Eff Rank | Sim Inv R^2 | Bratislava LOPO Inv R^2 (Mean r) | KIT Fine-FEM LOSO Inv R^2 (Mean r) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in rank["rows"]:
        k_str = f"{row['sim_kappa_3d']:.2e}" if row["sim_kappa_3d"] >= 1000.0 else f"{row['sim_kappa_3d']:.2f}"
        lines.append(
            f"| {SHORT_LAYOUT_LABELS[row['layout']]} | {k_str} | {row['sim_effective_rank']:.3f} | "
            f"{row['sim_heldout_inv_r2']:.4f} | **{row['bratislava_lopo_inv_r2']:.4f}** ({row['bratislava_lopo_inv_r']:.3f}) | "
            f"**{row['kit_sim_loso_inv_r2']:.4f}** ({row['kit_sim_loso_inv_r']:.3f}) |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    ok_tier3, missing_tier3 = check_tier3_datasets(SIM_ROOT)
    if not ok_tier3:
        print(format_missing_tier3_message(missing_tier3, SIM_ROOT), file=sys.stderr)
        raise SystemExit(1)

    ds_root = SIM_ROOT / "meshes" / "tier3_datasets"
    brat_dir = ds_root / "bratislava_2026_challenge"
    kit_dir = ds_root / "kit"

    out_dir = SIM_ROOT / "logs" / "tier3_external"
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_models = _prepare_simulator_models(SIM_ROOT)
    brat_res = _run_bratislava_validation(brat_dir, sim_models)
    kit_sim_res = _run_kit_simulation_validation(kit_dir, sim_models)
    kit_clin_res = _run_kit_clinical_validation(kit_dir, sim_models)

    # Test 3D: Compile 4-layout design ranking table & Spearman correlation
    ranking_rows: List[Dict[str, Any]] = []
    for lname in LAYOUT_ORDER:
        bridge = sim_models["layouts"][lname]["bridge"]
        bl = brat_res["layouts"][lname]
        kl = kit_sim_res["layouts"][lname]
        ranking_rows.append(
            {
                "layout": lname,
                "sim_kappa_3d": round(float(bridge.orthogonality.kappa_3d), 4),
                "sim_effective_rank": round(float(bridge.orthogonality.effective_rank), 4),
                "sim_heldout_fwd_r2": round(float(bridge.heldout_forward_r2), 4),
                "sim_heldout_inv_r2": round(float(bridge.heldout_inverse_r2), 4),
                "bratislava_lopo_inv_r2": bl["lopo_inverse_strap_to_8"]["mean_r2_raw"],
                "bratislava_lopo_inv_r": bl["lopo_inverse_strap_to_8"]["mean_r"],
                "kit_sim_loso_inv_r2": kl["loso_inv_mean_r2_raw"],
                "kit_sim_loso_inv_r": kl["loso_inv_mean_r"],
            }
        )

    ranking_summary = _compute_ranking_summary(ranking_rows)

    png_brat = out_dir / "tier3_bratislava_zeroshot_summary.png"
    png_kit_rank = out_dir / "tier3_kit_pacing_and_layout_ranking.png"
    _plot_bratislava_summary(brat_res, png_brat)
    _plot_kit_and_ranking(kit_sim_res, kit_clin_res, ranking_summary, png_kit_rank)

    # Strip waveform array bloat from per-patient JSON summary while keeping all scalar metrics
    brat_json = dict(brat_res)
    brat_json["layouts"] = {}
    for l, ld in brat_res["layouts"].items():
        ld_clean = dict(ld)
        ld_clean.pop("median_patient_example", None)
        brat_json["layouts"][l] = ld_clean

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "artifacts": {
            "bratislava_png": str(png_brat),
            "kit_ranking_png": str(png_kit_rank),
        },
        "test_3a_bratislava": brat_json,
        "test_3b_kit_simulation": kit_sim_res,
        "test_3c_kit_clinical": kit_clin_res,
        "test_3d_layout_ranking": ranking_summary,
    }

    out_json = out_dir / "tier3_external_validation.json"
    out_md = out_dir / "tier3_external_validation.md"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown(summary, out_md)
    print(f"\n=== Tier-3 External BSPM Validation Complete in {summary['elapsed_s']}s ===")
    print(f"Report: {out_md}")


if __name__ == "__main__":
    main()
