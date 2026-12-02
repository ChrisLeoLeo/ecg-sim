"""Step 3: Clinical 12-lead <-> chest-strap transfer bridge and 3D localization analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from .cardiac_tmp_engine import (
    CardiacTMPEngine,
    DEFAULT_REGION_SIGMA_SCALE,
    HEART_REGION_NAMES,
    HeartPartitions,
    STANDARD_12_LEAD_NAMES,
    assemble_nodal_lead_weights,
    project_regional_weights,
)
from .fem_leadfield import LeadFieldSolver, compute_tet_gradients_and_volumes
from .mesh_loader import TorsoMesh


# Canonical anatomical coordinate labels matching verified BodyParts3D LPS axes:
#   axis 0 = X (Left-Right):        +X Left,      -X Right
#   axis 1 = Y (Anterior-Posterior): -Y Anterior,  +Y Posterior
#   axis 2 = Z (Superior-Inferior): +Z Superior,  -Z Inferior
ANATOMICAL_AXIS_LABELS: Tuple[str, str, str] = (
    "X (Left-Right)",
    "Y (Anterior-Posterior)",
    "Z (Superior-Inferior)",
)

INDEPENDENT_8_LEADS: Tuple[str, ...] = (
    "I", "II", "V1", "V2", "V3", "V4", "V5", "V6"
)

# Column indices of INDEPENDENT_8_LEADS inside STANDARD_12_LEAD_NAMES
IDX_8_IN_12: Tuple[int, ...] = (0, 1, 6, 7, 8, 9, 10, 11)

# Exact algebraic Einthoven + Goldberger expansion from 8 independent leads -> 12 standard leads
EXPAND_8_TO_12_MATRIX: np.ndarray = np.array(
    [
        [ 1.0,  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # I
        [ 0.0,  1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # II
        [-1.0,  1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # III = II - I
        [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # aVR = -(I + II)/2
        [ 1.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # aVL = I - II/2
        [-0.5,  1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # aVF = II - I/2
        [ 0.0,  0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # V1
        [ 0.0,  0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # V2
        [ 0.0,  0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # V3
        [ 0.0,  0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # V4
        [ 0.0,  0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # V5
        [ 0.0,  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # V6
    ],
    dtype=np.float64,
)

DEFAULT_PROBES_UI_ALPHA: float = 1e-2

DEFAULT_TRAIN_PATHOLOGIES: Tuple[str, ...] = (
    "normal",
    "ischemia_anterior",
    "ischemia_lateral",
    "ischemia_inferior",
    "rbbb",
    "lbbb",
    "pvc_rv",
    "pvc_lv_lateral",
)

# Strictly held out from Ridge fitting to verify out-of-sample generalization
DEFAULT_HELDOUT_SPECS: Tuple[Tuple[str, float, str], ...] = (
    ("ischemia_posterior", 1.0, "ischemia_posterior"),
    ("pvc_lv_inferior", 1.0, "pvc_lv_inferior"),
    ("long_qt", 1.0, "long_qt"),
    ("afib", 1.0, "afib"),
    ("ischemia_anterior", 0.25, "ischemia_anterior@0.25"),
)


def select_8_from_12_leads(signals_12: np.ndarray) -> np.ndarray:
    """Extract the 8 independent clinical leads [I, II, V1..V6] from a (12, ...) array."""
    return np.asarray(signals_12, dtype=np.float64)[list(IDX_8_IN_12), ...]


def expand_8_to_12_leads(signals_8: np.ndarray) -> np.ndarray:
    """Algebraically expand (8, ...) [I, II, V1..V6] to standard (12, ...) leads."""
    arr = np.asarray(signals_8, dtype=np.float64)
    if arr.shape[0] != 8:
        raise ValueError(f"Expected leading dimension 8, got shape {arr.shape}")
    return np.einsum("ij,j...->i...", EXPAND_8_TO_12_MATRIX, arr)


@dataclass(frozen=True)
class OrthogonalityMetrics:
    """3D anatomical orthogonality & conditioning summary for a strap lead configuration."""

    channel_names: Tuple[str, ...]
    axis_labels: Tuple[str, str, str]
    singular_values_3d: np.ndarray          # (3,) descending in m^-1
    kappa_3d: float                         # sigma_1 / max(sigma_3, 1e-12)
    kappa_2d: float                         # sigma_1 / max(sigma_2, 1e-12)
    effective_rank: float                   # spectral entropy rank in [1.0, 3.0]
    min_axis_rms_ratio: float               # min_axis_l2 / max_axis_l2
    axis_l2_norm: Dict[str, float]          # L2 lead sensitivity per anatomical axis
    axis_energy_share: Dict[str, float]     # fraction of total squared magnitude per axis
    axis_max_cosine: Dict[str, float]       # max_k |L_k . e_axis| / ||L_k||
    axis_min_angle_deg: Dict[str, float]    # min angle in degrees to each anatomical axis

    def to_dict(self) -> Dict[str, object]:
        """Convert metrics into a JSON-serializable summary dictionary."""
        return {
            "channel_names": list(self.channel_names),
            "axis_labels": list(self.axis_labels),
            "singular_values_3d": [float(v) for v in self.singular_values_3d],
            "kappa_3d": float(self.kappa_3d),
            "kappa_2d": float(self.kappa_2d),
            "effective_rank": float(self.effective_rank),
            "min_axis_rms_ratio": float(self.min_axis_rms_ratio),
            "axis_l2_norm": {k: float(v) for k, v in self.axis_l2_norm.items()},
            "axis_energy_share": {k: float(v) for k, v in self.axis_energy_share.items()},
            "axis_max_cosine": {k: float(v) for k, v in self.axis_max_cosine.items()},
            "axis_min_angle_deg": {k: float(v) for k, v in self.axis_min_angle_deg.items()},
        }


@dataclass
class TransferBridgeResult:
    """Complete clean base Step 3 evaluation for one chest-strap configuration."""

    layout_name: str
    referencing_mode: str
    electrode_names: Tuple[str, ...]
    electrode_node_ids: np.ndarray          # (N_elec,)
    electrode_coords_m: np.ndarray          # (N_elec, 3)
    channel_names: Tuple[str, ...]
    referencing_matrix: np.ndarray          # (K, N_elec)

    L_strap_vent: np.ndarray                # (K, 3)
    L_8_vent: np.ndarray                    # (8, 3)
    L_12_vent: np.ndarray                   # (12, 3)
    L_strap_reg: np.ndarray                 # (K, 10, 3)
    L_strap_reg_rms: np.ndarray             # (K, 10)
    L_12_reg: np.ndarray                    # (12, 10, 3)

    orthogonality: OrthogonalityMetrics
    S_geo_pct: np.ndarray                   # (K, 10) proximity sensitivity %
    A_energy_pct: np.ndarray                # (K, 10) dynamic beat energy %
    clinical_lead_corr: np.ndarray          # (K, 12) Pearson r vs 12 leads

    T_dipole_8: np.ndarray                  # (K, 8)
    T_dipole_12: np.ndarray                 # (K, 12)
    T_fem_8: np.ndarray                     # (K, 8)
    T_fem_12: np.ndarray                    # (K, 12)
    T_strap_to_8: np.ndarray                # (8, K)
    T_strap_to_12: np.ndarray               # (12, K)
    T_probes_ui_8: np.ndarray               # (K, 8) probes-only alpha=1e-2
    T_probes_ui_12: np.ndarray              # (K, 12)
    T_probes_loro_8: np.ndarray             # (K, 8) probes-only LORO-CV
    T_probes_loro_12: np.ndarray            # (K, 12)
    T_probes_strap_to_8: np.ndarray         # (8, K) probes-only inverse alpha=1e-2
    T_probes_strap_to_12: np.ndarray        # (12, K)
    selected_ridge_alpha: float
    selected_inv_ridge_alpha: float
    probes_ui_alpha: float
    selected_probes_loro_alpha: float

    train_forward_r2: float
    train_forward_nrmse: float
    heldout_forward_r2: float
    heldout_forward_nrmse: float
    heldout_dipole_r2: float
    heldout_dipole_nrmse: float
    heldout_inverse_r2: float
    heldout_inverse_nrmse: float
    heldout_probes_ui_r2: float
    heldout_probes_ui_nrmse: float
    heldout_probes_loro_r2: float
    heldout_probes_loro_nrmse: float
    heldout_probes_inverse_r2: float
    heldout_probes_inverse_nrmse: float
    per_pathology_heldout_r2: Dict[str, float] = field(default_factory=dict)
    per_pathology_heldout_probes_ui_r2: Dict[str, float] = field(default_factory=dict)


@dataclass
class SlipPerturbationVariant:
    """Evaluated small mechanical slip perturbation relative to a clean strap base."""

    scenario_name: str
    direction: str
    requested_shift_cm: float
    actual_shifts_cm: np.ndarray            # (N_elec,)
    actual_mean_shift_cm: float
    electrode_node_ids: np.ndarray          # (N_elec,)
    electrode_coords_m: np.ndarray          # (N_elec, 3)
    T_dipole_8: np.ndarray                  # (K, 8)
    T_fem_8: np.ndarray                     # (K, 8)
    T_fem_12: np.ndarray                    # (K, 12)
    T_strap_to_8: np.ndarray                # (8, K)
    T_probes_ui_8: np.ndarray               # (K, 8)
    T_probes_ui_12: np.ndarray              # (K, 12)
    T_probes_loro_8: np.ndarray             # (K, 8)
    T_probes_strap_to_8: np.ndarray         # (8, K)
    heldout_forward_r2: float
    heldout_probes_ui_r2: float
    waveform_nrmse_vs_clean: float
    waveform_corr_vs_clean: float
    matrix_rel_diff_vs_clean: float
    probes_matrix_rel_diff_vs_clean: float


def snap_points_to_skin_nodes(
    mesh: TorsoMesh,
    target_coords_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Snap target 3D points (N, 3) in meters onto nearest outer skin mesh nodes."""
    coords = np.atleast_2d(np.asarray(target_coords_m, dtype=np.float64))
    skin_pts = mesh.points[mesh.skin_node_indices]
    tree = cKDTree(skin_pts)
    dists, local_idx = tree.query(coords)
    node_ids = mesh.skin_node_indices[local_idx].astype(np.int32)
    return node_ids, dists.astype(np.float64)


def _resolve_electrode_index(
    ref: Union[int, str],
    electrode_names: Tuple[str, ...],
) -> int:
    if isinstance(ref, (int, np.integer)):
        idx = int(ref)
        if not (0 <= idx < len(electrode_names)):
            raise IndexError(f"Electrode index {idx} out of range 0..{len(electrode_names) - 1}")
        return idx
    if ref not in electrode_names:
        raise KeyError(f"Electrode name {ref!r} not in {electrode_names}")
    return electrode_names.index(ref)


def build_referencing_matrix(
    electrode_names: Sequence[str],
    mode: str = "shared_ref",
    pairs: Optional[Sequence[Tuple[Union[int, str], Union[int, str]]]] = None,
    ref_electrode: Optional[Union[int, str]] = None,
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Construct channel referencing matrix R (K, N_elec) for a physical pad set.

    Supported modes:
      - ``"bipolar"``: differential pairs V_pos - V_neg (defaults to adjacent chain).
      - ``"shared_ref"``: single shared reference V_i - V_ref (ADS1294 topology).
      - ``"avg_ref"``: common average reference V_i - mean_j(V_j).
    """
    names = tuple(electrode_names)
    n_elec = len(names)
    if n_elec < 2:
        raise ValueError(f"Need at least 2 electrodes, got {n_elec}")

    norm_mode = mode.strip().lower()
    if norm_mode == "bipolar":
        resolved_pairs = (
            [(i, i + 1) for i in range(n_elec - 1)] if pairs is None else list(pairs)
        )
        if not resolved_pairs:
            raise ValueError("Bipolar mode requires at least one (pos, neg) pair")
        R = np.zeros((len(resolved_pairs), n_elec), dtype=np.float64)
        ch_names: List[str] = []
        for row, (pos, neg) in enumerate(resolved_pairs):
            i_pos = _resolve_electrode_index(pos, names)
            i_neg = _resolve_electrode_index(neg, names)
            if i_pos == i_neg:
                raise ValueError(f"Degenerate bipolar pair ({pos}, {neg})")
            R[row, i_pos] += 1.0
            R[row, i_neg] -= 1.0
            ch_names.append(f"{names[i_pos]}-{names[i_neg]}")
        return R, tuple(ch_names)

    if norm_mode in ("shared_ref", "shared"):
        ref_idx = 0 if ref_electrode is None else _resolve_electrode_index(ref_electrode, names)
        ref_label = names[ref_idx]
        other_indices = [i for i in range(n_elec) if i != ref_idx]
        R = np.zeros((len(other_indices), n_elec), dtype=np.float64)
        ch_names = []
        for row, idx in enumerate(other_indices):
            R[row, idx] = 1.0
            R[row, ref_idx] = -1.0
            ch_names.append(f"{names[idx]}-{ref_label}")
        return R, tuple(ch_names)

    if norm_mode in ("avg_ref", "common_avg"):
        R = np.eye(n_elec, dtype=np.float64) - (1.0 / float(n_elec))
        ch_names = [f"{name}-AVG" for name in names]
        return R, tuple(ch_names)

    raise ValueError(f"Unknown referencing mode {mode!r}; expected bipolar, shared_ref, or avg_ref")


def read_cached_skin_rtols(
    cache_path: Optional[Union[str, Path]],
    partitions: HeartPartitions,
) -> Dict[int, float]:
    """Return {skin_node_id: solved_rtol} for all cached nodes matching partitions."""
    if cache_path is None:
        return {}
    cpath = Path(cache_path)
    if not cpath.exists():
        return {}
    rtols: Dict[int, float] = {}
    with np.load(cpath, allow_pickle=False) as data:
        if (
            "heart_node_ids" in data
            and data["heart_node_ids"].shape == partitions.heart_node_ids.shape
            and np.array_equal(data["heart_node_ids"], partitions.heart_node_ids)
        ):
            stored_ids = data["skin_node_ids"]
            stored_rtols = (
                data["skin_rtols"]
                if "skin_rtols" in data
                else np.full(len(stored_ids), 1e-9, dtype=np.float64)
            )
            for sid, tol in zip(stored_ids, stored_rtols):
                rtols[int(sid)] = float(tol)
    return rtols


def get_or_solve_skin_nodes(
    mesh: TorsoMesh,
    partitions: HeartPartitions,
    node_ids: Sequence[int],
    cache_path: Optional[Union[str, Path]] = None,
    solver: Optional[LeadFieldSolver] = None,
    rtol: float = 1e-9,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> Tuple[np.ndarray, Optional[LeadFieldSolver]]:
    """Return reciprocal potentials (len(node_ids), N_hnodes) on HeartWall with rtol-aware caching."""
    requested = [int(nid) for nid in node_ids]
    skin_set = set(int(s) for s in mesh.skin_node_indices)
    bad = [nid for nid in requested if nid not in skin_set]
    if bad:
        raise ValueError(f"Electrode node IDs {bad} are not on the outer skin surface")

    n_hnodes = len(partitions.heart_node_ids)
    cached_map: Dict[int, np.ndarray] = {}
    cached_rtols: Dict[int, float] = {}
    cpath = Path(cache_path) if cache_path is not None else None

    if cpath is not None and cpath.exists():
        with np.load(cpath, allow_pickle=False) as data:
            if (
                "heart_node_ids" in data
                and data["heart_node_ids"].shape == partitions.heart_node_ids.shape
                and np.array_equal(data["heart_node_ids"], partitions.heart_node_ids)
            ):
                stored_ids = data["skin_node_ids"]
                stored_psi = data["psi_heart"]
                stored_rtols = (
                    data["skin_rtols"]
                    if "skin_rtols" in data
                    else np.full(len(stored_ids), 1e-9, dtype=np.float64)
                )
                for idx, sid in enumerate(stored_ids):
                    cached_map[int(sid)] = np.array(stored_psi[idx], dtype=np.float64)
                    cached_rtols[int(sid)] = float(stored_rtols[idx])

    target_rtol = float(rtol)
    missing = list(
        dict.fromkeys(
            nid
            for nid in requested
            if nid not in cached_map or cached_rtols.get(nid, 1.0) > target_rtol * 1.05
        )
    )
    if missing:
        if solver is None:
            solver = LeadFieldSolver(mesh, rtol=target_rtol)
        total_missing = len(missing)
        for done_idx, nid in enumerate(missing):
            if progress_callback is not None:
                progress_callback(done_idx, total_missing, nid)
            psi_full, _ = solver.solve_electrode(nid, rtol=target_rtol)
            cached_map[nid] = np.asarray(psi_full[partitions.heart_node_ids], dtype=np.float64)
            cached_rtols[nid] = target_rtol
        if progress_callback is not None:
            progress_callback(total_missing, total_missing, missing[-1])

        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            all_ids = np.array(sorted(cached_map.keys()), dtype=np.int32)
            all_psi = np.vstack([cached_map[sid] for sid in all_ids]).astype(np.float64)
            all_rtols = np.array([cached_rtols[sid] for sid in all_ids], dtype=np.float64)
            tmp_path = cpath.with_suffix(".tmp.npz")
            np.savez(
                tmp_path,
                skin_node_ids=all_ids,
                heart_node_ids=partitions.heart_node_ids,
                psi_heart=all_psi,
                skin_rtols=all_rtols,
            )
            tmp_path.replace(cpath)

    if not requested:
        return np.zeros((0, n_hnodes), dtype=np.float64), solver

    out = np.vstack([cached_map[nid] for nid in requested]).astype(np.float64)
    return out, solver


class HeartLeadOperator:
    """Pre-assembled sparse regional operators for millisecond live nodal weights & lead vectors."""

    def __init__(
        self,
        mesh: TorsoMesh,
        partitions: HeartPartitions,
        sigma_i: float = 0.14,
        region_sigma_scale: Optional[Dict[str, float]] = None,
        chunk_size: int = 300_000,
    ) -> None:
        n_hnodes = len(partitions.heart_node_ids)
        n_regions = len(partitions.region_names)
        scale_map = DEFAULT_REGION_SIGMA_SCALE if region_sigma_scale is None else region_sigma_scale
        reg_scales = np.array(
            [float(scale_map.get(rname, 1.0)) for rname in partitions.region_names],
            dtype=np.float64,
        )
        self.atrial_reg_mask = np.array(
            [rname in ("RA", "LA") for rname in partitions.region_names],
            dtype=bool,
        )
        self.vent_reg_mask = ~self.atrial_reg_mask

        self.K_reg: List[csr_matrix] = [
            csr_matrix((n_hnodes, n_hnodes), dtype=np.float64) for _ in range(n_regions)
        ]
        self.D_reg = np.zeros((n_regions, 3, n_hnodes), dtype=np.float64)
        self.reg_weight_sum = np.zeros(n_regions, dtype=np.float64)

        htet_global = partitions.heart_tet_ids
        htet_local = partitions.local_tets
        tet_reg = partitions.tet_region_ids
        is_atr = partitions.is_atrial_node
        is_vent = partitions.is_ventricular_node
        n_htets = len(htet_global)

        for start in range(0, n_htets, chunk_size):
            end = min(start + chunk_size, n_htets)
            lt = htet_local[start:end]
            pure_atr = np.all(is_atr[lt], axis=1)
            pure_vent = np.all(is_vent[lt], axis=1)
            keep = pure_atr | pure_vent
            if not np.any(keep):
                continue

            gt = mesh.tets[htet_global[start:end][keep]]
            lt = lt[keep]
            reg = tet_reg[start:end][keep]

            grads, vols = compute_tet_gradients_and_volumes(mesh.points, gt)
            weights = vols * sigma_i * reg_scales[reg]
            np.add.at(self.reg_weight_sum, reg, weights)

            g_dot = np.einsum("epi,eqi->epq", grads, grads) * weights[:, None, None]
            w_grads = grads * weights[:, None, None]  # (m, 4, 3)

            for r_id in range(n_regions):
                rm = reg == r_id
                if not np.any(rm):
                    continue
                lt_r = lt[rm]
                rows = np.repeat(lt_r, 4, axis=1).ravel()
                cols = np.tile(lt_r, (1, 4)).ravel()
                vals = g_dot[rm].ravel()
                self.K_reg[r_id] = self.K_reg[r_id] + coo_matrix(
                    (vals, (rows, cols)), shape=(n_hnodes, n_hnodes), dtype=np.float64
                ).tocsr()

                wg_r = w_grads[rm]
                flat_nodes = lt_r.ravel()
                for ax in range(3):
                    np.add.at(self.D_reg[r_id, ax], flat_nodes, wg_r[:, :, ax].ravel())

        self.vent_total_weight = max(float(self.reg_weight_sum[self.vent_reg_mask].sum()), 1e-30)

    def compute_weights(self, psi_channels_heart: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact (W_total (K, N_hnodes), W_regional (K, 10, N_hnodes))."""
        n_channels, n_hnodes = psi_channels_heart.shape
        n_regions = len(self.K_reg)
        W_regional = np.zeros((n_channels, n_regions, n_hnodes), dtype=np.float64)
        for k in range(n_channels):
            psi_k = psi_channels_heart[k]
            for r_id, kr in enumerate(self.K_reg):
                W_regional[k, r_id] = -(kr @ psi_k)
        W_total = W_regional.sum(axis=1)
        return W_total, W_regional

    def compute_lead_vectors(
        self,
        psi_channels_heart: np.ndarray,
        W_regional: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return exact (L_reg (K, 10, 3), L_vent (K, 3), L_reg_rms (K, 10))."""
        if W_regional is None:
            _, W_regional = self.compute_weights(psi_channels_heart)

        L_reg = np.einsum("kn,man->kma", psi_channels_heart, self.D_reg)
        L_vent = L_reg[:, self.vent_reg_mask, :].sum(axis=1) / self.vent_total_weight

        # Exact bilinear energy identity: sum_{e in m} w_e ||L_k(e)||^2 = psi_k^T K_m psi_k = -psi_k . W_reg[k, m]
        sq_sum = np.maximum(
            -np.einsum("kn,kmn->km", psi_channels_heart, W_regional),
            0.0,
        )
        L_reg_rms = np.sqrt(sq_sum / np.maximum(self.reg_weight_sum[None, :], 1e-30))
        return L_reg, L_vent, L_reg_rms


def compute_regional_lead_vectors(
    mesh: TorsoMesh,
    partitions: HeartPartitions,
    psi_channels_heart: np.ndarray,
    sigma_i: float = 0.14,
    region_sigma_scale: Optional[Dict[str, float]] = None,
    chunk_size: int = 300_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mass-weighted regional lead vectors (K, 10, 3), mean ventricular (K, 3), and RMS (K, 10).

    Follows exact pure-chamber tet filtering (excluding mixed AV-ring tetrahedra) and the
    Helmholtz reciprocity sign convention L_k(e) = sum_p psi_k(e, p) * grad N_p(e).
    """
    n_channels = psi_channels_heart.shape[0]
    n_regions = len(partitions.region_names)

    scale_map = DEFAULT_REGION_SIGMA_SCALE if region_sigma_scale is None else region_sigma_scale
    reg_scales = np.array(
        [float(scale_map.get(rname, 1.0)) for rname in partitions.region_names],
        dtype=np.float64,
    )
    atrial_reg_mask = np.array(
        [rname in ("RA", "LA") for rname in partitions.region_names],
        dtype=bool,
    )

    L_reg = np.zeros((n_channels, n_regions, 3), dtype=np.float64)
    reg_norm_sq_sum = np.zeros((n_channels, n_regions), dtype=np.float64)
    reg_weight_sum = np.zeros(n_regions, dtype=np.float64)

    htet_global = partitions.heart_tet_ids
    htet_local = partitions.local_tets
    tet_reg = partitions.tet_region_ids
    is_atr = partitions.is_atrial_node
    is_vent = partitions.is_ventricular_node
    n_htets = len(htet_global)

    for start in range(0, n_htets, chunk_size):
        end = min(start + chunk_size, n_htets)
        lt = htet_local[start:end]
        pure_atr = np.all(is_atr[lt], axis=1)
        pure_vent = np.all(is_vent[lt], axis=1)
        keep = pure_atr | pure_vent
        if not np.any(keep):
            continue

        gt = mesh.tets[htet_global[start:end][keep]]
        lt = lt[keep]
        reg = tet_reg[start:end][keep]

        grads, vols = compute_tet_gradients_and_volumes(mesh.points, gt)
        weights = vols * sigma_i * reg_scales[reg]
        np.add.at(reg_weight_sum, reg, weights)

        for k in range(n_channels):
            psi_loc = psi_channels_heart[k, lt]  # (m, 4)
            L_e = np.einsum("ep,epi->ei", psi_loc, grads)  # (m, 3) in m^-1
            L_e_sq = np.sum(L_e * L_e, axis=1) * weights
            L_e_w = L_e * weights[:, None]
            for r_id in range(n_regions):
                rm = reg == r_id
                if np.any(rm):
                    L_reg[k, r_id] += L_e_w[rm].sum(axis=0)
                    reg_norm_sq_sum[k, r_id] += L_e_sq[rm].sum()

    # Mass-weighted average lead-field vector over all ventricular regions (in m^-1)
    vent_reg_mask = ~atrial_reg_mask
    vent_total_weight = max(float(reg_weight_sum[vent_reg_mask].sum()), 1e-30)
    L_vent = L_reg[:, vent_reg_mask, :].sum(axis=1) / vent_total_weight

    # Weighted RMS magnitude (m^-1) per cardiac region for spatial proximity sensitivity
    L_reg_rms = np.sqrt(reg_norm_sq_sum / np.maximum(reg_weight_sum[None, :], 1e-30))
    return L_reg, L_vent, L_reg_rms


def compute_orthogonality_metrics(
    L_vent: np.ndarray,
    channel_names: Sequence[str],
    axis_labels: Tuple[str, str, str] = ANATOMICAL_AXIS_LABELS,
) -> OrthogonalityMetrics:
    """Evaluate 3D SVD conditioning, spectral effective rank, and per-axis anatomical coverage."""
    L = np.asarray(L_vent, dtype=np.float64)
    if L.ndim != 2 or L.shape[1] != 3:
        raise ValueError(f"Expected L_vent with shape (K, 3), got {L.shape}")

    _, s, _ = np.linalg.svd(L, full_matrices=False)
    s3 = np.zeros(3, dtype=np.float64)
    s3[: min(len(s), 3)] = s[: min(len(s), 3)]

    s0 = max(float(s3[0]), 1e-12)
    kappa_2d = float(s0 / max(float(s3[1]), 1e-12))
    kappa_3d = float(s0 / max(float(s3[2]), 1e-12))

    energy_sv = s3 ** 2
    total_sv_energy = max(float(energy_sv.sum()), 1e-30)
    probs = energy_sv / total_sv_energy
    pos_probs = probs[probs > 1e-15]
    effective_rank = float(np.exp(-np.sum(pos_probs * np.log(pos_probs))))

    axis_sq = np.sum(L ** 2, axis=0)  # (3,) for X, Y, Z
    axis_norms = np.sqrt(axis_sq)
    total_sq = max(float(axis_sq.sum()), 1e-30)
    row_norms = np.maximum(np.linalg.norm(L, axis=1), 1e-12)
    abs_cos = np.abs(L) / row_norms[:, None]

    l2_dict: Dict[str, float] = {}
    share_dict: Dict[str, float] = {}
    cos_dict: Dict[str, float] = {}
    angle_dict: Dict[str, float] = {}
    for ax_idx, label in enumerate(axis_labels):
        max_cos = float(np.clip(abs_cos[:, ax_idx].max(), 0.0, 1.0)) if L.shape[0] else 0.0
        l2_dict[label] = float(axis_norms[ax_idx])
        share_dict[label] = float(axis_sq[ax_idx] / total_sq)
        cos_dict[label] = max_cos
        angle_dict[label] = float(np.degrees(np.arccos(max_cos)))

    min_axis_rms_ratio = float(axis_norms.min() / max(float(axis_norms.max()), 1e-12))
    return OrthogonalityMetrics(
        channel_names=tuple(channel_names),
        axis_labels=axis_labels,
        singular_values_3d=s3,
        kappa_3d=kappa_3d,
        kappa_2d=kappa_2d,
        effective_rank=effective_rank,
        min_axis_rms_ratio=min_axis_rms_ratio,
        axis_l2_norm=l2_dict,
        axis_energy_share=share_dict,
        axis_max_cosine=cos_dict,
        axis_min_angle_deg=angle_dict,
    )


def compute_regional_attribution(
    L_reg_rms: np.ndarray,
    regional_waveforms_mv: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute geometric proximity sensitivity % (K, 10) and dynamic beat energy % (K, 10)."""
    rms = np.asarray(L_reg_rms, dtype=np.float64)
    geo_denom = np.maximum(rms.sum(axis=1, keepdims=True), 1e-30)
    S_geo_pct = 100.0 * rms / geo_denom

    if not regional_waveforms_mv:
        return S_geo_pct, S_geo_pct.copy()

    sq_acc = np.zeros_like(rms)
    t_total = 0
    for reg_mv in regional_waveforms_mv:
        arr = np.asarray(reg_mv, dtype=np.float64)  # (K, M, T)
        sq_acc += np.sum(arr * arr, axis=2)
        t_total += arr.shape[2]

    dyn_rms = np.sqrt(sq_acc / max(t_total, 1))
    dyn_denom = np.maximum(dyn_rms.sum(axis=1, keepdims=True), 1e-30)
    A_energy_pct = 100.0 * dyn_rms / dyn_denom
    return S_geo_pct, A_energy_pct


def project_weights_across_pathology_bank(
    engine: CardiacTMPEngine,
    lead_weights: Dict[str, np.ndarray],
    regional_weights: Optional[Dict[str, np.ndarray]] = None,
    pathology_specs: Optional[Sequence[Tuple[str, float, str]]] = None,
    fs: float = 500.0,
    duration_s: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]]]:
    """Build each TMP source matrix U once (streaming to keep RAM low) and project onto all weight sets."""
    if pathology_specs is None:
        specs: List[Tuple[str, float, str]] = [
            (p, 1.0, p) for p in DEFAULT_TRAIN_PATHOLOGIES
        ] + list(DEFAULT_HELDOUT_SPECS)
    else:
        specs = list(pathology_specs)

    n_samples = int(round(fs * duration_s))
    t = np.arange(n_samples, dtype=np.float64) / fs

    waveforms_mv: Dict[str, Dict[str, np.ndarray]] = {name: {} for name in lead_weights}
    reg_waveforms_mv: Dict[str, Dict[str, np.ndarray]] = {
        name: {} for name in (regional_weights or {})
    }

    for path_name, sev, key in specs:
        U = engine._build_chamber_potentials(path_name, t, ischemia_severity=sev)
        for name, W in lead_weights.items():
            waveforms_mv[name][key] = (W @ U) * 1e3
        if regional_weights:
            for name, W_reg in regional_weights.items():
                reg_waveforms_mv[name][key] = project_regional_weights(W_reg, U)
        del U

    return t, waveforms_mv, reg_waveforms_mv


def _regularized_pinv_dipole(L_vent: np.ndarray, rcond: float = 1e-3) -> np.ndarray:
    """Compute Tikhonov-regularized 3xK pseudoinverse of an (K, 3) ventricular lead matrix."""
    U, s, Vt = np.linalg.svd(L_vent, full_matrices=False)
    damp = (rcond * float(s[0])) ** 2 if len(s) and s[0] > 0 else 1e-12
    s_inv = s / (s ** 2 + damp)
    return (Vt.T * s_inv[None, :]) @ U.T


def _solve_ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    """Zero-intercept Ridge fit: minimize ||Y - T @ X||_F^2 + lambda ||T||_F^2."""
    n_features = X.shape[0]
    gram = X @ X.T
    scale = max(float(np.trace(gram)) / max(n_features, 1), 1e-30)
    lam = alpha * scale
    rhs = Y @ X.T
    T_t = np.linalg.solve(gram + lam * np.eye(n_features, dtype=np.float64), rhs.T)
    return T_t.T


def _evaluate_prediction_metrics(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
) -> Tuple[float, float]:
    """Compute variance-weighted overall R^2 and Frobenius NRMSE between (K, T) arrays."""
    err = Y_true - Y_pred
    ss_res = float(np.sum(err * err))
    centered = Y_true - Y_true.mean(axis=1, keepdims=True)
    ss_tot = max(float(np.sum(centered * centered)), 1e-30)
    r2 = 1.0 - (ss_res / ss_tot)
    nrmse = float(np.sqrt(ss_res) / max(float(np.linalg.norm(Y_true)), 1e-30))
    return r2, nrmse


def fit_probes_only_transfer(
    L_in_reg: np.ndarray,
    L_out_reg: np.ndarray,
    alpha_ui: float = DEFAULT_PROBES_UI_ALPHA,
    alpha_grid: Tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit geometry-only Ridge transfer matrices exclusively on the 30 regional dipole probes.

    Returns ``(T_probes_ui, T_probes_loro, selected_loro_alpha)`` where ``T_probes_ui`` uses
    fixed damping ``alpha_ui`` (default ``1e-2``) and ``T_probes_loro`` selects ``alpha`` via
    10-region Leave-One-Region-Out cross-validation.
    """
    n_reg = L_in_reg.shape[1]
    best_alpha = alpha_grid[min(2, len(alpha_grid) - 1)]
    best_mse = float("inf")
    if n_reg >= 2:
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
    T_probes_ui = _solve_ridge(X_all, Y_all, float(alpha_ui))
    T_probes_loro = _solve_ridge(X_all, Y_all, float(best_alpha))
    return T_probes_ui, T_probes_loro, float(best_alpha)


def _fit_ridge_with_loo_cv(
    X_beats: Sequence[np.ndarray],
    Y_beats: Sequence[np.ndarray],
    X_probes: np.ndarray,
    Y_probes: np.ndarray,
    alpha_grid: Tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
) -> Tuple[np.ndarray, float]:
    """Select Ridge alpha via Leave-One-Pathology-Out CV (with all regional dipole probes included)."""
    n_folds = len(X_beats)
    mean_beat_energy = np.mean([float(np.sum(xb * xb)) for xb in X_beats]) if n_folds else 1.0
    probe_energy = max(float(np.sum(X_probes * X_probes)), 1e-30)
    probe_scale = np.sqrt(0.35 * mean_beat_energy / probe_energy)
    Xp = X_probes * probe_scale
    Yp = Y_probes * probe_scale

    best_alpha = alpha_grid[2]
    best_mse = float("inf")
    if n_folds >= 2:
        for alpha in alpha_grid:
            fold_sq = 0.0
            fold_cnt = 0
            for hold in range(n_folds):
                X_tr = np.hstack([xb for i, xb in enumerate(X_beats) if i != hold] + [Xp])
                Y_tr = np.hstack([yb for i, yb in enumerate(Y_beats) if i != hold] + [Yp])
                T_cv = _solve_ridge(X_tr, Y_tr, alpha)
                err = Y_beats[hold] - (T_cv @ X_beats[hold])
                fold_sq += float(np.sum(err * err))
                fold_cnt += err.size
            mse = fold_sq / max(fold_cnt, 1)
            if mse < best_mse:
                best_mse = mse
                best_alpha = float(alpha)

    X_full = np.hstack(list(X_beats) + [Xp])
    Y_full = np.hstack(list(Y_beats) + [Yp])
    return _solve_ridge(X_full, Y_full, best_alpha), best_alpha


def _compute_clinical_lead_correlations(
    strap_beats: Sequence[np.ndarray],
    std12_beats: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute (K, 12) Pearson correlation matrix between strap channels and 12 clinical leads."""
    Y = np.hstack(list(strap_beats))
    V12 = np.hstack(list(std12_beats))
    Yc = Y - Y.mean(axis=1, keepdims=True)
    Vc = V12 - V12.mean(axis=1, keepdims=True)
    yn = np.maximum(np.linalg.norm(Yc, axis=1, keepdims=True), 1e-12)
    vn = np.maximum(np.linalg.norm(Vc, axis=1, keepdims=True), 1e-12)
    return (Yc @ Vc.T) / (yn @ vn.T)


def fit_clinical_transfer_matrices(
    layout_name: str,
    referencing_mode: str,
    electrode_names: Sequence[str],
    electrode_node_ids: np.ndarray,
    electrode_coords_m: np.ndarray,
    channel_names: Sequence[str],
    referencing_matrix: np.ndarray,
    L_strap_reg: np.ndarray,
    L_strap_vent: np.ndarray,
    L_strap_reg_rms: np.ndarray,
    L_12_reg: np.ndarray,
    L_12_vent: np.ndarray,
    strap_waveforms_mv: Dict[str, np.ndarray],
    std12_waveforms_mv: Dict[str, np.ndarray],
    strap_reg_waveforms_mv: Optional[Dict[str, np.ndarray]] = None,
    train_keys: Sequence[str] = DEFAULT_TRAIN_PATHOLOGIES,
    heldout_keys: Optional[Sequence[str]] = None,
) -> TransferBridgeResult:
    """Fit T_dipole, T_fem_8 (multi-region Ridge + all 30 regional probes), and inverse T_strap_to_8."""
    if heldout_keys is None:
        heldout_keys = tuple(spec[2] for spec in DEFAULT_HELDOUT_SPECS)

    orth = compute_orthogonality_metrics(L_strap_vent, channel_names)
    reg_list = (
        [strap_reg_waveforms_mv[k] for k in train_keys if k in strap_reg_waveforms_mv]
        if strap_reg_waveforms_mv
        else None
    )
    S_geo_pct, A_energy_pct = compute_regional_attribution(L_strap_reg_rms, reg_list)

    L_8_vent = L_12_vent[list(IDX_8_IN_12), :]
    L_8_reg = L_12_reg[list(IDX_8_IN_12), :, :]
    T_dipole_8 = L_strap_vent @ _regularized_pinv_dipole(L_8_vent)
    T_dipole_12 = L_strap_vent @ _regularized_pinv_dipole(L_12_vent)

    # All 30 regional unit dipole probes (10 regions x 3 anatomical axes) + diverse train beats
    X_probes_8 = L_8_reg.reshape(8, -1)
    Y_probes_strap = L_strap_reg.reshape(L_strap_reg.shape[0], -1)

    X_train_beats = [select_8_from_12_leads(std12_waveforms_mv[k]) for k in train_keys]
    Y_train_beats = [strap_waveforms_mv[k] for k in train_keys]

    T_fem_8, alpha_fwd = _fit_ridge_with_loo_cv(
        X_train_beats, Y_train_beats, X_probes_8, Y_probes_strap
    )
    S_12_to_8 = np.zeros((8, 12), dtype=np.float64)
    for row, col12 in enumerate(IDX_8_IN_12):
        S_12_to_8[row, col12] = 1.0
    T_fem_12 = T_fem_8 @ S_12_to_8

    T_strap_to_8, alpha_inv = _fit_ridge_with_loo_cv(
        Y_train_beats, X_train_beats, Y_probes_strap, X_probes_8
    )
    T_strap_to_12 = EXPAND_8_TO_12_MATRIX @ T_strap_to_8

    T_probes_ui_8, T_probes_loro_8, alpha_probes_loro = fit_probes_only_transfer(
        L_8_reg, L_strap_reg, alpha_ui=DEFAULT_PROBES_UI_ALPHA
    )
    T_probes_ui_12 = T_probes_ui_8 @ S_12_to_8
    T_probes_loro_12 = T_probes_loro_8 @ S_12_to_8
    T_probes_strap_to_8 = _solve_ridge(Y_probes_strap, X_probes_8, DEFAULT_PROBES_UI_ALPHA)
    T_probes_strap_to_12 = EXPAND_8_TO_12_MATRIX @ T_probes_strap_to_8

    X_tr_all = np.hstack(X_train_beats)
    Y_tr_all = np.hstack(Y_train_beats)
    tr_r2, tr_nrmse = _evaluate_prediction_metrics(Y_tr_all, T_fem_8 @ X_tr_all)

    X_ho_beats = [select_8_from_12_leads(std12_waveforms_mv[k]) for k in heldout_keys]
    Y_ho_beats = [strap_waveforms_mv[k] for k in heldout_keys]
    X_ho_all = np.hstack(X_ho_beats)
    Y_ho_all = np.hstack(Y_ho_beats)

    ho_r2, ho_nrmse = _evaluate_prediction_metrics(Y_ho_all, T_fem_8 @ X_ho_all)
    ho_dip_r2, ho_dip_nrmse = _evaluate_prediction_metrics(Y_ho_all, T_dipole_8 @ X_ho_all)
    ho_inv_r2, ho_inv_nrmse = _evaluate_prediction_metrics(X_ho_all, T_strap_to_8 @ Y_ho_all)
    ho_pui_r2, ho_pui_nrmse = _evaluate_prediction_metrics(Y_ho_all, T_probes_ui_8 @ X_ho_all)
    ho_ploro_r2, ho_ploro_nrmse = _evaluate_prediction_metrics(Y_ho_all, T_probes_loro_8 @ X_ho_all)
    ho_pinv_r2, ho_pinv_nrmse = _evaluate_prediction_metrics(X_ho_all, T_probes_strap_to_8 @ Y_ho_all)

    per_path_ho: Dict[str, float] = {}
    per_path_ho_probes: Dict[str, float] = {}
    for k, xk, yk in zip(heldout_keys, X_ho_beats, Y_ho_beats):
        r2_k, _ = _evaluate_prediction_metrics(yk, T_fem_8 @ xk)
        per_path_ho[k] = float(r2_k)
        r2_pk, _ = _evaluate_prediction_metrics(yk, T_probes_ui_8 @ xk)
        per_path_ho_probes[k] = float(r2_pk)

    lead_corr = _compute_clinical_lead_correlations(
        Y_train_beats, [std12_waveforms_mv[k] for k in train_keys]
    )

    return TransferBridgeResult(
        layout_name=layout_name,
        referencing_mode=referencing_mode,
        electrode_names=tuple(electrode_names),
        electrode_node_ids=np.asarray(electrode_node_ids, dtype=np.int32),
        electrode_coords_m=np.asarray(electrode_coords_m, dtype=np.float64),
        channel_names=tuple(channel_names),
        referencing_matrix=np.asarray(referencing_matrix, dtype=np.float64),
        L_strap_vent=L_strap_vent,
        L_8_vent=L_8_vent,
        L_12_vent=L_12_vent,
        L_strap_reg=L_strap_reg,
        L_strap_reg_rms=L_strap_reg_rms,
        L_12_reg=np.asarray(L_12_reg, dtype=np.float64),
        orthogonality=orth,
        S_geo_pct=S_geo_pct,
        A_energy_pct=A_energy_pct,
        clinical_lead_corr=lead_corr,
        T_dipole_8=T_dipole_8,
        T_dipole_12=T_dipole_12,
        T_fem_8=T_fem_8,
        T_fem_12=T_fem_12,
        T_strap_to_8=T_strap_to_8,
        T_strap_to_12=T_strap_to_12,
        T_probes_ui_8=T_probes_ui_8,
        T_probes_ui_12=T_probes_ui_12,
        T_probes_loro_8=T_probes_loro_8,
        T_probes_loro_12=T_probes_loro_12,
        T_probes_strap_to_8=T_probes_strap_to_8,
        T_probes_strap_to_12=T_probes_strap_to_12,
        selected_ridge_alpha=alpha_fwd,
        selected_inv_ridge_alpha=alpha_inv,
        probes_ui_alpha=DEFAULT_PROBES_UI_ALPHA,
        selected_probes_loro_alpha=alpha_probes_loro,
        train_forward_r2=tr_r2,
        train_forward_nrmse=tr_nrmse,
        heldout_forward_r2=ho_r2,
        heldout_forward_nrmse=ho_nrmse,
        heldout_dipole_r2=ho_dip_r2,
        heldout_dipole_nrmse=ho_dip_nrmse,
        heldout_inverse_r2=ho_inv_r2,
        heldout_inverse_nrmse=ho_inv_nrmse,
        heldout_probes_ui_r2=ho_pui_r2,
        heldout_probes_ui_nrmse=ho_pui_nrmse,
        heldout_probes_loro_r2=ho_ploro_r2,
        heldout_probes_loro_nrmse=ho_ploro_nrmse,
        heldout_probes_inverse_r2=ho_pinv_r2,
        heldout_probes_inverse_nrmse=ho_pinv_nrmse,
        per_pathology_heldout_r2=per_path_ho,
        per_pathology_heldout_probes_ui_r2=per_path_ho_probes,
    )


def rotate_dipole_transfer_matrix(
    L_strap_vent: np.ndarray,
    L_8_vent: np.ndarray,
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute lightweight 3x3 SO(3) dipole tilt rotation R and T_dipole_tilted_8 = L_strap @ R @ L_8^+.

    Euler angles (rx_deg, ry_deg, rz_deg) rotate around verified LPS mesh axes:
      rx around X (Left-Right), ry around Y (Anterior-Posterior), rz around Z (Superior-Inferior).
    No 3D volumetric remeshing is performed.
    """
    ax, ay, az = np.radians([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    T_tilted = L_strap_vent @ R @ _regularized_pinv_dipole(L_8_vent)
    return T_tilted, R


def find_slipped_skin_nodes(
    mesh: TorsoMesh,
    electrode_node_ids: Sequence[int],
    shift_cm: float,
    direction: Union[str, Sequence[float]] = "superior",
) -> Tuple[np.ndarray, np.ndarray]:
    """Find displaced neighboring outer skin nodes for small strap slip without remeshing."""
    skin_nodes = mesh.skin_node_indices
    skin_pts = mesh.points[skin_nodes]
    tree = cKDTree(skin_pts)
    shift_m = float(shift_cm) / 100.0

    z_mid = float(np.median(mesh.points[list(electrode_node_ids), 2]))
    band = np.abs(skin_pts[:, 2] - z_mid) < 0.04
    xy_center = skin_pts[band, :2].mean(axis=0) if np.any(band) else np.array([0.0, -0.09])

    named = {
        "superior": np.array([0.0, 0.0, 1.0]),
        "inferior": np.array([0.0, 0.0, -1.0]),
        "left": np.array([1.0, 0.0, 0.0]),
        "right": np.array([-1.0, 0.0, 0.0]),
        "anterior": np.array([0.0, -1.0, 0.0]),
        "posterior": np.array([0.0, 1.0, 0.0]),
    }

    out_ids = np.zeros(len(electrode_node_ids), dtype=np.int32)
    actual_shifts_cm = np.zeros(len(electrode_node_ids), dtype=np.float64)

    for idx, nid in enumerate(electrode_node_ids):
        p0 = mesh.points[int(nid)]
        if abs(shift_m) < 1e-6:
            out_ids[idx] = int(nid)
            actual_shifts_cm[idx] = 0.0
            continue

        if isinstance(direction, str):
            dkey = direction.strip().lower()
            if dkey in named:
                u_dir = named[dkey]
            elif dkey in ("circumferential_left", "circumferential_right"):
                r_xy = p0[:2] - xy_center
                r_norm = max(float(np.linalg.norm(r_xy)), 1e-6)
                tang = np.array([-r_xy[1] / r_norm, r_xy[0] / r_norm, 0.0])
                u_dir = tang if dkey == "circumferential_left" else -tang
            else:
                raise ValueError(f"Unknown slip direction {direction!r}")
        else:
            vec = np.asarray(direction, dtype=np.float64)
            u_dir = vec / max(float(np.linalg.norm(vec)), 1e-12)

        p_target = p0 + shift_m * u_dir
        _, cand_local = tree.query(p_target, k=min(24, len(skin_nodes)))
        cand_global = skin_nodes[np.atleast_1d(cand_local)]

        chosen = None
        for gid in cand_global:
            if int(gid) == int(nid):
                continue
            dp = mesh.points[int(gid)] - p0
            dp_norm = float(np.linalg.norm(dp))
            if dp_norm > 1e-6 and float(np.dot(dp, u_dir)) > 0.25 * dp_norm:
                chosen = int(gid)
                break
        if chosen is None:
            for gid in cand_global:
                if int(gid) != int(nid):
                    chosen = int(gid)
                    break
        if chosen is None:
            chosen = int(nid)

        out_ids[idx] = chosen
        actual_shifts_cm[idx] = float(np.linalg.norm(mesh.points[chosen] - p0) * 100.0)

    return out_ids, actual_shifts_cm


def evaluate_slip_variants(
    mesh: TorsoMesh,
    partitions: HeartPartitions,
    engine: CardiacTMPEngine,
    clean_result: TransferBridgeResult,
    clean_waveforms_mv: Dict[str, np.ndarray],
    std12_waveforms_mv: Dict[str, np.ndarray],
    L_12_reg: np.ndarray,
    L_12_vent: np.ndarray,
    slip_specs: Sequence[Tuple[str, str, float]],
    cache_path: Optional[Union[str, Path]] = None,
    solver: Optional[LeadFieldSolver] = None,
    rtol: float = 1e-9,
    operator: Optional[HeartLeadOperator] = None,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> Tuple[List[SlipPerturbationVariant], Optional[LeadFieldSolver]]:
    """Evaluate small slip perturbations separately from the clean base transfer result."""
    slipped_nodes_map: Dict[str, Tuple[str, float, np.ndarray, np.ndarray]] = {}
    all_needed_nodes: List[int] = []
    for scenario_name, direction, shift_cm in slip_specs:
        s_ids, s_cm = find_slipped_skin_nodes(
            mesh, clean_result.electrode_node_ids, shift_cm=shift_cm, direction=direction
        )
        slipped_nodes_map[scenario_name] = (direction, float(shift_cm), s_ids, s_cm)
        all_needed_nodes.extend(int(n) for n in s_ids)

    psi_unique_pts, solver = get_or_solve_skin_nodes(
        mesh,
        partitions,
        list(dict.fromkeys(all_needed_nodes)),
        cache_path=cache_path,
        solver=solver,
        rtol=rtol,
        progress_callback=progress_callback,
    )
    node_to_psi = {
        nid: psi_unique_pts[i] for i, nid in enumerate(dict.fromkeys(all_needed_nodes))
    }

    R = clean_result.referencing_matrix
    chan_weights: Dict[str, np.ndarray] = {}
    chan_vectors: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for scenario_name, (_, _, s_ids, _) in slipped_nodes_map.items():
        psi_unip = np.vstack([node_to_psi[int(nid)] for nid in s_ids])
        psi_chan = R @ psi_unip
        if operator is not None:
            W_s, W_reg_s = operator.compute_weights(psi_chan)
            L_reg_s, L_vent_s, L_rms_s = operator.compute_lead_vectors(psi_chan, W_reg_s)
        else:
            W_s, _ = assemble_nodal_lead_weights(mesh, partitions, psi_chan)
            L_reg_s, L_vent_s, L_rms_s = compute_regional_lead_vectors(mesh, partitions, psi_chan)
        chan_weights[scenario_name] = W_s
        chan_vectors[scenario_name] = (L_reg_s, L_vent_s, L_rms_s)

    _, slip_waves, _ = project_weights_across_pathology_bank(engine, chan_weights)

    variants: List[SlipPerturbationVariant] = []
    heldout_keys = [spec[2] for spec in DEFAULT_HELDOUT_SPECS]
    Y_clean_ho = np.hstack([clean_waveforms_mv[k] for k in heldout_keys])

    for scenario_name, (direction, shift_cm, s_ids, s_cm) in slipped_nodes_map.items():
        L_reg_s, L_vent_s, L_rms_s = chan_vectors[scenario_name]
        res_s = fit_clinical_transfer_matrices(
            layout_name=f"{clean_result.layout_name}__{scenario_name}",
            referencing_mode=clean_result.referencing_mode,
            electrode_names=clean_result.electrode_names,
            electrode_node_ids=s_ids,
            electrode_coords_m=mesh.points[s_ids],
            channel_names=clean_result.channel_names,
            referencing_matrix=R,
            L_strap_reg=L_reg_s,
            L_strap_vent=L_vent_s,
            L_strap_reg_rms=L_rms_s,
            L_12_reg=L_12_reg,
            L_12_vent=L_12_vent,
            strap_waveforms_mv=slip_waves[scenario_name],
            std12_waveforms_mv=std12_waveforms_mv,
        )
        Y_slip_ho = np.hstack([slip_waves[scenario_name][k] for k in heldout_keys])
        _, nrmse_clean = _evaluate_prediction_metrics(Y_clean_ho, Y_slip_ho)
        yc = Y_clean_ho - Y_clean_ho.mean(axis=1, keepdims=True)
        ys = Y_slip_ho - Y_slip_ho.mean(axis=1, keepdims=True)
        corr_clean = float(
            np.sum(yc * ys) / max(float(np.linalg.norm(yc) * np.linalg.norm(ys)), 1e-12)
        )
        mat_rel = float(
            np.linalg.norm(res_s.T_fem_8 - clean_result.T_fem_8)
            / max(float(np.linalg.norm(clean_result.T_fem_8)), 1e-12)
        )
        probes_mat_rel = float(
            np.linalg.norm(res_s.T_probes_ui_8 - clean_result.T_probes_ui_8)
            / max(float(np.linalg.norm(clean_result.T_probes_ui_8)), 1e-12)
        )
        variants.append(
            SlipPerturbationVariant(
                scenario_name=scenario_name,
                direction=direction,
                requested_shift_cm=shift_cm,
                actual_shifts_cm=s_cm,
                actual_mean_shift_cm=float(np.mean(s_cm)),
                electrode_node_ids=s_ids,
                electrode_coords_m=mesh.points[s_ids],
                T_dipole_8=res_s.T_dipole_8,
                T_fem_8=res_s.T_fem_8,
                T_fem_12=res_s.T_fem_12,
                T_strap_to_8=res_s.T_strap_to_8,
                T_probes_ui_8=res_s.T_probes_ui_8,
                T_probes_ui_12=res_s.T_probes_ui_12,
                T_probes_loro_8=res_s.T_probes_loro_8,
                T_probes_strap_to_8=res_s.T_probes_strap_to_8,
                heldout_forward_r2=res_s.heldout_forward_r2,
                heldout_probes_ui_r2=res_s.heldout_probes_ui_r2,
                waveform_nrmse_vs_clean=nrmse_clean,
                waveform_corr_vs_clean=corr_clean,
                matrix_rel_diff_vs_clean=mat_rel,
                probes_matrix_rel_diff_vs_clean=probes_mat_rel,
            )
        )

    return variants, solver


def _write_csv_matrix(
    path: Path,
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
) -> None:
    lines = ["channel," + ",".join(col_labels)]
    for r_lbl, row in zip(row_labels, matrix):
        vals = ",".join(f"{float(v):.8f}" for v in row)
        lines.append(f"{r_lbl},{vals}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_clean_transfer(
    result: TransferBridgeResult,
    output_dir: Union[str, Path],
    prefix: str = "clean_transfer_base",
    extra_metadata: Optional[Dict[str, object]] = None,
) -> Dict[str, Path]:
    """Export clean unperturbed transfer matrices separately as NPZ, CSV, and JSON metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    npz_path = out / f"{prefix}.npz"
    csv_8_path = out / f"{prefix}_T_fem_8.csv"
    csv_12_path = out / f"{prefix}_T_fem_12.csv"
    csv_pui_8_path = out / f"{prefix}_T_probes_ui_8.csv"
    csv_pui_12_path = out / f"{prefix}_T_probes_ui_12.csv"
    csv_ploro_8_path = out / f"{prefix}_T_probes_loro_8.csv"
    json_path = out / f"{prefix}_metadata.json"

    np.savez(
        npz_path,
        T_fem_8=result.T_fem_8,
        T_fem_12=result.T_fem_12,
        T_dipole_8=result.T_dipole_8,
        T_dipole_12=result.T_dipole_12,
        T_strap_to_8=result.T_strap_to_8,
        T_strap_to_12=result.T_strap_to_12,
        T_probes_ui_8=result.T_probes_ui_8,
        T_probes_ui_12=result.T_probes_ui_12,
        T_probes_loro_8=result.T_probes_loro_8,
        T_probes_loro_12=result.T_probes_loro_12,
        T_probes_strap_to_8=result.T_probes_strap_to_8,
        T_probes_strap_to_12=result.T_probes_strap_to_12,
        L_strap_vent=result.L_strap_vent,
        L_8_vent=result.L_8_vent,
        L_12_vent=result.L_12_vent,
        L_strap_reg=result.L_strap_reg,
        L_strap_reg_rms=result.L_strap_reg_rms,
        L_12_reg=result.L_12_reg,
        S_geo_pct=result.S_geo_pct,
        A_energy_pct=result.A_energy_pct,
        clinical_lead_corr=result.clinical_lead_corr,
        referencing_matrix=result.referencing_matrix,
        electrode_node_ids=result.electrode_node_ids,
        electrode_coords_m=result.electrode_coords_m,
        electrode_names=np.array(result.electrode_names),
        channel_names=np.array(result.channel_names),
        independent_8_leads=np.array(INDEPENDENT_8_LEADS),
        standard_12_leads=np.array(STANDARD_12_LEAD_NAMES),
        heart_region_names=np.array(HEART_REGION_NAMES),
        anatomical_axis_labels=np.array(ANATOMICAL_AXIS_LABELS),
    )

    _write_csv_matrix(csv_8_path, result.T_fem_8, result.channel_names, INDEPENDENT_8_LEADS)
    _write_csv_matrix(csv_12_path, result.T_fem_12, result.channel_names, STANDARD_12_LEAD_NAMES)
    _write_csv_matrix(
        csv_pui_8_path, result.T_probes_ui_8, result.channel_names, INDEPENDENT_8_LEADS
    )
    _write_csv_matrix(
        csv_pui_12_path, result.T_probes_ui_12, result.channel_names, STANDARD_12_LEAD_NAMES
    )
    _write_csv_matrix(
        csv_ploro_8_path, result.T_probes_loro_8, result.channel_names, INDEPENDENT_8_LEADS
    )

    meta = {
        "is_perturbed": False,
        "layout_name": result.layout_name,
        "referencing_mode": result.referencing_mode,
        "electrode_names": list(result.electrode_names),
        "electrode_node_ids": [int(n) for n in result.electrode_node_ids],
        "electrode_coords_m": result.electrode_coords_m.tolist(),
        "orthogonality": result.orthogonality.to_dict(),
        "selected_ridge_alpha": float(result.selected_ridge_alpha),
        "selected_inv_ridge_alpha": float(result.selected_inv_ridge_alpha),
        "probes_ui_alpha": float(result.probes_ui_alpha),
        "selected_probes_loro_alpha": float(result.selected_probes_loro_alpha),
        "train_forward_r2": float(result.train_forward_r2),
        "train_forward_nrmse": float(result.train_forward_nrmse),
        "heldout_forward_r2": float(result.heldout_forward_r2),
        "heldout_forward_nrmse": float(result.heldout_forward_nrmse),
        "heldout_dipole_r2": float(result.heldout_dipole_r2),
        "heldout_dipole_nrmse": float(result.heldout_dipole_nrmse),
        "heldout_inverse_r2": float(result.heldout_inverse_r2),
        "heldout_inverse_nrmse": float(result.heldout_inverse_nrmse),
        "heldout_probes_ui_r2": float(result.heldout_probes_ui_r2),
        "heldout_probes_ui_nrmse": float(result.heldout_probes_ui_nrmse),
        "heldout_probes_loro_r2": float(result.heldout_probes_loro_r2),
        "heldout_probes_loro_nrmse": float(result.heldout_probes_loro_nrmse),
        "heldout_probes_inverse_r2": float(result.heldout_probes_inverse_r2),
        "heldout_probes_inverse_nrmse": float(result.heldout_probes_inverse_nrmse),
        "per_pathology_heldout_r2": {
            k: float(v) for k, v in result.per_pathology_heldout_r2.items()
        },
        "per_pathology_heldout_probes_ui_r2": {
            k: float(v) for k, v in result.per_pathology_heldout_probes_ui_r2.items()
        },
        "heart_region_names": list(HEART_REGION_NAMES),
    }
    if extra_metadata:
        meta.update(extra_metadata)
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "npz": npz_path,
        "csv_8": csv_8_path,
        "csv_12": csv_12_path,
        "csv_probes_ui_8": csv_pui_8_path,
        "csv_probes_ui_12": csv_pui_12_path,
        "csv_probes_loro_8": csv_ploro_8_path,
        "json": json_path,
    }


def export_slip_perturbations(
    variants: Sequence[SlipPerturbationVariant],
    output_dir: Union[str, Path],
    prefix: str = "slip_transfer_variants",
) -> Dict[str, Path]:
    """Export mechanical slip variants separately from clean base transfer matrices."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    npz_path = out / f"{prefix}.npz"
    json_path = out / f"{prefix}_metadata.json"

    payload: Dict[str, np.ndarray] = {}
    summary: List[Dict[str, object]] = []
    for var in variants:
        safe = var.scenario_name
        payload[f"{safe}__T_fem_8"] = var.T_fem_8
        payload[f"{safe}__T_fem_12"] = var.T_fem_12
        payload[f"{safe}__T_dipole_8"] = var.T_dipole_8
        payload[f"{safe}__T_strap_to_8"] = var.T_strap_to_8
        payload[f"{safe}__T_probes_ui_8"] = var.T_probes_ui_8
        payload[f"{safe}__T_probes_ui_12"] = var.T_probes_ui_12
        payload[f"{safe}__T_probes_loro_8"] = var.T_probes_loro_8
        payload[f"{safe}__T_probes_strap_to_8"] = var.T_probes_strap_to_8
        payload[f"{safe}__electrode_node_ids"] = var.electrode_node_ids
        payload[f"{safe}__electrode_coords_m"] = var.electrode_coords_m
        payload[f"{safe}__actual_shifts_cm"] = var.actual_shifts_cm
        summary.append(
            {
                "scenario_name": var.scenario_name,
                "direction": var.direction,
                "requested_shift_cm": float(var.requested_shift_cm),
                "actual_mean_shift_cm": float(var.actual_mean_shift_cm),
                "actual_shifts_cm": [float(s) for s in var.actual_shifts_cm],
                "electrode_node_ids": [int(n) for n in var.electrode_node_ids],
                "heldout_forward_r2": float(var.heldout_forward_r2),
                "heldout_probes_ui_r2": float(var.heldout_probes_ui_r2),
                "waveform_nrmse_vs_clean": float(var.waveform_nrmse_vs_clean),
                "waveform_corr_vs_clean": float(var.waveform_corr_vs_clean),
                "matrix_rel_diff_vs_clean": float(var.matrix_rel_diff_vs_clean),
                "probes_matrix_rel_diff_vs_clean": float(var.probes_matrix_rel_diff_vs_clean),
            }
        )

    np.savez(npz_path, **payload)
    json_path.write_text(
        json.dumps({"is_perturbed": True, "scenarios": summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"npz": npz_path, "json": json_path}


def export_synthetic_stress_beats(
    out_path: Union[str, Path],
    t: np.ndarray,
    pathology_beats_strap_mv: Dict[str, np.ndarray],
    pathology_beats_12_mv: Dict[str, np.ndarray],
    channel_names: Sequence[str],
    ischemia_severity: float = 1.0,
) -> Path:
    """Export synthetic rare-pathology / subtle-ischemia stress-test beats separately."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, np.ndarray] = {
        "t": np.asarray(t, dtype=np.float64),
        "channel_names": np.array(tuple(channel_names)),
        "standard_12_leads": np.array(STANDARD_12_LEAD_NAMES),
        "ischemia_severity": np.array([float(ischemia_severity)], dtype=np.float64),
    }
    for key, arr in pathology_beats_strap_mv.items():
        payload[f"strap__{key}"] = np.asarray(arr, dtype=np.float64)
    for key, arr in pathology_beats_12_mv.items():
        payload[f"std12__{key}"] = np.asarray(arr, dtype=np.float64)
    np.savez(path, **payload)
    return path
