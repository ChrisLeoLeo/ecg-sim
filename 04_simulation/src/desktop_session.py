"""Headless-testable controller, 3D geometry builders, and live/export pipeline for Step 4 Desktop UI."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyvista as pv

from .cardiac_tmp_engine import (
    CardiacTMPEngine,
    HEART_REGION_NAMES,
    HeartPartitions,
    STANDARD_12_LEAD_NAMES,
    SUPPORTED_PATHOLOGIES,
    build_standard_12lead_channel_matrix,
    get_or_compute_12lead_fields,
    partition_heart_wall,
    project_regional_weights,
)
from .clinical_transfer import (
    ANATOMICAL_AXIS_LABELS,
    DEFAULT_HELDOUT_SPECS,
    DEFAULT_TRAIN_PATHOLOGIES,
    HeartLeadOperator,
    IDX_8_IN_12,
    OrthogonalityMetrics,
    TransferBridgeResult,
    build_referencing_matrix,
    compute_orthogonality_metrics,
    compute_regional_attribution,
    evaluate_slip_variants,
    export_clean_transfer,
    export_slip_perturbations,
    export_synthetic_stress_beats,
    fit_clinical_transfer_matrices,
    get_or_solve_skin_nodes,
    project_weights_across_pathology_bank,
    read_cached_skin_rtols,
    select_8_from_12_leads,
    snap_points_to_skin_nodes,
)
from .fem_leadfield import LeadFieldSolver
from .mesh_loader import TorsoMesh, load_bodyparts3d_torso
from .noise_nstdb import NSTDBNoiseGenerator


SIM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STRAP_Z_CM: float = 114.0
DEFAULT_STRAP_WIDTH_CM: float = 6.0

# Target presets in verified BodyParts3D LPS coordinates (meters), inside Z=114.0 +/- 3.0 cm
DEFAULT_LAYOUT_PRESETS: Dict[str, List[Tuple[str, Tuple[float, float, float]]]] = {
    "Sub-Pectoral 5-Pad Bipolar Tree (Recommended)": [
        ("E1", (-0.1638, -0.1049, 1.1624)),
        ("E2", (-0.0693, -0.2183, 1.1664)),
        ("E3", (0.1070, -0.2078, 1.1688)),
        ("E4", (0.1258, -0.1849, 1.1105)),
        ("E5", (0.1626, -0.1131, 1.1691)),
    ],
    "Sub-Pectoral 5-Pad Front-Compact (Bipolar)": [
        ("E1", (-0.1473, -0.1519, 1.1678)),
        ("E2", (-0.0488, -0.2203, 1.1690)),
        ("E3", (0.0364, -0.2202, 1.1145)),
        ("E4", (0.1229, -0.1935, 1.1699)),
        ("E5", (0.1362, -0.1699, 1.1128)),
    ],
    "Sub-Pectoral 4-Pad Bipolar Tree": [
        ("E1", (-0.1638, -0.1049, 1.1624)),
        ("E2", (-0.0488, -0.2203, 1.1690)),
        ("E3", (0.1409, -0.1613, 1.1662)),
        ("E4", (0.1545, -0.1111, 1.1122)),
    ],
    "Sub-Pectoral 4-Pad Shared Ref": [
        ("E1", (-0.1595, -0.1079, 1.1410)),
        ("E2", (0.0566, -0.2199, 1.1680)),
        ("E3", (0.1258, -0.1849, 1.1105)),
        ("E4", (0.1626, -0.1131, 1.1691)),
    ],
    "Sub-Pectoral 6-Pad Bipolar Tree (Max Coverage)": [
        ("E1", (-0.1638, -0.1049, 1.1624)),
        ("E2", (-0.1231, -0.1898, 1.1103)),
        ("E3", (-0.0693, -0.2183, 1.1664)),
        ("E4", (0.1070, -0.2078, 1.1688)),
        ("E5", (0.1310, -0.1790, 1.1244)),
        ("E6", (0.1647, -0.0982, 1.1635)),
    ],
    "Legacy Sub-Pectoral 4-Pad (Sternum Baseline)": [
        ("E1", (-0.058, -0.219, 1.163)),
        ("E2", (-0.013, -0.218, 1.120)),
        ("E3", (0.065, -0.217, 1.160)),
        ("E4", (0.130, -0.179, 1.141)),
    ],
    "Empty (Start from Scratch)": [],
}

PRESET_KEY_MAP: Dict[str, str] = {
    "subpectoral": "Sub-Pectoral 5-Pad Bipolar Tree (Recommended)",
    "opt_5pad": "Sub-Pectoral 5-Pad Bipolar Tree (Recommended)",
    "opt_5pad_compact": "Sub-Pectoral 5-Pad Front-Compact (Bipolar)",
    "opt_4pad_bipolar": "Sub-Pectoral 4-Pad Bipolar Tree",
    "opt_4pad_shared": "Sub-Pectoral 4-Pad Shared Ref",
    "opt_6pad": "Sub-Pectoral 6-Pad Bipolar Tree (Max Coverage)",
    "legacy_subpec4": "Legacy Sub-Pectoral 4-Pad (Sternum Baseline)",
    "empty": "Empty (Start from Scratch)",
}

DEFAULT_PRESET_REFERENCING: Dict[str, Dict[str, Any]] = {
    "Sub-Pectoral 5-Pad Bipolar Tree (Recommended)": {
        "referencing_mode": "bipolar",
        "bipolar_pairs": [("E2", "E1"), ("E4", "E2"), ("E4", "E3"), ("E5", "E4")],
    },
    "Sub-Pectoral 5-Pad Front-Compact (Bipolar)": {
        "referencing_mode": "bipolar",
        "bipolar_pairs": [("E2", "E1"), ("E3", "E2"), ("E5", "E3"), ("E5", "E4")],
    },
    "Sub-Pectoral 4-Pad Bipolar Tree": {
        "referencing_mode": "bipolar",
        "bipolar_pairs": [("E2", "E1"), ("E4", "E1"), ("E4", "E3")],
    },
    "Sub-Pectoral 4-Pad Shared Ref": {
        "referencing_mode": "shared_ref",
        "ref_electrode": "E3",
    },
    "Sub-Pectoral 6-Pad Bipolar Tree (Max Coverage)": {
        "referencing_mode": "bipolar",
        "bipolar_pairs": [("E3", "E1"), ("E3", "E2"), ("E5", "E2"), ("E5", "E4"), ("E6", "E5")],
    },
    "Legacy Sub-Pectoral 4-Pad (Sternum Baseline)": {
        "referencing_mode": "shared_ref",
        "ref_electrode": "E1",
    },
}


def build_export_folder_name(
    z_center_cm: float,
    width_cm: float,
    referencing_mode: str,
    kappa_3d: float,
    timestamp: Optional[str] = None,
) -> str:
    """Create a descriptive subfolder name encoding strap Z, width, referencing mode, and kappa_3D."""
    ref_map = {
        "shared_ref": "SharedRef",
        "shared": "SharedRef",
        "bipolar": "Bipolar",
        "avg_ref": "AvgRef",
        "common_avg": "AvgRef",
    }
    ref_tag = ref_map.get(referencing_mode.strip().lower(), referencing_mode)
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"Z{float(z_center_cm):.1f}cm_W{float(width_cm):.1f}cm_{ref_tag}_k{float(kappa_3d):.2f}_{ts}"


@dataclass
class ElectrodePlacement:
    """Interactive electrode marker snapped onto the outer torso skin mesh."""

    name: str
    node_id: int
    coord_m: np.ndarray
    rtol_solved: Optional[float] = None
    active: bool = True


@dataclass
class LiveEvalSnapshot:
    """Real-time analytics, metrics, waveforms, and regional heatmaps for the UI."""

    channel_names: Tuple[str, ...]
    referencing_mode: str
    orthogonality: OrthogonalityMetrics
    S_geo_pct: np.ndarray                  # (K, 10)
    A_energy_pct: np.ndarray               # (K, 10)
    clinical_lead_corr: np.ndarray         # (K, 12)
    top_clinical_leads: List[Tuple[str, str, float]]
    t: np.ndarray                          # (T,)
    strap_ecg_clean_mv: np.ndarray         # (K, T)
    strap_ecg_display_mv: np.ndarray       # (K, T) clean or noisy
    std12_ecg_clean_mv: np.ndarray         # (12, T)
    probe_fem_r2: float
    dipole_r2: float
    pathology: str
    ischemia_severity: float
    noise_clean: bool
    snr_db: float


def build_torso_skin_polydata(mesh: TorsoMesh) -> pv.PolyData:
    """Build compacted outer skin surface PolyData with outward normals and Z scalar."""
    used, inv = np.unique(mesh.skin_faces.ravel(), return_inverse=True)
    skin_pts = np.asarray(mesh.points[used], dtype=np.float64)
    tris = inv.reshape(-1, 3).astype(np.int32)
    faces = np.column_stack([np.full(len(tris), 3, dtype=np.int32), tris]).ravel()

    pd = pv.PolyData(skin_pts, faces)
    pd.compute_normals(
        cell_normals=False,
        point_normals=True,
        consistent_normals=True,
        auto_orient_normals=True,
        inplace=True,
    )
    # Guarantee radial outward normal orientation around torso centroid
    normals = np.asarray(pd.point_data["Normals"], dtype=np.float64)
    center = skin_pts.mean(axis=0)
    if float(np.mean(np.sum(normals * (skin_pts - center), axis=1))) < 0.0:
        pd.point_data["Normals"] = -normals

    pd.point_data["z_m"] = skin_pts[:, 2].astype(np.float64)
    return pd


def build_heart_surface_polydata(mesh: TorsoMesh, partitions: HeartPartitions) -> pv.PolyData:
    """Extract triangulated HeartWall surface (endo + epi) with anatomical region scalars."""
    lt = partitions.local_tets.astype(np.int64, copy=False)
    n_hnodes = len(partitions.heart_node_ids)
    if n_hnodes >= (1 << 21):
        raise ValueError(f"HeartWall node count {n_hnodes} exceeds 21-bit face packing limit.")

    face_lut = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    n_tets = lt.shape[0]
    keys = np.empty(n_tets * 4, dtype=np.uint64)
    for k, (c0, c1, c2) in enumerate(face_lut):
        tri = np.sort(lt[:, (c0, c1, c2)], axis=1).astype(np.uint64)
        keys[k * n_tets : (k + 1) * n_tets] = (tri[:, 0] << 42) | (tri[:, 1] << 21) | tri[:, 2]

    uniq_keys, counts = np.unique(keys, return_counts=True)
    bnd = uniq_keys[counts == 1]
    mask21 = np.uint64((1 << 21) - 1)
    bnd_tris = np.column_stack(
        [(bnd >> 42) & mask21, (bnd >> 21) & mask21, bnd & mask21]
    ).astype(np.int32)

    used_hnodes, inv = np.unique(bnd_tris.ravel(), return_inverse=True)
    global_nodes = partitions.heart_node_ids[used_hnodes]
    surf_pts = np.asarray(mesh.points[global_nodes], dtype=np.float64)
    compact_tris = inv.reshape(-1, 3).astype(np.int32)
    faces = np.column_stack(
        [np.full(len(compact_tris), 3, dtype=np.int32), compact_tris]
    ).ravel()

    pd = pv.PolyData(surf_pts, faces)
    pd.compute_normals(cell_normals=False, point_normals=True, inplace=True)
    pd.point_data["region_id"] = partitions.node_region_ids[used_hnodes].astype(np.float64)
    return pd


def build_strap_band_polydata(
    skin_mesh: pv.PolyData,
    z_center_m: float,
    width_cm: float,
    offset_m: float = 0.0018,
) -> pv.PolyData:
    """Clip outer skin PolyData to [Z - width/2, Z + width/2] and offset slightly outward."""
    half_w = max(float(width_cm), 0.2) / 200.0
    z_lo = float(z_center_m) - half_w
    z_hi = float(z_center_m) + half_w

    clipped_hi = skin_mesh.clip_scalar(scalars="z_m", value=z_hi, invert=True)
    if clipped_hi.n_points == 0 or clipped_hi.n_cells == 0:
        return pv.PolyData()
    band = clipped_hi.clip_scalar(scalars="z_m", value=z_lo, invert=False)
    if band.n_points == 0 or band.n_cells == 0:
        return pv.PolyData()

    band = band.copy()
    if offset_m != 0.0 and "Normals" in band.point_data:
        normals = np.asarray(band.point_data["Normals"], dtype=np.float64)
        band.points = np.asarray(band.points, dtype=np.float64) + offset_m * normals
    return band


def check_electrodes_inside_band(
    coords_m: np.ndarray,
    z_center_m: float,
    width_cm: float,
    tol_m: float = 1e-4,
) -> np.ndarray:
    """Return boolean mask indicating whether each electrode Z coordinate lies inside the strap band."""
    pts = np.atleast_2d(np.asarray(coords_m, dtype=np.float64))
    if pts.size == 0:
        return np.zeros(0, dtype=bool)
    half_w = max(float(width_cm), 0.0) / 200.0
    return np.abs(pts[:, 2] - float(z_center_m)) <= (half_w + tol_m)


def _r2_and_pinv_predict(
    X_8: np.ndarray,
    Y_strap: np.ndarray,
    T: np.ndarray,
) -> float:
    Y_pred = T @ X_8
    ss_res = float(np.sum((Y_strap - Y_pred) ** 2))
    centered = Y_strap - Y_strap.mean(axis=1, keepdims=True)
    ss_tot = max(float(np.sum(centered * centered)), 1e-30)
    return 1.0 - (ss_res / ss_tot)


class SimulationSession:
    """Stateful Step 4 controller bridging BodyParts3D FEM, HeartLeadOperator, TMP engine, and exports."""

    def __init__(
        self,
        sim_root: Union[str, Path] = SIM_ROOT,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> None:
        self.sim_root = Path(sim_root)
        self.msh_path = self.sim_root / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
        self.cache_12_path = self.sim_root / "meshes" / "bodyparts3d_torso" / "virtual_12lead_cache.npz"
        self.cache_skin_path = self.sim_root / "meshes" / "bodyparts3d_torso" / "skin_electrode_cache.npz"
        self.nstdb_dir = self.sim_root / "meshes" / "nstdb"

        self.mesh: TorsoMesh = load_bodyparts3d_torso(
            self.msh_path, progress_callback=progress_cb
        )
        if progress_cb is not None:
            progress_cb("Partitioning 10 anatomical HeartWall regions...", 0, 0)
        self.partitions: HeartPartitions = partition_heart_wall(self.mesh)
        if progress_cb is not None:
            progress_cb("Assembling sparse HeartLeadOperator & Eikonal wave engine...", 0, 0)
        self.operator = HeartLeadOperator(self.mesh, self.partitions)
        self.engine = CardiacTMPEngine(self.mesh, self.partitions)
        if progress_cb is not None:
            progress_cb("Checking MIT-BIH nstdb noise tracks...", 0, 0)
        self.noise_gen = NSTDBNoiseGenerator(self.nstdb_dir)

        self._lock = threading.Lock()
        self._solver: Optional[LeadFieldSolver] = None
        if not self.cache_12_path.exists():
            if progress_cb is not None:
                progress_cb(
                    "First-start cache: assembling PyAMG FEM preconditioner (~25 s once)...", 0, 9
                )
            self._solver = LeadFieldSolver(self.mesh)
        self.cache_12 = get_or_compute_12lead_fields(
            self.mesh,
            self.partitions,
            self.cache_12_path,
            solver=self._solver,
            progress_callback=progress_cb,
        )
        M_12 = build_standard_12lead_channel_matrix(self.cache_12.electrode_names)
        psi_12_heart = M_12 @ self.cache_12.psi_electrodes_heart
        self.W_12, _ = self.operator.compute_weights(psi_12_heart)
        self.L_12_reg, self.L_12_vent, _ = self.operator.compute_lead_vectors(psi_12_heart)
        self.W_8 = self.W_12[list(IDX_8_IN_12)]
        self.L_8_vent = self.L_12_vent[list(IDX_8_IN_12), :]
        self.L_8_reg = self.L_12_reg[list(IDX_8_IN_12), :, :]

        # Build PyVista surface actors once for instant rendering
        if progress_cb is not None:
            progress_cb("Building 3D torso & heart surface geometry...", 0, 0)
        self.skin_poly: pv.PolyData = build_torso_skin_polydata(self.mesh)
        self.heart_poly: pv.PolyData = build_heart_surface_polydata(self.mesh, self.partitions)

        self._rtol_cache: Dict[int, float] = read_cached_skin_rtols(
            self.cache_skin_path, self.partitions
        )
        self._psi_mem_cache: Dict[int, Tuple[float, np.ndarray]] = {}

        # Cache ONLY the currently selected beat potential matrix U (keeps RAM <= ~1.6 GB)
        # plus lightweight ~44 KB/pad unipolar projections for instant referencing & pad toggles.
        self._active_u_key: Optional[Tuple[str, float, float, float]] = None
        self._active_t: Optional[np.ndarray] = None
        self._active_U: Optional[np.ndarray] = None
        self._active_std12_mv: Optional[np.ndarray] = None
        self._unip_beat_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def needs_beat_rebuild(
        self,
        pathology: str,
        ischemia_severity: float,
        fs: float = 500.0,
        duration_s: float = 1.0,
    ) -> bool:
        """Return True if the active cardiac TMP tensor U must be rebuilt for this beat."""
        sev = round(float(np.clip(ischemia_severity, 0.0, 2.0)), 4)
        key = (pathology, sev, float(fs), float(duration_s))
        return self._active_u_key != key or self._active_U is None

    def get_preset_placements(
        self,
        preset_key_or_label: str,
    ) -> List[ElectrodePlacement]:
        """Build snapped ElectrodePlacement objects for a named preset."""
        label = PRESET_KEY_MAP.get(preset_key_or_label, preset_key_or_label)
        specs = DEFAULT_LAYOUT_PRESETS.get(label, [])
        if not specs:
            return []
        coords = np.array([xyz for _, xyz in specs], dtype=np.float64)
        node_ids, _ = snap_points_to_skin_nodes(self.mesh, coords)
        placements: List[ElectrodePlacement] = []
        for (name, _), nid in zip(specs, node_ids):
            placements.append(
                ElectrodePlacement(
                    name=name,
                    node_id=int(nid),
                    coord_m=self.mesh.points[int(nid)].copy(),
                    rtol_solved=self._rtol_cache.get(int(nid)),
                )
            )
        return placements

    def snap_point_to_placement(self, xyz_m: Sequence[float], name: str) -> ElectrodePlacement:
        """Snap an arbitrary 3D clicked position onto the outer skin surface."""
        node_ids, _ = snap_points_to_skin_nodes(self.mesh, np.asarray(xyz_m, dtype=np.float64)[None, :])
        nid = int(node_ids[0])
        return ElectrodePlacement(
            name=name,
            node_id=nid,
            coord_m=self.mesh.points[nid].copy(),
            rtol_solved=self._rtol_cache.get(nid),
        )

    def uncached_node_ids(self, node_ids: Sequence[int], rtol: float = 1e-6) -> List[int]:
        """Return deduplicated list of node IDs requiring a fresh FEM solve at rtol."""
        out: List[int] = []
        seen = set()
        for raw_nid in node_ids:
            nid = int(raw_nid)
            if nid in seen:
                continue
            seen.add(nid)
            cur = self._rtol_cache.get(nid)
            if cur is None or cur > float(rtol) * 1.05:
                out.append(nid)
        return out

    def ensure_nodes_solved(
        self,
        node_ids: Sequence[int],
        rtol: float = 1e-6,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> np.ndarray:
        """Thread-safe solve/load for skin node IDs at precision rtol, persisting to disk cache."""
        requested = [int(n) for n in node_ids]
        with self._lock:
            missing = self.uncached_node_ids(requested, rtol=rtol)
            # Fast RAM hit when all nodes were already solved in memory at sufficient rtol
            if not missing and all(nid in self._psi_mem_cache for nid in requested):
                return np.vstack([self._psi_mem_cache[nid][1] for nid in requested]).astype(np.float64)

            if missing and self._solver is None:
                if progress_cb is not None:
                    progress_cb("Initializing FEM PyAMG preconditioner (~20 s once)...", 0, len(missing))
                self._solver = LeadFieldSolver(self.mesh, rtol=rtol)

            def _inner_progress(done: int, total: int, nid: int) -> None:
                if progress_cb is not None:
                    if done < total:
                        progress_cb(
                            f"Solving skin node {nid} ({done + 1}/{total}) at rtol={rtol:.0e}...",
                            done,
                            total,
                        )
                    else:
                        progress_cb(f"Cached {total} skin node solve(s).", total, total)

            psi_mat, self._solver = get_or_solve_skin_nodes(
                self.mesh,
                self.partitions,
                requested,
                cache_path=self.cache_skin_path,
                solver=self._solver,
                rtol=rtol,
                progress_callback=_inner_progress if missing else None,
            )
            self._rtol_cache = read_cached_skin_rtols(self.cache_skin_path, self.partitions)
            for nid, row in zip(requested, psi_mat):
                self._psi_mem_cache[int(nid)] = (
                    float(self._rtol_cache.get(int(nid), rtol)),
                    np.asarray(row, dtype=np.float64),
                )
            return psi_mat

    def _get_active_beat_state(
        self,
        pathology: str,
        ischemia_severity: float,
        fs: float = 500.0,
        duration_s: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build or reuse ONLY the active pathology's U matrix to keep peak RAM minimal."""
        sev = round(float(np.clip(ischemia_severity, 0.0, 2.0)), 4)
        key = (pathology, sev, float(fs), float(duration_s))
        with self._lock:
            if self._active_u_key == key and self._active_U is not None:
                return self._active_t, self._active_U, self._active_std12_mv

            n_samples = int(round(fs * duration_s))
            t = np.arange(n_samples, dtype=np.float64) / fs
            # Free old U & unipolar projections before allocating next
            self._active_U = None
            self._unip_beat_cache.clear()
            U = self.engine._build_chamber_potentials(pathology, t, ischemia_severity=sev)
            std12_mv = (self.W_12 @ U) * 1e3
            self._active_u_key = key
            self._active_t = t
            self._active_U = U
            self._active_std12_mv = std12_mv
            return t, U, std12_mv

    def _get_unipolar_beat_projections(
        self,
        active_electrodes: Sequence[ElectrodePlacement],
        psi_unip: np.ndarray,
        U: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute or fetch cached unipolar beat waveforms (N_act, T) and regional (N_act, 10, T)."""
        unip_list: List[np.ndarray] = []
        reg_list: List[np.ndarray] = []
        for idx, e in enumerate(active_electrodes):
            nid = int(e.node_id)
            if nid not in self._unip_beat_cache:
                psi_single = psi_unip[idx : idx + 1]
                w_single, w_reg_single = self.operator.compute_weights(psi_single)
                v_s = ((w_single @ U) * 1e3)[0]
                v_reg_s = project_regional_weights(w_reg_single, U)[0]
                self._unip_beat_cache[nid] = (v_s, v_reg_s)
            v_s, v_reg_s = self._unip_beat_cache[nid]
            unip_list.append(v_s)
            reg_list.append(v_reg_s)
        return np.vstack(unip_list), np.stack(reg_list, axis=0)

    def reapply_noise(
        self,
        snapshot: LiveEvalSnapshot,
        noise_clean: bool = True,
        snr_db: float = 12.0,
        noise_weights: Optional[Dict[str, float]] = None,
        noise_seed: int = 0,
    ) -> LiveEvalSnapshot:
        """Apply toggleable MIT-BIH nstdb noise to an existing snapshot in <5 ms without FEM/U."""
        disp = self.noise_gen.apply_noise(
            snapshot.strap_ecg_clean_mv,
            fs=500.0,
            clean=noise_clean,
            snr_db=snr_db,
            weights=noise_weights,
            seed=noise_seed,
        )
        return replace(
            snapshot,
            strap_ecg_display_mv=disp,
            noise_clean=bool(noise_clean),
            snr_db=float(snr_db),
        )

    def evaluate_live(
        self,
        electrodes: Sequence[ElectrodePlacement],
        referencing_mode: str = "shared_ref",
        ref_electrode: Optional[str] = None,
        bipolar_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        pathology: str = "normal",
        ischemia_severity: float = 1.0,
        noise_clean: bool = True,
        snr_db: float = 12.0,
        noise_weights: Optional[Dict[str, float]] = None,
        noise_seed: int = 0,
        rtol: float = 1e-6,
    ) -> LiveEvalSnapshot:
        """Compute live 3D orthogonality, regional heatmaps, and strap ECGs across active pads."""
        active_electrodes = [e for e in electrodes if e.active]
        if len(active_electrodes) < 2:
            raise ValueError("Keep at least 2 active electrodes enabled to compute channels.")

        elec_names = tuple(e.name for e in active_electrodes)
        node_ids = [e.node_id for e in active_electrodes]
        psi_unip = self.ensure_nodes_solved(node_ids, rtol=rtol)

        # Update resolved rtol tags cleanly on caller's placement objects
        for e in active_electrodes:
            e.rtol_solved = self._rtol_cache.get(e.node_id, rtol)

        resolved_ref = ref_electrode if ref_electrode in elec_names else None
        R, ch_names = build_referencing_matrix(
            elec_names,
            mode=referencing_mode,
            pairs=bipolar_pairs,
            ref_electrode=resolved_ref,
        )
        psi_chan = R @ psi_unip
        L_reg, L_vent, L_rms = self.operator.compute_lead_vectors(psi_chan)

        orth = compute_orthogonality_metrics(L_vent, ch_names)
        t, U, std12_mv = self._get_active_beat_state(pathology, ischemia_severity)
        v_unip_mat, v_reg_unip_mat = self._get_unipolar_beat_projections(
            active_electrodes, psi_unip, U
        )
        strap_clean_mv = R @ v_unip_mat
        reg_mv = np.tensordot(R, v_reg_unip_mat, axes=([1], [0]))

        S_geo_pct, A_energy_pct = compute_regional_attribution(L_rms, [reg_mv])

        # Apply toggleable MIT-BIH nstdb noise
        strap_display_mv = self.noise_gen.apply_noise(
            strap_clean_mv,
            fs=500.0,
            clean=noise_clean,
            snr_db=snr_db,
            weights=noise_weights,
            seed=noise_seed,
        )

        # Active beat clinical 12-lead correlation
        Yc = strap_clean_mv - strap_clean_mv.mean(axis=1, keepdims=True)
        Vc = std12_mv - std12_mv.mean(axis=1, keepdims=True)
        yn = np.maximum(np.linalg.norm(Yc, axis=1, keepdims=True), 1e-12)
        vn = np.maximum(np.linalg.norm(Vc, axis=1, keepdims=True), 1e-12)
        lead_corr = (Yc @ Vc.T) / (yn @ vn.T)
        top_leads: List[Tuple[str, str, float]] = []
        for c_idx, cname in enumerate(ch_names):
            best_j = int(np.argmax(np.abs(lead_corr[c_idx])))
            top_leads.append((cname, STANDARD_12_LEAD_NAMES[best_j], float(lead_corr[c_idx, best_j])))

        # Instant geometry-only dipole & 30-region probe transfer check on active beat
        U8, s8, Vt8 = np.linalg.svd(self.L_8_vent, full_matrices=False)
        damp8 = (1e-3 * float(s8[0])) ** 2
        pinv_L8 = (Vt8.T * (s8 / (s8 ** 2 + damp8))[None, :]) @ U8.T
        T_dip = L_vent @ pinv_L8

        Xp = self.L_8_reg.reshape(8, -1)
        Yp = L_reg.reshape(len(ch_names), -1)
        gram_p = Xp @ Xp.T
        lam_p = 1e-2 * max(float(np.trace(gram_p)) / 8.0, 1e-30)
        T_probe = np.linalg.solve(gram_p + lam_p * np.eye(8), (Yp @ Xp.T).T).T

        x8 = select_8_from_12_leads(std12_mv)
        dipole_r2 = _r2_and_pinv_predict(x8, strap_clean_mv, T_dip)
        probe_r2 = _r2_and_pinv_predict(x8, strap_clean_mv, T_probe)

        return LiveEvalSnapshot(
            channel_names=ch_names,
            referencing_mode=referencing_mode,
            orthogonality=orth,
            S_geo_pct=S_geo_pct,
            A_energy_pct=A_energy_pct,
            clinical_lead_corr=lead_corr,
            top_clinical_leads=top_leads,
            t=t,
            strap_ecg_clean_mv=strap_clean_mv,
            strap_ecg_display_mv=strap_display_mv,
            std12_ecg_clean_mv=std12_mv,
            probe_fem_r2=probe_r2,
            dipole_r2=dipole_r2,
            pathology=pathology,
            ischemia_severity=float(ischemia_severity),
            noise_clean=noise_clean,
            snr_db=float(snr_db),
        )

    def run_full_export(
        self,
        output_dir: Union[str, Path],
        electrodes: Sequence[ElectrodePlacement],
        referencing_mode: str = "shared_ref",
        ref_electrode: Optional[str] = None,
        bipolar_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        ischemia_severity: float = 0.25,
        interactive_rtol: float = 1e-6,
        full_precision_1e10: bool = True,
        include_slips: bool = True,
        slip_cm_values: Tuple[float, ...] = (0.5, 1.0),
        layout_name: str = "custom_chest_strap",
        auto_subfolder: bool = False,
        strap_z_cm: Optional[float] = None,
        strap_width_cm: Optional[float] = None,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Run full Step 3 bridge fit and write strictly separated clean, slip, and stress exports."""
        active_electrodes = [e for e in electrodes if e.active]
        if len(active_electrodes) < 2:
            raise ValueError("Keep at least 2 active electrodes enabled before exporting.")

        base_dir = Path(output_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        export_rtol = 1e-10 if full_precision_1e10 else float(interactive_rtol)

        elec_names = tuple(e.name for e in active_electrodes)
        node_ids = np.array([e.node_id for e in active_electrodes], dtype=np.int32)
        coords_m = np.vstack([self.mesh.points[int(nid)] for nid in node_ids]).astype(np.float64)

        if progress_cb is not None:
            progress_cb(f"Verifying base electrode FEM solves (rtol={export_rtol:.0e})...", 5, 100)

        psi_unip = self.ensure_nodes_solved(
            node_ids,
            rtol=export_rtol,
            progress_cb=(
                (lambda msg, d, tot: progress_cb(msg, 5 + int(25 * d / max(tot, 1)), 100))
                if progress_cb
                else None
            ),
        )
        for e in active_electrodes:
            e.rtol_solved = self._rtol_cache.get(e.node_id, export_rtol)

        resolved_ref = ref_electrode if ref_electrode in elec_names else None
        R, ch_names = build_referencing_matrix(
            elec_names,
            mode=referencing_mode,
            pairs=bipolar_pairs,
            ref_electrode=resolved_ref,
        )
        psi_chan = R @ psi_unip
        W_strap, W_strap_reg = self.operator.compute_weights(psi_chan)
        L_strap_reg, L_strap_vent, L_strap_rms = self.operator.compute_lead_vectors(
            psi_chan, W_strap_reg
        )

        if progress_cb is not None:
            progress_cb("Simulating 13 train & held-out pathology beats...", 35, 100)

        t, bank_waves, bank_reg_waves = project_weights_across_pathology_bank(
            self.engine,
            lead_weights={"std12": self.W_12, "strap": W_strap},
            regional_weights={"strap": W_strap_reg},
            fs=500.0,
            duration_s=1.0,
        )

        if progress_cb is not None:
            progress_cb("Fitting clean multi-region Ridge transfer matrices...", 55, 100)

        clean_result: TransferBridgeResult = fit_clinical_transfer_matrices(
            layout_name=layout_name,
            referencing_mode=referencing_mode,
            electrode_names=elec_names,
            electrode_node_ids=node_ids,
            electrode_coords_m=coords_m,
            channel_names=ch_names,
            referencing_matrix=R,
            L_strap_reg=L_strap_reg,
            L_strap_vent=L_strap_vent,
            L_strap_reg_rms=L_strap_rms,
            L_12_reg=self.L_12_reg,
            L_12_vent=self.L_12_vent,
            strap_waveforms_mv=bank_waves["strap"],
            std12_waveforms_mv=bank_waves["std12"],
            strap_reg_waveforms_mv=bank_reg_waves["strap"],
        )

        z_cm_val = float(strap_z_cm) if strap_z_cm is not None else float(coords_m[:, 2].mean() * 100.0)
        w_cm_val = float(strap_width_cm) if strap_width_cm is not None else DEFAULT_STRAP_WIDTH_CM
        if auto_subfolder:
            sub_name = build_export_folder_name(
                z_center_cm=z_cm_val,
                width_cm=w_cm_val,
                referencing_mode=referencing_mode,
                kappa_3d=clean_result.orthogonality.kappa_3d,
            )
            out_dir = base_dir / sub_name
        else:
            out_dir = base_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        ui_layout_meta = {
            "strap_z_cm": z_cm_val,
            "strap_width_cm": w_cm_val,
            "ref_electrode": resolved_ref,
            "all_electrodes": [
                {
                    "name": e.name,
                    "node_id": int(e.node_id),
                    "coord_m": [float(v) for v in self.mesh.points[int(e.node_id)]],
                    "active": bool(e.active),
                    "rtol_solved": (
                        float(self._rtol_cache.get(int(e.node_id), e.rtol_solved))
                        if self._rtol_cache.get(int(e.node_id), e.rtol_solved) is not None
                        else None
                    ),
                }
                for e in electrodes
            ],
        }
        clean_files = export_clean_transfer(
            clean_result,
            out_dir,
            prefix="clean_transfer_base",
            extra_metadata={"ui_layout": ui_layout_meta},
        )

        # Export stress beats cleanly (held-out rare pathologies + mild ischemia beat)
        stress_keys = [spec[2] for spec in DEFAULT_HELDOUT_SPECS]
        extra_key = f"ischemia_anterior@{round(float(ischemia_severity), 2):.2f}"
        strap_stress = {k: bank_waves["strap"][k] for k in stress_keys}
        std12_stress = {k: bank_waves["std12"][k] for k in stress_keys}
        if extra_key not in strap_stress:
            U_mild = self.engine._build_chamber_potentials(
                "ischemia_anterior", t, ischemia_severity=float(ischemia_severity)
            )
            strap_stress[extra_key] = (W_strap @ U_mild) * 1e3
            std12_stress[extra_key] = (self.W_12 @ U_mild) * 1e3
            del U_mild

        stress_path = export_synthetic_stress_beats(
            out_dir / "synthetic_stress_beats.npz",
            t=t,
            pathology_beats_strap_mv=strap_stress,
            pathology_beats_12_mv=std12_stress,
            channel_names=clean_result.channel_names,
            ischemia_severity=float(ischemia_severity),
        )

        slip_files: Optional[Dict[str, Path]] = None
        slip_variants = []
        if include_slips:
            slip_specs: List[Tuple[str, str, float]] = []
            for cm in slip_cm_values:
                cm_tag = f"{cm:.1f}cm"
                slip_specs.append((f"sup_{cm_tag}", "superior", float(cm)))
                slip_specs.append((f"inf_{cm_tag}", "inferior", float(cm)))
            if 1.0 in slip_cm_values:
                slip_specs.append(("circ_left_1.0cm", "circumferential_left", 1.0))

            if progress_cb is not None:
                progress_cb(
                    f"Evaluating {len(slip_specs)} small strap slip perturbations (rtol={export_rtol:.0e})...",
                    65,
                    100,
                )

            with self._lock:
                if self._solver is None:
                    self._solver = LeadFieldSolver(self.mesh, rtol=export_rtol)
                slip_variants, self._solver = evaluate_slip_variants(
                    mesh=self.mesh,
                    partitions=self.partitions,
                    engine=self.engine,
                    clean_result=clean_result,
                    clean_waveforms_mv=bank_waves["strap"],
                    std12_waveforms_mv=bank_waves["std12"],
                    L_12_reg=self.L_12_reg,
                    L_12_vent=self.L_12_vent,
                    slip_specs=slip_specs,
                    cache_path=self.cache_skin_path,
                    solver=self._solver,
                    rtol=export_rtol,
                    operator=self.operator,
                    progress_callback=(
                        (lambda d, tot, nid: progress_cb(
                            f"Solving slip node {nid} ({d}/{tot})...",
                            65 + int(30 * d / max(tot, 1)),
                            100,
                        ))
                        if progress_cb
                        else None
                    ),
                )
                self._rtol_cache = read_cached_skin_rtols(self.cache_skin_path, self.partitions)
            slip_files = export_slip_perturbations(
                slip_variants, out_dir, prefix="slip_transfer_variants"
            )

        if progress_cb is not None:
            progress_cb("Export complete.", 100, 100)

        return {
            "output_dir": out_dir,
            "clean_files": clean_files,
            "slip_files": slip_files,
            "stress_path": stress_path,
            "clean_result": clean_result,
            "slip_variants": slip_variants,
            "export_rtol": export_rtol,
        }


def load_exported_layout_metadata(
    json_path: Union[str, Path],
    mesh: TorsoMesh,
    rtol_cache: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """Restore electrodes (including active flags), strap Z/width, and referencing from metadata JSON."""
    path = Path(json_path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    if "electrode_node_ids" not in meta and "ui_layout" not in meta:
        raise ValueError(f"File {path.name} is not a clean transfer layout metadata JSON.")

    skin_set = set(int(s) for s in mesh.skin_node_indices)
    rcache = rtol_cache or {}

    if "ui_layout" in meta and isinstance(meta["ui_layout"], dict):
        ui = meta["ui_layout"]
        raw_pads = ui.get("all_electrodes", [])
        placements: List[ElectrodePlacement] = []
        for entry in raw_pads:
            nid = int(entry["node_id"])
            if nid not in skin_set:
                raise ValueError(f"Loaded node_id {nid} is not an outer skin vertex of current mesh.")
            placements.append(
                ElectrodePlacement(
                    name=str(entry["name"]),
                    node_id=nid,
                    coord_m=mesh.points[nid].copy(),
                    rtol_solved=rcache.get(nid, entry.get("rtol_solved")),
                    active=bool(entry.get("active", True)),
                )
            )
        strap_z_cm = float(ui.get("strap_z_cm", DEFAULT_STRAP_Z_CM))
        strap_width_cm = float(ui.get("strap_width_cm", DEFAULT_STRAP_WIDTH_CM))
        ref_elec = ui.get("ref_electrode")
    else:
        names = [str(n) for n in meta["electrode_names"]]
        node_ids = [int(n) for n in meta["electrode_node_ids"]]
        placements = []
        for nm, nid in zip(names, node_ids):
            if nid not in skin_set:
                raise ValueError(f"Loaded node_id {nid} is not an outer skin vertex of current mesh.")
            placements.append(
                ElectrodePlacement(
                    name=nm,
                    node_id=nid,
                    coord_m=mesh.points[nid].copy(),
                    rtol_solved=rcache.get(nid),
                    active=True,
                )
            )
        coords = np.vstack([p.coord_m for p in placements])
        strap_z_cm = round(float(coords[:, 2].mean() * 100.0), 1)
        span_cm = float((coords[:, 2].max() - coords[:, 2].min()) * 100.0)
        strap_width_cm = round(max(DEFAULT_STRAP_WIDTH_CM, span_cm + 2.0), 1)
        ref_elec = None
        ch_names = meta.get("orthogonality", {}).get("channel_names", [])
        if meta.get("referencing_mode") == "shared_ref" and ch_names and "-" in str(ch_names[0]):
            cand = str(ch_names[0]).split("-")[-1]
            if cand in names:
                ref_elec = cand

    return {
        "electrodes": placements,
        "strap_z_cm": strap_z_cm,
        "strap_width_cm": strap_width_cm,
        "referencing_mode": str(meta.get("referencing_mode", "shared_ref")),
        "ref_electrode": ref_elec,
        "layout_name": str(meta.get("layout_name", path.parent.name)),
    }
