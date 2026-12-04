"""3D Eikonal + Transmembrane Potential (TMP) cardiac wave engine and virtual 12-lead simulator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .fem_leadfield import LeadFieldSolver, compute_tet_gradients_and_volumes
from .mesh_loader import TorsoMesh


# Canonical anatomical coordinate mapping verified on BodyParts3D Torso with organs.msh:
#   +X = Anatomical Left,  -X = Anatomical Right
#   -Y = Anatomical Anterior (Chest/Sternum), +Y = Anatomical Posterior (Back/Spine)
#   +Z = Anatomical Superior (Head), -Z = Anatomical Inferior (Feet)
@dataclass(frozen=True)
class AnatomicalAxes:
    """Verified medical LPS coordinate convention and clinical VCG orthonormal basis."""

    coord_system: str = "LPS (+X=Left, +Y=Posterior, +Z=Superior)"
    # Clinical orthogonal ECG/VCG unit vectors in mesh coordinates (meters):
    #   X_ecg (Left -> Right->Left): points toward anatomical Left (+X) -> approximates Lead I
    #   Y_ecg (Superior -> Inferior): points toward anatomical Inferior (-Z) -> approximates Lead aVF
    #   Z_ecg (Posterior -> Anterior): points toward anatomical Anterior (-Y) -> approximates Lead V2
    e_lr: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    e_si: Tuple[float, float, float] = (0.0, 0.0, -1.0)
    e_pa: Tuple[float, float, float] = (0.0, -1.0, 0.0)

    def basis_matrix(self) -> np.ndarray:
        """Return (3, 3) orthonormal matrix whose rows are [e_LR; e_SI; e_PA]."""
        return np.array([self.e_lr, self.e_si, self.e_pa], dtype=np.float64)


AXES = AnatomicalAxes()

HEART_REGION_NAMES: Tuple[str, ...] = (
    "RA",
    "LA",
    "Septum",
    "RVOT",
    "RV_FreeWall",
    "LV_Apex",
    "LV_Anterior",
    "LV_Lateral",
    "LV_Inferior",
    "LV_Posterior",
)

STANDARD_9_ELECTRODE_TARGETS: Dict[str, Tuple[float, float, float]] = {
    # Mason-Likar modified torso placements on verified LPS outer skin (in meters)
    "RA": (-0.145, -0.155, 1.315),
    "LA": (0.145, -0.155, 1.315),
    "LL": (0.105, -0.175, 0.880),
    "V1": (-0.025, -0.220, 1.235),
    "V2": (0.025, -0.220, 1.235),
    "V3": (0.060, -0.222, 1.212),
    "V4": (0.095, -0.220, 1.193),
    "V5": (0.145, -0.172, 1.190),
    "V6": (0.172, -0.108, 1.192),
}

STANDARD_12_LEAD_NAMES: Tuple[str, ...] = (
    "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"
)

SUPPORTED_PATHOLOGIES: Tuple[str, ...] = (
    "normal",
    "ischemia_anterior",
    "ischemia_lateral",
    "ischemia_inferior",
    "ischemia_posterior",
    "rbbb",
    "lbbb",
    "pvc_rv",
    "pvc_lv_lateral",
    "pvc_lv_inferior",
    "afib",
    "long_qt",
)


@dataclass
class HeartPartitions:
    """Geometric subdivision of HeartWall nodes and tetrahedra into 10 cardiac regions."""

    heart_node_ids: np.ndarray          # (N_hnodes,) global node IDs belonging to HeartWall
    heart_tet_ids: np.ndarray           # (N_htets,) global tet IDs belonging to HeartWall
    local_tets: np.ndarray              # (N_htets, 4) local indices into heart_node_ids
    node_region_ids: np.ndarray         # (N_hnodes,) int32 in 0..len(HEART_REGION_NAMES)-1
    tet_region_ids: np.ndarray          # (N_htets,) int32 in 0..len(HEART_REGION_NAMES)-1
    node_transmural: np.ndarray         # (N_hnodes,) float64 in [0=Endo, 1=Epi]
    is_atrial_node: np.ndarray          # (N_hnodes,) bool
    is_ventricular_node: np.ndarray     # (N_hnodes,) bool
    region_names: Tuple[str, ...] = HEART_REGION_NAMES
    apex_pos: np.ndarray = None         # (3,)
    base_pos: np.ndarray = None         # (3,)
    sa_node_pos: np.ndarray = None      # (3,)
    la_center_pos: np.ndarray = None    # (3,)


@dataclass
class Virtual12LeadCache:
    """Cached reciprocal potentials psi_k restricted to HeartWall nodes for all 9 electrodes."""

    electrode_names: Tuple[str, ...]
    electrode_node_ids: np.ndarray      # (9,) int32 global skin node IDs
    electrode_coords: np.ndarray        # (9, 3) float64 in meters
    heart_node_ids: np.ndarray          # (N_hnodes,) int32
    psi_electrodes_heart: np.ndarray    # (9, N_hnodes) float64


def verify_mesh_anatomy(mesh: TorsoMesh) -> Dict[str, np.ndarray]:
    """Verify LPS anatomical orientation using left/right lungs, blood pools, and venae cavae."""
    name_to_id = {v: k for k, v in mesh.tag_names.items()}
    centroids = mesh.points[mesh.tets].mean(axis=1)

    def _mean_pos(tag_name: str) -> np.ndarray:
        tid = name_to_id[tag_name]
        return centroids[mesh.cell_tags == tid].mean(axis=0)

    pos = {
        "LungLeft": _mean_pos("LungLeft"),
        "LungRight": _mean_pos("LungRight"),
        "BloodHeartLeft": _mean_pos("BloodHeartLeft"),
        "BloodHeartRight": _mean_pos("BloodHeartRight"),
        "SVC": _mean_pos("SVC"),
        "IVC": _mean_pos("IVC"),
        "HeartWall": centroids[mesh.heart_tet_mask].mean(axis=0),
    }
    assert pos["LungLeft"][0] > pos["LungRight"][0], "Expected +X = Anatomical Left"
    assert pos["BloodHeartLeft"][0] > pos["BloodHeartRight"][0], "Expected +X = Left Heart"
    assert pos["BloodHeartRight"][1] < pos["BloodHeartLeft"][1], "Expected -Y = Anterior RV"
    assert pos["SVC"][2] > pos["IVC"][2], "Expected +Z = Superior"
    return pos


def _keep_largest_node_component(local_tets: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected subgraph component for a boolean node mask on local_tets."""
    n_nodes = len(mask)
    active_tets = local_tets[np.all(mask[local_tets], axis=1)]
    if len(active_tets) == 0:
        return mask
    rows = np.concatenate([
        active_tets[:, 0], active_tets[:, 0], active_tets[:, 0],
        active_tets[:, 1], active_tets[:, 1], active_tets[:, 2],
    ])
    cols = np.concatenate([
        active_tets[:, 1], active_tets[:, 2], active_tets[:, 3],
        active_tets[:, 2], active_tets[:, 3], active_tets[:, 3],
    ])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_nodes, n_nodes))
    _, labels = connected_components(adj + adj.T, directed=False)
    active_labels = labels[mask]
    uniq, counts = np.unique(active_labels, return_counts=True)
    largest_lbl = uniq[np.argmax(counts)]
    return mask & (labels == largest_lbl)


def partition_heart_wall(mesh: TorsoMesh) -> HeartPartitions:
    """Geometrically partition HeartWall into Atria (RA, LA) and 8 Ventricular regions."""
    verify_mesh_anatomy(mesh)
    name_to_id = {v: k for k, v in mesh.tag_names.items()}

    heart_tet_ids = np.flatnonzero(mesh.heart_tet_mask).astype(np.int32)
    global_htets = mesh.tets[heart_tet_ids]
    heart_node_ids, inv = np.unique(global_htets.ravel(), return_inverse=True)
    heart_node_ids = heart_node_ids.astype(np.int32)
    local_tets = inv.reshape(-1, 4).astype(np.int32)
    hpts = mesh.points[heart_node_ids]

    tet_centroids = mesh.points[mesh.tets].mean(axis=1)
    # Blood cavity node/centroid clouds for fast cKDTree endocardial distance
    bhl_pts = tet_centroids[mesh.cell_tags == name_to_id["BloodHeartLeft"]]
    bhr_pts = tet_centroids[mesh.cell_tags == name_to_id["BloodHeartRight"]]
    pa_pts = tet_centroids[mesh.cell_tags == name_to_id["PA"]]
    svc_pts = tet_centroids[mesh.cell_tags == name_to_id["SVC"]]
    pv_pts = np.vstack([
        tet_centroids[mesh.cell_tags == name_to_id[nm]]
        for nm in ("LSPV", "LIPV", "RSPV", "RIPV")
        if nm in name_to_id
    ])

    # Subsample dense blood clouds uniformly for sub-second KD-tree queries
    bhl_tree = cKDTree(bhl_pts[:: max(1, len(bhl_pts) // 25000)])
    bhr_tree = cKDTree(bhr_pts[:: max(1, len(bhr_pts) // 25000)])
    pa_tree = cKDTree(pa_pts[:: max(1, len(pa_pts) // 5000)])
    pv_tree = cKDTree(pv_pts[:: max(1, len(pv_pts) // 5000)])

    d_left, _ = bhl_tree.query(hpts)
    d_right, _ = bhr_tree.query(hpts)
    d_pa, _ = pa_tree.query(hpts)
    d_pv, _ = pv_tree.query(hpts)

    # Anatomical landmarks in verified LPS coordinates
    # LV Apex is the most leftward (+X), anterior (-Y), inferior (-Z) point of HeartWall
    apex_pos = hpts[int(np.argmax(hpts[:, 0] - hpts[:, 1] - hpts[:, 2]))].copy()
    sa_node_pos = svc_pts[int(np.argmin(svc_pts[:, 2]))].copy()
    la_center_pos = pv_pts.mean(axis=0)
    base_pos = 0.5 * (sa_node_pos + la_center_pos)

    u_ab = base_pos - apex_pos
    u_ab /= np.linalg.norm(u_ab)

    # Orthonormal short-axis frame perpendicular to Apex->Base axis
    e_ant_raw = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    e_ant = e_ant_raw - np.dot(e_ant_raw, u_ab) * u_ab
    e_ant /= np.linalg.norm(e_ant)
    e_lat = np.cross(e_ant, u_ab)  # points toward anatomical Left-Inferior/Lateral
    e_lat /= np.linalg.norm(e_lat)
    if e_lat[0] < 0:
        e_lat = -e_lat

    rel = hpts - apex_pos
    proj_ab = rel @ u_ab  # 0 at apex, ~0.13 m at atrial roof

    # Separate Atria (posterior-superior base behind RVOT/PA) vs Ventricles
    # Anterior RVOT near PA stays ventricular; posterior-superior tissue above AV groove is atrial.
    is_atrial_raw = (proj_ab > 0.084) & (hpts[:, 1] > -0.128) & (d_pa > 0.015)
    is_atrial = _keep_largest_node_component(local_tets, is_atrial_raw)
    is_vent = _keep_largest_node_component(local_tets, ~is_atrial)
    # Any tiny orphaned sliver rejoins its neighbor
    orphan = ~(is_atrial | is_vent)
    is_atrial[orphan] = False
    is_vent[orphan] = True

    reg_idx = {name: i for i, name in enumerate(HEART_REGION_NAMES)}
    node_region = np.full(len(hpts), -1, dtype=np.int32)

    # 1. Atria: RA vs LA split by proximity to Right vs Left blood cavities & PVs
    ra_mask = is_atrial & ((d_right < d_left) & (d_pv > 0.018))
    la_mask = is_atrial & (~ra_mask)
    node_region[ra_mask] = reg_idx["RA"]
    node_region[la_mask] = reg_idx["LA"]

    # 2. Ventricles: Interventricular Septum vs RV vs LV
    septum_mask = is_vent & (np.abs(d_left - d_right) < 0.008) & ((d_left + d_right) < 0.032)
    node_region[septum_mask] = reg_idx["Septum"]

    # Right Ventricle (RVOT superior/near PA vs RV Free Wall)
    rv_mask = is_vent & (~septum_mask) & (d_right < d_left)
    rv_proj_thresh = float(np.percentile(proj_ab[rv_mask], 62))
    rvot_mask = rv_mask & ((proj_ab >= rv_proj_thresh) | (d_pa < 0.025))
    rv_free_mask = rv_mask & (~rvot_mask)
    node_region[rvot_mask] = reg_idx["RVOT"]
    node_region[rv_free_mask] = reg_idx["RV_FreeWall"]

    # Left Ventricle walls (Apex + 4 directional LV walls around ventricular LV blood centroid)
    lv_mask = is_vent & (~septum_mask) & (~rv_mask)
    lv_apex_thresh = float(np.percentile(proj_ab[lv_mask], 22))
    lv_apex_mask = lv_mask & (proj_ab <= lv_apex_thresh)
    node_region[lv_apex_mask] = reg_idx["LV_Apex"]

    lv_ring_mask = lv_mask & (~lv_apex_mask)
    bhl_vent = bhl_pts[(bhl_pts - apex_pos) @ u_ab <= 0.084]
    lv_blood_center = bhl_vent.mean(axis=0) if len(bhl_vent) > 0 else bhl_pts.mean(axis=0)
    v_lv = hpts[lv_ring_mask] - lv_blood_center
    v_lv_unit = v_lv / np.maximum(np.linalg.norm(v_lv, axis=1, keepdims=True), 1e-12)

    # 4 anatomical unit outward vectors in verified LPS (+X=Left, -Y=Ant, +Y=Post, +Z=Sup, -Z=Inf)
    wall_names = ("LV_Anterior", "LV_Lateral", "LV_Inferior", "LV_Posterior")
    wall_dirs = np.array(
        [
            [0.25, -0.85, 0.45],   # Anterior-superior wall (facing V3-V4)
            [0.92, -0.25, 0.15],   # Left lateral wall (facing V5-V6)
            [0.20,  0.20, -0.96],  # Inferior diaphragmatic wall (facing II, III, aVF)
            [0.15,  0.92, 0.25],   # Posterior wall (facing spine / V7-V9)
        ],
        dtype=np.float64,
    )
    wall_dirs /= np.linalg.norm(wall_dirs, axis=1, keepdims=True)
    wall_choice = np.argmax(v_lv_unit @ wall_dirs.T, axis=1)
    ring_ids = np.flatnonzero(lv_ring_mask)
    for w_i, w_name in enumerate(wall_names):
        node_region[ring_ids[wall_choice == w_i]] = reg_idx[w_name]

    # Assign any remaining unassigned ventricular node via nearest assigned region
    unassigned = node_region < 0
    if np.any(unassigned):
        assigned_idx = np.flatnonzero(~unassigned)
        _, nn = cKDTree(hpts[assigned_idx]).query(hpts[unassigned])
        node_region[unassigned] = node_region[assigned_idx[nn]]

    # Transmural normalized distance: 0 = endocardium, 1 = epicardium
    d_endo = np.minimum(d_left, d_right)
    # Normalize robustly against 95th percentile wall thickness (~12 mm)
    wall_scale = float(np.percentile(d_endo[is_vent], 95))
    node_transmural = np.clip(d_endo / max(wall_scale, 1e-4), 0.0, 1.0)

    # Tet region by majority/first-node centroid match (fast mode over 4 vertices)
    tet_regs = node_region[local_tets]  # (N_htets, 4)
    tet_region_ids = tet_regs[:, 0].copy()
    # Pick node 1 if nodes 1&2 agree against node 0, etc.
    agree_12 = tet_regs[:, 1] == tet_regs[:, 2]
    tet_region_ids[agree_12] = tet_regs[agree_12, 1]
    agree_23 = tet_regs[:, 2] == tet_regs[:, 3]
    tet_region_ids[agree_23] = tet_regs[agree_23, 2]

    return HeartPartitions(
        heart_node_ids=heart_node_ids,
        heart_tet_ids=heart_tet_ids,
        local_tets=local_tets,
        node_region_ids=node_region,
        tet_region_ids=tet_region_ids,
        node_transmural=node_transmural,
        is_atrial_node=is_atrial,
        is_ventricular_node=is_vent,
        apex_pos=apex_pos,
        base_pos=base_pos,
        sa_node_pos=sa_node_pos,
        la_center_pos=la_center_pos,
    )


def snap_electrodes_to_skin(
    mesh: TorsoMesh,
    targets: Dict[str, Tuple[float, float, float]],
    anterior_only_names: Tuple[str, ...] = ("RA", "LA", "LL", "V1", "V2", "V3", "V4"),
) -> Tuple[Tuple[str, ...], np.ndarray, np.ndarray]:
    """Snap target 3D anatomical coordinates onto the closest outer torso skin nodes."""
    skin_nodes = mesh.skin_node_indices
    skin_pts = mesh.points[skin_nodes]
    full_tree = cKDTree(skin_pts)

    # Anterior chest mask (-Y is Anterior) prevents clavicle/precordial leads snapping to back
    ant_mask = skin_pts[:, 1] < -0.10
    ant_skin_nodes = skin_nodes[ant_mask]
    ant_tree = cKDTree(skin_pts[ant_mask])

    names = tuple(targets.keys())
    node_ids = np.empty(len(names), dtype=np.int32)
    coords = np.empty((len(names), 3), dtype=np.float64)

    for i, name in enumerate(names):
        tgt = np.asarray(targets[name], dtype=np.float64)
        if name in anterior_only_names:
            _, idx = ant_tree.query(tgt)
            nid = int(ant_skin_nodes[idx])
        else:
            _, idx = full_tree.query(tgt)
            nid = int(skin_nodes[idx])
        node_ids[i] = nid
        coords[i] = mesh.points[nid]

    return names, node_ids, coords


def get_or_compute_12lead_fields(
    mesh: TorsoMesh,
    partitions: HeartPartitions,
    cache_path: str | Path,
    solver: Optional[LeadFieldSolver] = None,
    force_recompute: bool = False,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> Virtual12LeadCache:
    """Load cached 9-electrode heart Lead-Field potentials or solve and cache them once."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_recompute:
        data = np.load(cache_path, allow_pickle=False)
        return Virtual12LeadCache(
            electrode_names=tuple(str(x) for x in data["electrode_names"]),
            electrode_node_ids=data["electrode_node_ids"].astype(np.int32),
            electrode_coords=data["electrode_coords"].astype(np.float64),
            heart_node_ids=data["heart_node_ids"].astype(np.int32),
            psi_electrodes_heart=data["psi_electrodes_heart"].astype(np.float64),
        )

    if solver is None:
        if progress_callback is not None:
            progress_callback(
                "Assembling FEM solver & PyAMG preconditioner for 12-lead cache (~25 s once)...",
                0,
                9,
            )
        solver = LeadFieldSolver(mesh)

    names, node_ids, coords = snap_electrodes_to_skin(mesh, STANDARD_9_ELECTRODE_TARGETS)
    psi_heart = np.empty((len(names), len(partitions.heart_node_ids)), dtype=np.float64)
    for i, nid in enumerate(node_ids):
        if progress_callback is not None:
            progress_callback(
                f"First-start cache: solving clinical lead {names[i]} ({i + 1}/{len(names)})...",
                i,
                len(names),
            )
        psi_full, _ = solver.solve_electrode(int(nid))
        psi_heart[i] = psi_full[partitions.heart_node_ids]
    if progress_callback is not None:
        progress_callback(
            f"Saved virtual 12-lead cache ({len(names)}/{len(names)} leads).",
            len(names),
            len(names),
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
    try:
        np.savez(
            tmp_path,
            electrode_names=np.array(names),
            electrode_node_ids=node_ids,
            electrode_coords=coords,
            heart_node_ids=partitions.heart_node_ids,
            psi_electrodes_heart=psi_heart,
        )
        tmp_path.replace(cache_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return Virtual12LeadCache(
        electrode_names=names,
        electrode_node_ids=node_ids,
        electrode_coords=coords,
        heart_node_ids=partitions.heart_node_ids,
        psi_electrodes_heart=psi_heart,
    )


def build_standard_12lead_channel_matrix(electrode_names: Tuple[str, ...]) -> np.ndarray:
    """Return (12, 9) linear combination matrix mapping [RA, LA, LL, V1..V6] -> 12 leads."""
    idx = {name: i for i, name in enumerate(electrode_names)}
    M = np.zeros((12, len(electrode_names)), dtype=np.float64)
    wct_cols = [idx["RA"], idx["LA"], idx["LL"]]

    # Bipolar limb leads
    M[0, idx["LA"]] = 1.0; M[0, idx["RA"]] = -1.0   # I = LA - RA
    M[1, idx["LL"]] = 1.0; M[1, idx["RA"]] = -1.0   # II = LL - RA
    M[2, idx["LL"]] = 1.0; M[2, idx["LA"]] = -1.0   # III = LL - LA

    # Goldberger augmented unipolar limb leads
    M[3, idx["RA"]] = 1.0; M[3, idx["LA"]] = -0.5; M[3, idx["LL"]] = -0.5  # aVR
    M[4, idx["LA"]] = 1.0; M[4, idx["RA"]] = -0.5; M[4, idx["LL"]] = -0.5  # aVL
    M[5, idx["LL"]] = 1.0; M[5, idx["RA"]] = -0.5; M[5, idx["LA"]] = -0.5  # aVF

    # Precordial leads relative to Wilson's Central Terminal (WCT = (RA+LA+LL)/3)
    for row, vname in enumerate(("V1", "V2", "V3", "V4", "V5", "V6"), start=6):
        M[row, wct_cols] = -1.0 / 3.0
        M[row, idx[vname]] += 1.0
    return M


DEFAULT_REGION_SIGMA_SCALE: Dict[str, float] = {
    # BodyParts3D meshes inflate thin ~3-4 mm RV wall for tetrahedral stability (~532k RV vs ~466k LV tets);
    # 0.35x effective RV wall coupling restores the physiological ~3:1 LV-to-RV myocardial mass ratio.
    "RVOT": 0.35,
    "RV_FreeWall": 0.35,
}


def assemble_nodal_lead_weights(
    mesh: TorsoMesh,
    partitions: HeartPartitions,
    psi_channels_heart: np.ndarray,
    sigma_i: float = 0.14,
    region_sigma_scale: Optional[Dict[str, float]] = None,
    chunk_size: int = 300_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble exact nodal forward weights W (K, N_hnodes) and regional W_reg (K, M_reg, N_hnodes).

    Derived from the bidomain impressed dipole density J_i = -sigma_i * grad(U):
        V_k(t) = sum_e V_e * sigma_i * (L_k(e) . (-grad U_e(t))) = W_k @ U_heart(t)
    Mixed AV-ring tetrahedra (straddling both atrial and ventricular nodes) are excluded to
    enforce the insulating fibrous AV annulus (sigma_i = 0 across the AV plane, preventing
    artificial PR/ST DC baseline steps).
    """
    n_channels, n_hnodes = psi_channels_heart.shape
    n_regions = len(partitions.region_names)
    W_total = np.zeros((n_channels, n_hnodes), dtype=np.float64)
    W_regional = np.zeros((n_channels, n_regions, n_hnodes), dtype=np.float64)

    scale_map = DEFAULT_REGION_SIGMA_SCALE if region_sigma_scale is None else region_sigma_scale
    reg_scales = np.array(
        [float(scale_map.get(rname, 1.0)) for rname in partitions.region_names],
        dtype=np.float64,
    )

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
        # grad_N dot grad_N matrix inside each tet: G_dot[e, p, q] = grad N_p . grad N_q
        g_dot = np.einsum("epi,eqi->epq", grads, grads)
        g_dot *= (vols * sigma_i * reg_scales[reg])[:, None, None]

        for k in range(n_channels):
            psi_loc = psi_channels_heart[k, lt]  # (m, 4)
            # Contribution to each local vertex q of tet e:
            # L_k(e) = sum_p psi_loc[e, p] * grad N_p  ->  -(V_e * sigma_i) * L_k(e) . grad N_q
            contrib = -np.einsum("ep,epq->eq", psi_loc, g_dot)
            np.add.at(W_total[k], lt.ravel(), contrib.ravel())
            for r_id in range(n_regions):
                rm = reg == r_id
                if np.any(rm):
                    np.add.at(W_regional[k, r_id], lt[rm].ravel(), contrib[rm].ravel())

    return W_total, W_regional


def project_regional_weights(W_regional: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Multiply regional weight tensor (K, M, N) by potentials U (N, T) via BLAS matmul in mV."""
    k_ch, n_reg, n_hn = W_regional.shape
    return (W_regional.reshape(k_ch * n_reg, n_hn) @ U).reshape(k_ch, n_reg, U.shape[1]) * 1e3


class CardiacTMPEngine:
    """3D Graph-Geodesic Eikonal + Transmembrane Potential (TMP) cardiac waveform simulator."""

    def __init__(self, mesh: TorsoMesh, partitions: HeartPartitions) -> None:
        self.mesh = mesh
        self.part = partitions
        self.hpts = mesh.points[partitions.heart_node_ids]
        (
            self.atrial_graph,
            self.vent_graph_normal,
            self.vent_graph_rbbb,
            self.vent_graph_lbbb,
            self.vent_graph_pvc,
        ) = self._build_chamber_graphs()
        self.sa_seed, self.purkinje_seeds = self._locate_physiological_seeds()
        self._atr_act_cache: Optional[np.ndarray] = None
        self._vent_act_cache: Dict[str, np.ndarray] = {}

    def _build_chamber_graphs(self) -> Tuple[csr_matrix, csr_matrix, csr_matrix, csr_matrix, csr_matrix]:
        """Build Euclidean edge-length sparse graphs for Atria and Normal/RBBB/LBBB/PVC Ventricles."""
        n_hn = len(self.hpts)
        lt = self.part.local_tets
        edges_u = np.concatenate([lt[:, 0], lt[:, 0], lt[:, 0], lt[:, 1], lt[:, 1], lt[:, 2]])
        edges_v = np.concatenate([lt[:, 1], lt[:, 2], lt[:, 3], lt[:, 2], lt[:, 3], lt[:, 3]])

        # Undirected unique edge lengths
        u = np.minimum(edges_u, edges_v)
        v = np.maximum(edges_u, edges_v)
        pair_key = u.astype(np.int64) * n_hn + v.astype(np.int64)
        _, uniq_idx = np.unique(pair_key, return_index=True)
        u, v = u[uniq_idx], v[uniq_idx]
        lengths = np.linalg.norm(self.hpts[u] - self.hpts[v], axis=1)

        reg_idx = {name: i for i, name in enumerate(self.part.region_names)}
        is_rv = np.isin(self.part.node_region_ids, [reg_idx["RV_FreeWall"], reg_idx["RVOT"]])
        is_lv = self.part.is_ventricular_node & (~is_rv)

        def _masked_graph(node_mask: np.ndarray, fast_node_mask: Optional[np.ndarray]) -> csr_matrix:
            keep = node_mask[u] & node_mask[v]
            uu, vv, dd = u[keep], v[keep], lengths[keep]
            if fast_node_mask is not None:
                both_endo = (
                    (self.part.node_transmural[uu] < 0.22)
                    & (self.part.node_transmural[vv] < 0.22)
                    & fast_node_mask[uu]
                    & fast_node_mask[vv]
                )
                eff_dist = np.where(both_endo, dd / 2.3, dd)
            else:
                eff_dist = dd
            r = np.concatenate([uu, vv])
            c = np.concatenate([vv, uu])
            w = np.concatenate([eff_dist, eff_dist])
            return csr_matrix((w, (r, c)), shape=(n_hn, n_hn))

        return (
            _masked_graph(self.part.is_atrial_node, self.part.is_atrial_node),
            _masked_graph(self.part.is_ventricular_node, self.part.is_ventricular_node),
            _masked_graph(self.part.is_ventricular_node, is_lv),   # RBBB: only LV Purkinje intact
            _masked_graph(self.part.is_ventricular_node, is_rv),   # LBBB: only RV Purkinje intact
            _masked_graph(self.part.is_ventricular_node, None),      # PVC: pure myocardial conduction
        )

    def _locate_physiological_seeds(self) -> Tuple[int, Dict[str, List[Tuple[int, float]]]]:
        """Identify anatomical SA node and left/right His-Purkinje endocardial breakthrough sites."""
        atrial_idx = np.flatnonzero(self.part.is_atrial_node)
        sa_seed = int(atrial_idx[int(np.argmin(np.linalg.norm(self.hpts[atrial_idx] - self.part.sa_node_pos, axis=1)))])

        reg_idx = {name: i for i, name in enumerate(self.part.region_names)}
        endo = self.part.is_ventricular_node & (self.part.node_transmural < 0.30)

        def _nearest_in_region(region_name: str, target_pt: np.ndarray) -> int:
            cand = np.flatnonzero(endo & (self.part.node_region_ids == reg_idx[region_name]))
            if len(cand) == 0:
                cand = np.flatnonzero(self.part.node_region_ids == reg_idx[region_name])
            return int(cand[int(np.argmin(np.linalg.norm(self.hpts[cand] - target_pt, axis=1)))])

        lv_mid = self.hpts[self.part.node_region_ids == reg_idx["Septum"]].mean(axis=0)
        lv_ant_c = self.hpts[self.part.node_region_ids == reg_idx["LV_Anterior"]].mean(axis=0)
        lv_lat_c = self.hpts[self.part.node_region_ids == reg_idx["LV_Lateral"]].mean(axis=0)
        lv_inf_c = self.hpts[self.part.node_region_ids == reg_idx["LV_Inferior"]].mean(axis=0)
        lv_post_c = self.hpts[self.part.node_region_ids == reg_idx["LV_Posterior"]].mean(axis=0)
        rv_c = self.hpts[self.part.node_region_ids == reg_idx["RV_FreeWall"]].mean(axis=0)
        rvot_c = self.hpts[self.part.node_region_ids == reg_idx["RVOT"]].mean(axis=0)

        # Durrer/Scher breakthrough sequence:
        # 1) Left-to-right mid-septum (0 ms) -> physiological septal q in I/V5/V6 & r in V1
        # 2) RV apex/moderator band (+6 ms) & RVOT (+11 ms) complete thin RV early
        # 3) LV apex/anterior/inferior (+7..11 ms) & LV lateral/posterior (+18..23 ms) complete last
        seeds = {
            "left_bundle": [
                (_nearest_in_region("Septum", lv_mid + np.array([0.006, 0.0, 0.0])), 0.000),
                (_nearest_in_region("LV_Apex", self.part.apex_pos), 0.007),
                (_nearest_in_region("LV_Anterior", lv_ant_c), 0.010),
                (_nearest_in_region("LV_Inferior", lv_inf_c), 0.011),
                (_nearest_in_region("LV_Lateral", lv_lat_c), 0.018),
                (_nearest_in_region("LV_Posterior", lv_post_c), 0.023),
            ],
            "right_bundle": [
                (_nearest_in_region("RV_FreeWall", rv_c + np.array([0.0, -0.01, -0.015])), 0.006),
                (_nearest_in_region("RVOT", rvot_c), 0.011),
            ],
        }
        return sa_seed, seeds

    def _compute_activation_times(
        self,
        graph: csr_matrix,
        seeds: List[Tuple[int, float]],
        velocity_m_s: float,
    ) -> np.ndarray:
        """Compute minimum arrival time across all nodes in a chamber graph."""
        best = np.full(graph.shape[0], np.inf, dtype=np.float64)
        for seed_node, delay_s in seeds:
            dist = dijkstra(graph, directed=False, indices=seed_node)
            t_arr = delay_s + dist / velocity_m_s
            best = np.minimum(best, t_arr)
        return best

    @staticmethod
    def _tmp_waveform(
        t: np.ndarray,
        t_dep: np.ndarray,
        apd: np.ndarray,
        u_rest: np.ndarray,
        u_plat: np.ndarray,
        tau_up: float = 0.0035,
        tau_rep: float = 0.044,
    ) -> np.ndarray:
        """Vectorized smooth Transmembrane Action Potential U(n, t) in Volts."""
        dt_dep = t[None, :] - t_dep[:, None]
        dt_rep = t[None, :] - (t_dep[:, None] + apd[:, None])
        act = 0.5 * (1.0 + np.tanh(dt_dep / tau_up))
        rec = 0.5 * (1.0 - np.tanh(dt_rep / tau_rep))
        return u_rest[:, None] + (u_plat - u_rest)[:, None] * (act * rec)

    def _build_chamber_potentials(
        self,
        pathology: str,
        t: np.ndarray,
        ischemia_severity: float = 1.0,
    ) -> np.ndarray:
        """Compute nodal TMP waveforms U(node, t) in Volts across HeartWall for a pathology."""
        if pathology not in SUPPORTED_PATHOLOGIES:
            raise ValueError(f"Unsupported pathology '{pathology}'. Choose from {SUPPORTED_PATHOLOGIES}")

        n_hn = len(self.hpts)
        U = np.full((n_hn, len(t)), -0.085, dtype=np.float64)
        reg_idx = {name: i for i, name in enumerate(self.part.region_names)}

        # --- 1. Atrial Depolarization / Repolarization (P-wave at t = 0.08..0.17 s) ---
        atr_nodes = np.flatnonzero(self.part.is_atrial_node)
        p_onset = 0.080
        if pathology.startswith("pvc_"):
            pass
        elif pathology == "afib":
            # Smooth spatially coherent re-entrant atrial fibrillatory wavelets (no per-node random cancellation)
            ax = self.hpts[atr_nodes, 0]
            ay = self.hpts[atr_nodes, 1]
            az = self.hpts[atr_nodes, 2]
            f_wave = (
                0.015 * np.sin(2 * np.pi * 5.6 * t[None, :] + (85.0 * ax[:, None] - 55.0 * ay[:, None]))
                + 0.011 * np.cos(2 * np.pi * 6.9 * t[None, :] + (95.0 * az[:, None] + 65.0 * ax[:, None]))
            )
            U[atr_nodes] = -0.085 + f_wave
        else:
            if self._atr_act_cache is None:
                t_atr_raw = self._compute_activation_times(
                    self.atrial_graph, [(self.sa_seed, p_onset)], velocity_m_s=0.65
                )
                self._atr_act_cache = t_atr_raw[atr_nodes]
            t_atr = self._atr_act_cache
            atr_apd = np.full(len(atr_nodes), 0.140, dtype=np.float64)
            u_rest_a = np.full(len(atr_nodes), -0.085, dtype=np.float64)
            u_plat_a = np.full(len(atr_nodes), -0.035, dtype=np.float64)
            U[atr_nodes] = self._tmp_waveform(
                t, t_atr, atr_apd, u_rest_a, u_plat_a, tau_up=0.006, tau_rep=0.038
            )

        # --- 2. Ventricular Depolarization & Repolarization (QRS at ~0.24 s, T-wave ~0.50 s) ---
        qrs_onset = 0.240
        vent_nodes = np.flatnonzero(self.part.is_ventricular_node)

        v_key = (
            pathology
            if pathology in ("rbbb", "lbbb") or pathology.startswith("pvc_")
            else "normal"
        )
        if v_key not in self._vent_act_cache:
            if pathology == "rbbb":
                seeds = list(self.purkinje_seeds["left_bundle"])
                v_graph = self.vent_graph_rbbb
                v_cond = 0.34
            elif pathology == "lbbb":
                seeds = list(self.purkinje_seeds["right_bundle"])
                v_graph = self.vent_graph_lbbb
                v_cond = 0.34
            elif pathology.startswith("pvc_"):
                pvc_map = {
                    "pvc_rv": "RV_FreeWall",
                    "pvc_lv_lateral": "LV_Lateral",
                    "pvc_lv_inferior": "LV_Inferior",
                }
                target_reg = reg_idx[pvc_map[pathology]]
                cand = np.flatnonzero(self.part.is_ventricular_node & (self.part.node_region_ids == target_reg))
                c_center = self.hpts[cand].mean(axis=0)
                ectopic_seed = int(cand[int(np.argmin(np.linalg.norm(self.hpts[cand] - c_center, axis=1)))])
                seeds = [(ectopic_seed, 0.0)]
                v_graph = self.vent_graph_pvc
                v_cond = 0.42
            else:
                seeds = self.purkinje_seeds["left_bundle"] + self.purkinje_seeds["right_bundle"]
                v_graph = self.vent_graph_normal
                v_cond = 0.35

            t_vent_raw = self._compute_activation_times(
                v_graph,
                [(s, qrs_onset + d) for s, d in seeds],
                velocity_m_s=v_cond,
            )
            self._vent_act_cache[v_key] = t_vent_raw[vent_nodes]
        t_vent = self._vent_act_cache[v_key]

        # Transmural APD gradient (~18 ms): Endocardium repolarizes AFTER Epicardium
        # -> Concordant upright T-wave (~25-45% of R-wave amplitude)
        tm = self.part.node_transmural[vent_nodes]
        apd_vent = 0.275 - 0.018 * tm
        rel_ab = (self.hpts[vent_nodes] - self.part.apex_pos) @ (
            (self.part.base_pos - self.part.apex_pos) / np.linalg.norm(self.part.base_pos - self.part.apex_pos)
        )
        apd_vent += 0.008 * np.clip(rel_ab / 0.09, 0.0, 1.0)

        if pathology == "long_qt":
            apd_vent += 0.115

        u_rest_v = np.full(len(vent_nodes), -0.085, dtype=np.float64)
        u_plat_v = np.full(len(vent_nodes), 0.015, dtype=np.float64)

        # Smooth epicardial-weighted coronary territories (avoids artificial step artifacts across hard borders)
        isch_centers = {
            "ischemia_anterior": np.array([0.045, -0.158, 1.215], dtype=np.float64),   # LAD anterior LV
            "ischemia_lateral": np.array([0.070, -0.125, 1.220], dtype=np.float64),    # LCx lateral LV
            "ischemia_inferior": np.array([0.035, -0.115, 1.180], dtype=np.float64),   # RCA inferior LV
            "ischemia_posterior": np.array([0.025, -0.080, 1.220], dtype=np.float64),  # Posterior LCx/RCA
        }
        if pathology in isch_centers:
            sev = float(np.clip(ischemia_severity, 0.0, 2.0))
            ctr = isch_centers[pathology]
            d2 = np.sum((self.hpts[vent_nodes] - ctr) ** 2, axis=1)
            g = np.exp(-d2 / (2.0 * (0.032 ** 2))) * (0.25 + 0.75 * tm)
            u_rest_v += 0.016 * sev * g
            u_plat_v -= 0.024 * sev * g
            apd_vent -= 0.035 * sev * g

        U[vent_nodes] = self._tmp_waveform(
            t, t_vent, apd_vent, u_rest_v, u_plat_v, tau_up=0.0035, tau_rep=0.044
        )

        # Re-reference to baseline diastolic resting state so TP segment = 0 mV
        U -= U[:, 0:1]
        return U

    def simulate_ecg(
        self,
        W_total: np.ndarray,
        pathology: str = "normal",
        fs: float = 500.0,
        duration_s: float = 1.0,
        W_regional: Optional[np.ndarray] = None,
        ischemia_severity: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Simulate ECG waveforms (K, T) in millivolts (mV) and optional regional breakdown (K, M, T)."""
        n_samples = int(round(fs * duration_s))
        t = np.arange(n_samples, dtype=np.float64) / fs
        U = self._build_chamber_potentials(
            pathology, t, ischemia_severity=ischemia_severity
        )
        # W @ U gives Volts -> multiply by 1000.0 for millivolts (mV)
        ecg_mv = (W_total @ U) * 1e3
        reg_mv = project_regional_weights(W_regional, U) if W_regional is not None else None
        return t, ecg_mv, reg_mv
