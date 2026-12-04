"""Torso-heart tetrahedral mesh loading, conductivity mapping, and analytical validation meshes."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, Dict, Optional

import meshio
import numpy as np
from scipy.spatial import Delaunay

from .asset_manager import ensure_bodyparts3d_mesh


# Low-frequency (10-100 Hz) tissue conductivities in S/m (Gabriel et al., 1996 / 2009)
DEFAULT_CONDUCTIVITIES: Dict[str, float] = {
    "Body": 0.20,              # Bulk torso / muscle-fat effective tissue
    "LungLeft": 0.07,          # Inflated lung parenchyma
    "LungRight": 0.07,
    "HeartWall": 0.25,         # Myocardium
    "Aorta": 0.30,             # Major vessel wall
    "SVC": 0.30,
    "IVC": 0.30,
    "PA": 0.30,
    "LSPV": 0.30,
    "LIPV": 0.30,
    "RSPV": 0.30,
    "RIPV": 0.30,
    "BloodHeartLeft": 0.65,    # Intracardiac blood cavities (Brody effect)
    "BloodHeartRight": 0.65,
    "BloodAorta": 0.65,
    "BloodSVC": 0.65,
    "BloodIVC": 0.65,
    "BloodPA": 0.65,
    "BloodLSPV": 0.65,
    "BloodLIPV": 0.65,
    "BloodRSPV": 0.65,
    "BloodRIPV": 0.65,
    "Air": 0.001,              # Kept strictly positive for SPD FEM conditioning
}


@dataclass
class TorsoMesh:
    """Container for a validated 3D tetrahedral torso/volume-conductor mesh (in meters)."""

    points: np.ndarray            # (N_nodes, 3) float64 in meters
    tets: np.ndarray              # (N_tets, 4) int32
    cell_tags: np.ndarray         # (N_tets,) int32
    tag_names: Dict[int, str]     # tag_id -> organ name
    conductivities: np.ndarray    # (N_tets,) float64 in S/m
    heart_tet_mask: np.ndarray    # (N_tets,) bool
    skin_faces: np.ndarray        # (N_skin_faces, 3) int32 (outer skin surface only)
    skin_node_indices: np.ndarray # (N_skin_nodes,) int32
    name: str = "TorsoMesh"


def _assign_conductivity(region_name: str, conductivity_map: Dict[str, float]) -> float:
    """Map an organ region name to low-frequency conductivity (S/m)."""
    if region_name in conductivity_map:
        return float(conductivity_map[region_name])
    lower = region_name.lower()
    if "blood" in lower:
        return 0.65
    if "lung" in lower:
        return 0.07
    if "heart" in lower or "ventricle" in lower or "myocard" in lower or "atrium" in lower:
        return 0.25
    if "air" in lower or "trachea" in lower or "bronch" in lower:
        return 0.001
    if any(v in lower for v in ("aorta", "svc", "ivc", "pa", "pv", "vein", "artery")):
        return 0.30
    return 0.20


def _compute_tet_volumes_chunked(points: np.ndarray, tets: np.ndarray, chunk_size: int = 500_000) -> np.ndarray:
    """Compute positive volume V_e for each tetrahedron in memory-bounded chunks."""
    n_tets = tets.shape[0]
    vols = np.empty(n_tets, dtype=np.float64)
    for start in range(0, n_tets, chunk_size):
        end = min(start + chunk_size, n_tets)
        tet_c = tets[start:end]
        p0 = points[tet_c[:, 0]]
        e1 = points[tet_c[:, 1]] - p0
        e2 = points[tet_c[:, 2]] - p0
        e3 = points[tet_c[:, 3]] - p0
        det = np.einsum("ij,ij->i", e1, np.cross(e2, e3))
        vols[start:end] = np.abs(det) / 6.0
    return vols


def _compact_largest_component(
    points: np.ndarray,
    tets: np.ndarray,
    cell_tags: np.ndarray,
    conductivities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep the largest connected tetrahedral component and remove unreferenced vertices."""
    n_nodes = points.shape[0]
    n_tets = tets.shape[0]

    # Union-Find over nodes connected by tetrahedron edges
    parent = np.arange(n_nodes, dtype=np.int32)

    def find_root_batch(arr: np.ndarray) -> np.ndarray:
        cur = arr.copy()
        while True:
            nxt = parent[cur]
            changed = nxt != cur
            if not np.any(changed):
                return cur
            parent[cur[changed]] = parent[nxt[changed]]
            cur = parent[cur]

    # Process edges in chunks so RAM stays small
    chunk = 500_000
    for start in range(0, n_tets, chunk):
        end = min(start + chunk, n_tets)
        t = tets[start:end]
        for col in (1, 2, 3):
            u = t[:, 0]
            v = t[:, col]
            while True:
                ru = find_root_batch(u)
                rv = find_root_batch(v)
                diff = ru != rv
                if not np.any(diff):
                    break
                r_hi = np.maximum(ru[diff], rv[diff])
                r_lo = np.minimum(ru[diff], rv[diff])
                parent[r_hi] = r_lo

    tet_roots = find_root_batch(tets[:, 0])
    uniq_roots, counts = np.unique(tet_roots, return_counts=True)
    if len(uniq_roots) > 1:
        main_root = uniq_roots[np.argmax(counts)]
        keep_tet = tet_roots == main_root
        tets = tets[keep_tet]
        cell_tags = cell_tags[keep_tet]
        conductivities = conductivities[keep_tet]

    # Compact unreferenced vertices
    used_nodes, inv = np.unique(tets.ravel(), return_inverse=True)
    if len(used_nodes) != n_nodes:
        points = points[used_nodes]
        tets = inv.reshape(-1, 4).astype(np.int32)
    else:
        tets = tets.astype(np.int32, copy=False)

    return points, tets, cell_tags, conductivities


def extract_outer_skin_faces(points: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract triangles of the outermost closed boundary surface (excluding internal air voids).

    Uses 63-bit packed sorted vertex keys when N_nodes < 2^21 for fast, low-memory duplicate
    cancellation across millions of tetrahedra.
    """
    n_nodes = points.shape[0]
    n_tets = tets.shape[0]
    if n_nodes >= (1 << 21):
        raise ValueError(f"Node count {n_nodes} exceeds 21-bit face packing limit (2,097,151).")

    # Extract all 4 faces per tetrahedron in sorted vertex order (a < b < c)
    n_faces_total = n_tets * 4
    keys = np.empty(n_faces_total, dtype=np.uint64)
    face_lut = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))

    chunk = 500_000
    offset = 0
    for start in range(0, n_tets, chunk):
        end = min(start + chunk, n_tets)
        tc = tets[start:end]
        m = end - start
        f_block = np.empty((m, 4, 3), dtype=np.uint64)
        for fi, (c0, c1, c2) in enumerate(face_lut):
            f_block[:, fi, 0] = tc[:, c0]
            f_block[:, fi, 1] = tc[:, c1]
            f_block[:, fi, 2] = tc[:, c2]
        f_flat = f_block.reshape(-1, 3)
        f_flat.sort(axis=1)
        packed = (f_flat[:, 0] << 42) | (f_flat[:, 1] << 21) | f_flat[:, 2]
        keys[offset : offset + 4 * m] = packed
        offset += 4 * m

    # Any face shared by 2 tetrahedra appears twice when sorted; boundary faces appear once.
    keys.sort()
    n = keys.shape[0]
    is_unique = np.ones(n, dtype=bool)
    dup = keys[1:] == keys[:-1]
    is_unique[:-1] &= ~dup
    is_unique[1:] &= ~dup
    boundary_keys = keys[is_unique]
    del keys, dup, is_unique

    mask21 = np.uint64((1 << 21) - 1)
    a = ((boundary_keys >> 42) & mask21).astype(np.int32)
    b = ((boundary_keys >> 21) & mask21).astype(np.int32)
    c = (boundary_keys & mask21).astype(np.int32)
    boundary_faces = np.column_stack([a, b, c])

    # Partition boundary surface into connected components via vertex adjacency and pick the
    # component with the largest spatial bounding-box span (excludes inner tracheal/airway lumen).
    adj: Dict[int, list[int]] = {}
    for tri in boundary_faces:
        v0, v1, v2 = int(tri[0]), int(tri[1]), int(tri[2])
        adj.setdefault(v0, []).extend((v1, v2))
        adj.setdefault(v1, []).extend((v0, v2))
        adj.setdefault(v2, []).extend((v0, v1))

    visited: set[int] = set()
    best_comp_nodes: set[int] = set()
    best_diag = -1.0

    for start_v in adj:
        if start_v in visited:
            continue
        comp: list[int] = []
        q = deque([start_v])
        visited.add(start_v)
        while q:
            u = q.popleft()
            comp.append(u)
            for w in adj[u]:
                if w not in visited:
                    visited.add(w)
                    q.append(w)
        comp_pts = points[np.array(comp, dtype=np.int32)]
        diag = float(np.linalg.norm(comp_pts.max(axis=0) - comp_pts.min(axis=0)))
        if diag > best_diag:
            best_diag = diag
            best_comp_nodes = set(comp)

    if len(best_comp_nodes) < len(adj):
        keep_face = np.array([int(f[0]) in best_comp_nodes for f in boundary_faces], dtype=bool)
        skin_faces = boundary_faces[keep_face]
    else:
        skin_faces = boundary_faces

    skin_node_indices = np.unique(skin_faces.ravel()).astype(np.int32)
    return skin_faces, skin_node_indices


def load_bodyparts3d_torso(
    msh_path: str | Path,
    cache_path: Optional[str | Path] = None,
    conductivity_map: Optional[Dict[str, float]] = None,
    force_reload: bool = False,
    auto_download: bool = True,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> TorsoMesh:
    """Load the BodyParts3D tetrahedral torso mesh (.msh) with optional fast binary .npz cache."""
    msh_path = Path(msh_path)
    if cache_path is None:
        cache_path = msh_path.with_suffix(".cached_fem.npz")
    else:
        cache_path = Path(cache_path)

    cmap = DEFAULT_CONDUCTIVITIES if conductivity_map is None else conductivity_map

    if cache_path.exists() and not force_reload:
        if progress_callback is not None:
            progress_callback(f"Loading cached torso mesh ({cache_path.name})...", 0, 0)
        data = np.load(cache_path, allow_pickle=False)
        tag_ids = data["tag_ids"]
        tag_labels = data["tag_labels"]
        tag_names = {int(tid): str(lbl) for tid, lbl in zip(tag_ids, tag_labels)}
        conductivities = np.empty(data["cell_tags"].shape[0], dtype=np.float64)
        for tid, name in tag_names.items():
            conductivities[data["cell_tags"] == tid] = _assign_conductivity(name, cmap)
        return TorsoMesh(
            points=data["points"],
            tets=data["tets"],
            cell_tags=data["cell_tags"],
            tag_names=tag_names,
            conductivities=conductivities,
            heart_tet_mask=data["heart_tet_mask"],
            skin_faces=data["skin_faces"],
            skin_node_indices=data["skin_node_indices"],
            name=msh_path.name,
        )

    if not msh_path.exists() and msh_path.name == "Torso with organs.msh":
        ensure_bodyparts3d_mesh(
            msh_path,
            auto_download=auto_download,
            progress_callback=progress_callback,
        )

    if progress_callback is not None:
        progress_callback(
            "Parsing BodyParts3D Gmsh mesh & building .cached_fem.npz (~25 s once)...", 0, 0
        )
    t0 = time.perf_counter()
    mesh = meshio.read(msh_path)

    points = np.asarray(mesh.points, dtype=np.float64)
    # Auto-convert mm -> m if bounding-box extent > 10 units
    span = points.max(axis=0) - points.min(axis=0)
    if np.max(span) > 10.0:
        points = points * 1e-3

    # Build tag_id -> organ name dictionary from Gmsh field_data
    tag_names: Dict[int, str] = {}
    for region_name, arr in mesh.field_data.items():
        if len(arr) >= 2 and int(arr[1]) == 3:
            tag_names[int(arr[0])] = str(region_name)
        elif len(arr) >= 1:
            tag_names[int(arr[0])] = str(region_name)

    tet_blocks = []
    tag_blocks = []
    phys_list = mesh.cell_data.get("gmsh:physical", None)
    for idx, cb in enumerate(mesh.cells):
        if cb.type == "tetra":
            tet_blocks.append(cb.data.astype(np.int32, copy=False))
            if phys_list is not None:
                tag_blocks.append(phys_list[idx].astype(np.int32, copy=False))
            else:
                tag_blocks.append(np.ones(cb.data.shape[0], dtype=np.int32))

    if not tet_blocks:
        raise RuntimeError(f"No tetrahedral cells found in {msh_path}")

    tets = np.vstack(tet_blocks)
    cell_tags = np.concatenate(tag_blocks)
    del tet_blocks, tag_blocks, mesh

    # Filter degenerate zero-volume slivers
    vols = _compute_tet_volumes_chunked(points, tets)
    valid = vols > 1e-18
    if not np.all(valid):
        tets = tets[valid]
        cell_tags = cell_tags[valid]
    del vols, valid

    conductivities = np.empty(cell_tags.shape[0], dtype=np.float64)
    for tid in np.unique(cell_tags):
        name = tag_names.get(int(tid), f"Region_{int(tid)}")
        tag_names[int(tid)] = name
        conductivities[cell_tags == tid] = _assign_conductivity(name, cmap)

    points, tets, cell_tags, conductivities = _compact_largest_component(
        points, tets, cell_tags, conductivities
    )

    heart_tag_ids = [
        tid for tid, rname in tag_names.items()
        if "heartwall" in rname.lower() or "myocard" in rname.lower()
    ]
    heart_tet_mask = np.isin(cell_tags, heart_tag_ids)

    skin_faces, skin_node_indices = extract_outer_skin_faces(points, tets)

    # Save binary cache atomically for sub-second future loading
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tag_ids_arr = np.array(list(tag_names.keys()), dtype=np.int32)
    tag_labels_arr = np.array([tag_names[int(k)] for k in tag_ids_arr])
    tmp_cache = cache_path.with_name(cache_path.stem + ".tmp.npz")
    try:
        np.savez(
            tmp_cache,
            points=points,
            tets=tets,
            cell_tags=cell_tags,
            tag_ids=tag_ids_arr,
            tag_labels=tag_labels_arr,
            heart_tet_mask=heart_tet_mask,
            skin_faces=skin_faces,
            skin_node_indices=skin_node_indices,
        )
        tmp_cache.replace(cache_path)
    except Exception:
        tmp_cache.unlink(missing_ok=True)
        raise
    _ = time.perf_counter() - t0

    return TorsoMesh(
        points=points,
        tets=tets,
        cell_tags=cell_tags,
        tag_names=tag_names,
        conductivities=conductivities,
        heart_tet_mask=heart_tet_mask,
        skin_faces=skin_faces,
        skin_node_indices=skin_node_indices,
        name=msh_path.name,
    )


def _fibonacci_sphere(n_points: int, radius: float) -> np.ndarray:
    """Generate quasi-uniformly distributed points on a sphere of given radius."""
    if n_points == 1:
        return np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    return np.column_stack([x, y, z])


def generate_sphere_mesh(
    radius: float = 0.15,
    sigma: float = 0.25,
    n_shells: int = 9,
    outer_points: int = 1600,
) -> TorsoMesh:
    """Generate a smooth homogeneous 3D tetrahedral sphere mesh for Tier 1 analytical validation."""
    # Place a small regular tetrahedron centered right at the origin so a centroid lies at (0, 0, 0)
    r_inner = 0.004 * (radius / 0.15)
    reg_tet = r_inner * np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    ) / np.sqrt(3.0)
    pts_list = [reg_tet]
    radii = np.linspace(radius / n_shells, radius, n_shells)
    for r in radii:
        if r <= r_inner * 1.5:
            continue
        n_shell_pts = max(12, int(round(outer_points * (r / radius) ** 2)))
        pts_list.append(_fibonacci_sphere(n_shell_pts, float(r)))

    points = np.vstack(pts_list)
    tri = Delaunay(points)
    tets = tri.simplices.astype(np.int32)

    vols = _compute_tet_volumes_chunked(points, tets)
    tets = tets[vols > 1e-16]

    cell_tags = np.ones(tets.shape[0], dtype=np.int32)
    conductivities = np.full(tets.shape[0], float(sigma), dtype=np.float64)
    points, tets, cell_tags, conductivities = _compact_largest_component(
        points, tets, cell_tags, conductivities
    )

    skin_faces, skin_node_indices = extract_outer_skin_faces(points, tets)
    heart_tet_mask = np.ones(tets.shape[0], dtype=bool)

    return TorsoMesh(
        points=points,
        tets=tets,
        cell_tags=cell_tags,
        tag_names={1: "HomogeneousSphere"},
        conductivities=conductivities,
        heart_tet_mask=heart_tet_mask,
        skin_faces=skin_faces,
        skin_node_indices=skin_node_indices,
        name=f"Sphere_R{radius:.2f}m",
    )
