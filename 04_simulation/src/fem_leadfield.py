"""3D P1 tetrahedral FEM Lead-Field solver using Helmholtz Reciprocity and PyAMG."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, Optional, Tuple

import numpy as np
import pyamg
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import cg

from .mesh_loader import TorsoMesh


@dataclass(frozen=True)
class SolveInfo:
    """Performance and convergence telemetry for a single-electrode FEM solve."""

    node_idx: int
    solve_time_s: float
    cg_iters: int
    rel_residual: float
    cached: bool = False


def compute_tet_gradients_and_volumes(
    points: np.ndarray,
    tets: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute constant P1 basis gradients (m, 4, 3) and volumes (m,) for tetrahedra."""
    p0 = points[tets[:, 0]]
    e1 = points[tets[:, 1]] - p0
    e2 = points[tets[:, 2]] - p0
    e3 = points[tets[:, 3]] - p0

    c23 = np.cross(e2, e3)
    c31 = np.cross(e3, e1)
    c12 = np.cross(e1, e2)

    det = np.einsum("ij,ij->i", e1, c23)
    volumes = np.abs(det) / 6.0

    inv_det = (1.0 / det)[:, None]
    g1 = c23 * inv_det
    g2 = c31 * inv_det
    g3 = c12 * inv_det
    g0 = -(g1 + g2 + g3)

    gradients = np.stack([g0, g1, g2, g3], axis=1)  # (m, 4, 3)
    return gradients, volumes


class LeadFieldSolver:
    """Solves the 3D P1-FEM Laplace/Poisson Lead-Field system on a TorsoMesh."""

    def __init__(
        self,
        mesh: TorsoMesh,
        ground_node: Optional[int] = None,
        chunk_size: int = 250_000,
        rtol: float = 1e-10,
        maxiter: int = 500,
    ) -> None:
        self.mesh = mesh
        self.n_nodes = mesh.points.shape[0]
        self.n_tets = mesh.tets.shape[0]
        self.rtol = rtol
        self.maxiter = maxiter

        if ground_node is None:
            # Pick the lowest-z outer skin node as the reference ground node
            skin_z = mesh.points[mesh.skin_node_indices, 2]
            self.ground_node = int(mesh.skin_node_indices[int(np.argmin(skin_z))])
        else:
            self.ground_node = int(ground_node)

        self._psi_cache: Dict[int, np.ndarray] = {}

        # 1. Assemble global SPD stiffness matrix K in memory-bounded chunks while caching
        #    gradients & volumes exclusively for active heart tetrahedra.
        t_asm_start = time.perf_counter()
        self.K, self.heart_gradients, self.heart_volumes = self._assemble_stiffness_chunked(
            chunk_size=chunk_size
        )
        self.assembly_time_s = time.perf_counter() - t_asm_start

        # 2. Build Algebraic Multigrid (AMG) preconditioner once
        t_amg_start = time.perf_counter()
        self.ml = pyamg.smoothed_aggregation_solver(self.K)
        self.M = self.ml.aspreconditioner(cycle="V")
        self.amg_setup_time_s = time.perf_counter() - t_amg_start

        self.heart_tet_indices = np.flatnonzero(mesh.heart_tet_mask)

    def _assemble_stiffness_chunked(
        self,
        chunk_size: int,
    ) -> Tuple[csr_matrix, np.ndarray, np.ndarray]:
        """Assemble global CSR stiffness matrix K and cache heart-only gradients/volumes."""
        n_nodes = self.n_nodes
        n_tets = self.n_tets
        pts = self.mesh.points
        tets = self.mesh.tets
        sigmas = self.mesh.conductivities
        heart_mask = self.mesh.heart_tet_mask

        n_heart = int(np.count_nonzero(heart_mask))
        heart_grads = np.empty((n_heart, 4, 3), dtype=np.float64)
        heart_vols = np.empty(n_heart, dtype=np.float64)
        heart_cursor = 0

        chunk_matrices: list[csr_matrix] = []

        for start in range(0, n_tets, chunk_size):
            end = min(start + chunk_size, n_tets)
            tc = tets[start:end]
            sc = sigmas[start:end]
            grads, vols = compute_tet_gradients_and_volumes(pts, tc)

            hm = heart_mask[start:end]
            cnt_h = int(np.count_nonzero(hm))
            if cnt_h > 0:
                heart_grads[heart_cursor : heart_cursor + cnt_h] = grads[hm]
                heart_vols[heart_cursor : heart_cursor + cnt_h] = vols[hm]
                heart_cursor += cnt_h

            # Local 4x4 stiffness entries: K^(e)_pq = sigma_e * V_e * (grad N_p . grad N_q)
            ke = np.einsum("epi,eqi->epq", grads, grads)
            ke *= (sc * vols)[:, None, None]

            rows = np.repeat(tc, 4, axis=1).ravel()
            cols = np.tile(tc, (1, 4)).ravel()
            vals = ke.ravel()

            k_chunk = coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
            chunk_matrices.append(k_chunk)

        # Pairwise tree reduction minimizes intermediate CSR reallocations
        while len(chunk_matrices) > 1:
            next_level: list[csr_matrix] = []
            for i in range(0, len(chunk_matrices), 2):
                if i + 1 < len(chunk_matrices):
                    next_level.append((chunk_matrices[i] + chunk_matrices[i + 1]).tocsr())
                else:
                    next_level.append(chunk_matrices[i])
            chunk_matrices = next_level

        K = chunk_matrices[0]

        # Symmetric Dirichlet pinning at ground_node: Psi[g] = 0
        diag_mask = np.ones(n_nodes, dtype=np.float64)
        diag_mask[self.ground_node] = 0.0
        D = diags(diag_mask, format="csr")
        pin = csr_matrix(
            ([1.0], ([self.ground_node], [self.ground_node])),
            shape=(n_nodes, n_nodes),
            dtype=np.float64,
        )
        K = (D @ K @ D + pin).tocsr()
        K.sum_duplicates()
        return K, heart_grads, heart_vols

    def solve_electrode(
        self,
        node_idx: int,
        rtol: Optional[float] = None,
    ) -> Tuple[np.ndarray, SolveInfo]:
        """Solve reciprocal potential field Psi_k for unit +1 A injected at skin node_idx."""
        node_idx = int(node_idx)
        tol = self.rtol if rtol is None else float(rtol)
        if rtol is None and node_idx in self._psi_cache:
            return self._psi_cache[node_idx], SolveInfo(
                node_idx=node_idx,
                solve_time_s=0.0,
                cg_iters=0,
                rel_residual=0.0,
                cached=True,
            )

        if node_idx == self.ground_node:
            psi = np.zeros(self.n_nodes, dtype=np.float64)
            self._psi_cache[node_idx] = psi
            return psi, SolveInfo(
                node_idx=node_idx,
                solve_time_s=0.0,
                cg_iters=0,
                rel_residual=0.0,
                cached=False,
            )

        rhs = np.zeros(self.n_nodes, dtype=np.float64)
        rhs[node_idx] = 1.0

        iters = 0

        def _count_iter(_xk: np.ndarray) -> None:
            nonlocal iters
            iters += 1

        t0 = time.perf_counter()
        psi, info_code = cg(
            self.K,
            rhs,
            rtol=tol,
            atol=0.0,
            maxiter=self.maxiter,
            M=self.M,
            callback=_count_iter,
        )
        solve_time_s = time.perf_counter() - t0
        if info_code != 0:
            raise RuntimeError(f"CG solver failed to converge for node {node_idx} (code={info_code})")

        rel_res = float(np.linalg.norm(self.K @ psi - rhs) / np.linalg.norm(rhs))
        self._psi_cache[node_idx] = psi

        return psi, SolveInfo(
            node_idx=node_idx,
            solve_time_s=solve_time_s,
            cg_iters=iters,
            rel_residual=rel_res,
            cached=False,
        )

    def compute_lead_field(
        self,
        node_a: int,
        node_b: int,
        tet_indices: Optional[np.ndarray] = None,
        rtol: Optional[float] = None,
    ) -> np.ndarray:
        """Compute 3D Lead Vectors L_ab(e) = +sum_p (Psi_a(n_p) - Psi_b(n_p)) grad N_p^(e).

        By default returns Lead Vectors across all active heart tetrahedra (N_heart, 3).
        """
        psi_a, _ = self.solve_electrode(node_a, rtol=rtol)
        psi_b, _ = self.solve_electrode(node_b, rtol=rtol)
        psi_diff = psi_a - psi_b

        if tet_indices is None:
            tets = self.mesh.tets[self.heart_tet_indices]
            grads = self.heart_gradients
        else:
            tet_indices = np.asarray(tet_indices, dtype=np.int32)
            tets = self.mesh.tets[tet_indices]
            grads, _ = compute_tet_gradients_and_volumes(self.mesh.points, tets)

        local_psi = psi_diff[tets]  # (m, 4)
        return np.einsum("ep,epi->ei", local_psi, grads)

    def solve_forward_dipoles(
        self,
        tet_indices: np.ndarray,
        dipole_moments: np.ndarray,
        rtol: Optional[float] = None,
    ) -> np.ndarray:
        """Solve the forward Poisson PDE for distributed dipole moments p_e inside tet_indices."""
        tet_indices = np.asarray(tet_indices, dtype=np.int32)
        dipole_moments = np.asarray(dipole_moments, dtype=np.float64)
        tets = self.mesh.tets[tet_indices]
        grads, _ = compute_tet_gradients_and_volumes(self.mesh.points, tets)

        # Weak-form dipole source per tet vertex: f_{e,p} = + grad N_p^(e) . p_e
        local_rhs = np.einsum("epi,ei->ep", grads, dipole_moments)
        rhs = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(rhs, tets.ravel(), local_rhs.ravel())
        rhs[self.ground_node] = 0.0

        tol = self.rtol if rtol is None else float(rtol)
        phi, info_code = cg(
            self.K,
            rhs,
            rtol=tol,
            atol=0.0,
            maxiter=self.maxiter,
            M=self.M,
        )
        if info_code != 0:
            raise RuntimeError(f"Forward dipole CG failed (code={info_code})")
        return phi

    def solve_forward_dipole(
        self,
        tet_idx: int,
        dipole_p: np.ndarray,
        rtol: Optional[float] = None,
    ) -> np.ndarray:
        """Directly solve the forward Poisson PDE for one dipole moment p inside tet_idx."""
        return self.solve_forward_dipoles(
            np.array([int(tet_idx)], dtype=np.int32),
            np.asarray(dipole_p, dtype=np.float64)[None, :],
            rtol=rtol,
        )
