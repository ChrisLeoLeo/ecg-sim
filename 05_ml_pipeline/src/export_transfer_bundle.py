"""Stage 0B: Export frozen ML clinical-to-strap transfer bundles for 05_ml_pipeline/.

Generates strictly separated files under ``05_ml_pipeline/transfer_bundles/<version>/``:
  1. ``{layout_id}__clean.npz`` + metadata + CSVs (``T_probes_ui_8`` at alpha=1e-2, ``T_probes_loro_8``,
     ``T_fem_8``, ``T_dipole_8``, ``T_probes_strap_to_8``, ``T_strap_to_8``, ``L_strap_vent``,
     ``L_8_vent``, ``L_strap_reg``, ``L_12_reg``, ``R_ref``, coordinates).
  2. ``{layout_id}__slips.npz`` + metadata (6 mechanical slip scenarios: +/-0.5 cm, +/-1.0 cm).
  3. ``external_cross_anatomy_stress.npz`` + metadata (strictly separated empirical Ridge
     operators fitted on KIT-20-PVC Fine-FEM [8 pacing sites] and Bratislava 2026 [13 humans
     pooled + 13 LOPO folds] for Stage 3 cross-anatomy domain-shift stress testing).
  4. ``bundle_manifest.json`` (SHA-256 checksums, shapes, and key metrics).

Run from repo root using the simulation environment (needs BodyParts3D + scipy/pyamg):
    python 05_ml_pipeline/src/export_transfer_bundle.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple
import zipfile

import numpy as np
from scipy.spatial import cKDTree
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_ROOT = REPO_ROOT / "04_simulation"
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from scripts.validate_tier3_external_bspm import (  # noqa: E402
    _baseline_correct,
    _build_idw_interp_matrix,
    _compute_thorax_frame,
    _eval_pred,
    _lopo_tune_and_fit_ridge,
    _map_coords_anatomical,
)
from src.cardiac_tmp_engine import (  # noqa: E402
    CardiacTMPEngine,
    STANDARD_9_ELECTRODE_TARGETS,
    build_standard_12lead_channel_matrix,
    get_or_compute_12lead_fields,
    partition_heart_wall,
)
from src.clinical_transfer import (  # noqa: E402
    HeartLeadOperator,
    evaluate_slip_variants,
    export_clean_transfer,
    export_slip_perturbations,
    fit_clinical_transfer_matrices,
    get_or_solve_skin_nodes,
    project_weights_across_pathology_bank,
)
from src.fem_leadfield import compute_tet_gradients_and_volumes  # noqa: E402
from src.mesh_loader import load_bodyparts3d_torso  # noqa: E402


DEFAULT_LAYOUT_IDS: Tuple[str, ...] = (
    "5pad_bipolar_tree_balanced",
    "5pad_bipolar_tree_compact_anterior",
    "4pad_bipolar_tree_balanced",
    "6pad_bipolar_tree_balanced",
    "baseline_subpec4_shared_ref",
)

SLIP_SPECS_6: Tuple[Tuple[str, str, float], ...] = (
    ("sup_0.5cm", "superior", 0.5),
    ("inf_0.5cm", "inferior", 0.5),
    ("sup_1.0cm", "superior", 1.0),
    ("inf_1.0cm", "inferior", 1.0),
    ("circ_left_1.0cm", "circumferential_left", 1.0),
    ("circ_right_1.0cm", "circumferential_right", 1.0),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_finalist_specs(opt_json_path: Path, layout_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    data = json.loads(opt_json_path.read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in data["finalists"]}
    selected: Dict[str, Dict[str, Any]] = {}
    for lid in layout_ids:
        if lid not in by_id:
            raise KeyError(f"Layout {lid!r} not found in {opt_json_path}")
        selected[lid] = by_id[lid]
    return selected


def _compute_bp3d_frame(mesh) -> Dict[str, Any]:
    htets = mesh.tets[np.flatnonzero(mesh.heart_tet_mask)]
    _, hvols = compute_tet_gradients_and_volumes(mesh.points, htets)
    hc = (
        mesh.points[htets[:, 0]]
        + mesh.points[htets[:, 1]]
        + mesh.points[htets[:, 2]]
        + mesh.points[htets[:, 3]]
    ) * 0.25
    heart_centroid = np.average(hc, axis=0, weights=hvols)
    return _compute_thorax_frame(mesh.points[mesh.skin_node_indices], heart_centroid)


def _fit_kit_sim_stress(
    kit_dir: Path,
    frame_bp3d: Dict[str, Any],
    layout_clean_info: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Fit empirical Kx8 Ridge transfer matrices on KIT-20-PVC Fine-FEM (8 pacing sites)."""
    clinical_zip = kit_dir / "KIT-20-PVC_Clinical_1906-10-30.zip"
    sim_zip = kit_dir / "KIT-20-PVC_Simulation-1906-10-30_EP_EndoEpi.zip"
    if not clinical_zip.exists() or not sim_zip.exists():
        return {}, {"available": False}

    pref = "KIT-20-PVC_Simulation-1906-10-30_EP_EndoEpi/"
    with zipfile.ZipFile(clinical_zip) as zc:
        tg_m = (
            np.asarray(
                sio.loadmat(io.BytesIO(zc.read("Meshes/torso_geom.mat")), simplify_cells=True)[
                    "torso_geom"
                ]["node"],
                dtype=np.float64,
            )
            * 1e-3
        )
        hg_m = (
            np.asarray(
                sio.loadmat(io.BytesIO(zc.read("Meshes/heart_geom.mat")), simplify_cells=True)[
                    "heart_geom"
                ]["node"],
                dtype=np.float64,
            )
            * 1e-3
        )
    frame_kit = _compute_thorax_frame(tg_m, hg_m.mean(axis=0))

    with zipfile.ZipFile(sim_zip) as zs:
        ep_sim_m = (
            np.loadtxt(io.StringIO(zs.read(pref + "Registration/electrode_positions.txt").decode("utf-8")))
            * 1e-3
        )
        names9 = ("RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6")
        targets9_0 = np.array([STANDARD_9_ELECTRODE_TARGETS[n] for n in names9], dtype=np.float64)
        q9 = _map_coords_anatomical(targets9_0, frame_bp3d, frame_kit)
        W9, _ = _build_idw_interp_matrix(q9, ep_sim_m)
        M_12 = build_standard_12lead_channel_matrix(names9)
        M_8 = M_12[[0, 1, 6, 7, 8, 9, 10, 11], :]

        sim_files = sorted(
            n
            for n in zs.namelist()
            if "/Simulation_Runs-BSPM/" in n and n.endswith(".mat") and "__MACOSX" not in n
        )

        W_straps: Dict[str, np.ndarray] = {}
        for lid, info in layout_clean_info.items():
            qs = _map_coords_anatomical(info["coords_m"], frame_bp3d, frame_kit)
            W_s, _ = _build_idw_interp_matrix(qs, ep_sim_m)
            W_straps[lid] = W_s

        runs: List[Dict[str, Any]] = []
        for fn in sim_files:
            site = fn.split("/")[-1].replace("Simulation_", "").replace(".mat", "")
            d = sio.loadmat(io.BytesIO(zs.read(fn)), struct_as_record=False, squeeze_me=True)
            k_obj = [kk for kk in d if not kk.startswith("__")][0]
            pv = _baseline_correct(np.asarray(d[k_obj].potvals, dtype=np.float64), edge_frac=0.05)
            E_8 = M_8 @ (W9 @ pv)
            strap_Y = {
                lid: layout_clean_info[lid]["R_ref"] @ (W_straps[lid] @ pv)
                for lid in layout_clean_info
            }
            runs.append({"site": site, "E_8": E_8, "strap_Y": strap_Y})

    payload: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {
        "available": True,
        "n_pacing_sites": len(runs),
        "sites": [r["site"] for r in runs],
        "layouts": {},
    }
    E_list = [r["E_8"] for r in runs]
    for lid, info in layout_clean_info.items():
        Y_list = [r["strap_Y"][lid] for r in runs]
        T_emp, alpha_emp = _lopo_tune_and_fit_ridge(E_list, Y_list)
        payload[f"kit_sim__{lid}__T_emp_8"] = T_emp

        T_pui = info["T_probes_ui_8"]
        rel_diff = float(
            np.linalg.norm(T_emp - T_pui) / max(float(np.linalg.norm(T_pui)), 1e-12)
        )
        pui_metrics = [_eval_pred(r["strap_Y"][lid], T_pui @ r["E_8"]) for r in runs]
        emp_metrics = [_eval_pred(r["strap_Y"][lid], T_emp @ r["E_8"]) for r in runs]
        meta["layouts"][lid] = {
            "selected_alpha": float(alpha_emp),
            "rel_matrix_diff_vs_T_probes_ui_8": round(rel_diff, 4),
            "zero_shot_T_probes_ui_mean_r": round(
                float(np.mean([m["pearson_r_global"] for m in pui_metrics])), 4
            ),
            "empirical_in_sample_mean_r": round(
                float(np.mean([m["pearson_r_global"] for m in emp_metrics])), 4
            ),
        }
    return payload, meta


def _fit_bratislava_stress(
    brat_dir: Path,
    frame_bp3d: Dict[str, Any],
    layout_clean_info: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Fit pooled and 13-fold LOPO empirical Kx8 Ridge transfer matrices on Bratislava 2026."""
    pairs = [
        ("Train", brat_dir / "AllTrainingSignals.zip", brat_dir / "TrainingGeometries.zip"),
        ("Test", brat_dir / "Bratislava-TestingData.zip", brat_dir / "Bratislava-TestingGeometries.zip"),
    ]
    if not all(sig.exists() and geo.exists() for _, sig, geo in pairs):
        return {}, {"available": False}

    prec_targets_0 = np.array(
        [STANDARD_9_ELECTRODE_TARGETS[nm] for nm in ("V1", "V2", "V3", "V4", "V5", "V6")],
        dtype=np.float64,
    )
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

                pv = _baseline_correct(np.asarray(ts["potvals"], dtype=np.float64), edge_frac=0.10)
                pv_car = pv - pv.mean(axis=0, keepdims=True)
                ev = _baseline_correct(np.asarray(ecg["potvals"], dtype=np.float64), edge_frac=0.10)
                lbl_idx = {str(lbl).strip(): i for i, lbl in enumerate(ecg["leadlabels"])}

                v16_q = _map_coords_anatomical(prec_targets_0, frame_bp3d, frame_p)
                W_v16, _ = _build_idw_interp_matrix(v16_q, vest_coords_m)
                V16 = W_v16 @ pv_car
                E_8 = np.vstack([ev[lbl_idx["I"]], ev[lbl_idx["II"]], V16])

                strap_Y = {}
                for lid, info in layout_clean_info.items():
                    q_strap = _map_coords_anatomical(info["coords_m"], frame_bp3d, frame_p)
                    W_st, _ = _build_idw_interp_matrix(q_strap, vest_coords_m)
                    strap_Y[lid] = info["R_ref"] @ (W_st @ pv)

                patients_raw.append({"pid": pid, "split": split_name, "E_8": E_8, "strap_Y": strap_Y})

    payload: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {
        "available": True,
        "n_patients": len(patients_raw),
        "patient_ids": [p["pid"] for p in patients_raw],
        "layouts": {},
    }
    E_list = [p["E_8"] for p in patients_raw]
    for lid, info in layout_clean_info.items():
        Y_list = [p["strap_Y"][lid] for p in patients_raw]
        T_pooled, alpha_pooled = _lopo_tune_and_fit_ridge(E_list, Y_list)

        lopo_mats: List[np.ndarray] = []
        lopo_alphas: List[float] = []
        lopo_eval_r: List[float] = []
        for idx_p in range(len(patients_raw)):
            T_fold, alpha_fold = _lopo_tune_and_fit_ridge(
                [e for i, e in enumerate(E_list) if i != idx_p],
                [y for i, y in enumerate(Y_list) if i != idx_p],
            )
            lopo_mats.append(T_fold)
            lopo_alphas.append(float(alpha_fold))
            m_fold = _eval_pred(Y_list[idx_p], T_fold @ E_list[idx_p])
            lopo_eval_r.append(float(m_fold["pearson_r_global"]))

        T_lopo_stack = np.stack(lopo_mats, axis=0)  # (13, K, 8)
        payload[f"bratislava__{lid}__T_emp_pooled_8"] = T_pooled
        payload[f"bratislava__{lid}__T_emp_lopo_8"] = T_lopo_stack

        T_pui = info["T_probes_ui_8"]
        rel_diff = float(
            np.linalg.norm(T_pooled - T_pui) / max(float(np.linalg.norm(T_pui)), 1e-12)
        )
        pui_metrics = [_eval_pred(y, T_pui @ e) for e, y in zip(E_list, Y_list)]
        meta["layouts"][lid] = {
            "pooled_alpha": float(alpha_pooled),
            "lopo_alphas": lopo_alphas,
            "rel_matrix_diff_vs_T_probes_ui_8": round(rel_diff, 4),
            "zero_shot_T_probes_ui_mean_r": round(
                float(np.mean([m["pearson_r_global"] for m in pui_metrics])), 4
            ),
            "lopo_empirical_fwd_mean_r": round(float(np.mean(lopo_eval_r)), 4),
        }
    return payload, meta


def build_transfer_bundle(
    output_dir: Path,
    layout_ids: Sequence[str] = DEFAULT_LAYOUT_IDS,
    rtol: float = 1e-9,
) -> Path:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    opt_json = SIM_ROOT / "tests" / "strap_layout_optimization" / "optimization_results.json"
    specs_by_id = _load_finalist_specs(opt_json, layout_ids)

    msh_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
    cache_12_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "virtual_12lead_cache.npz"
    cache_skin_path = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "skin_electrode_cache.npz"

    print(f"Loading BodyParts3D torso mesh from {msh_path}...")
    mesh = load_bodyparts3d_torso(msh_path)
    partitions = partition_heart_wall(mesh)
    operator = HeartLeadOperator(mesh, partitions)
    engine = CardiacTMPEngine(mesh, partitions)
    cache_12 = get_or_compute_12lead_fields(mesh, partitions, cache_12_path)
    frame_bp3d = _compute_bp3d_frame(mesh)

    M_12 = build_standard_12lead_channel_matrix(cache_12.electrode_names)
    psi_12_heart = M_12 @ cache_12.psi_electrodes_heart
    W_12, _ = operator.compute_weights(psi_12_heart)
    L_12_reg, L_12_vent, _ = operator.compute_lead_vectors(psi_12_heart)

    lead_weights: Dict[str, np.ndarray] = {"std12": W_12}
    reg_weights: Dict[str, np.ndarray] = {}
    layout_pre: Dict[str, Dict[str, Any]] = {}
    solver = None

    for lid in layout_ids:
        entry = specs_by_id[lid]
        e_names = tuple(str(n) for n in entry["electrode_names"])
        node_ids = np.array(entry["skin_node_ids"], dtype=np.int32)
        R_ref = np.array(entry["R_ref"], dtype=np.float64)
        ch_names = tuple(str(c) for c in entry["channel_names"])
        ref_mode = "bipolar" if entry["ref_mode"].startswith("bipolar") else str(entry["ref_mode"])

        psi_unip, solver = get_or_solve_skin_nodes(
            mesh, partitions, node_ids, cache_path=cache_skin_path, solver=solver, rtol=rtol
        )
        psi_chan = R_ref @ psi_unip
        W_strap, W_strap_reg = operator.compute_weights(psi_chan)
        L_strap_reg, L_strap_vent, L_strap_rms = operator.compute_lead_vectors(
            psi_chan, W_regional=W_strap_reg
        )

        lead_weights[lid] = W_strap
        reg_weights[lid] = W_strap_reg
        layout_pre[lid] = {
            "entry": entry,
            "electrode_names": e_names,
            "node_ids": node_ids,
            "coords_m": mesh.points[node_ids].copy(),
            "channel_names": ch_names,
            "referencing_mode": ref_mode,
            "R_ref": R_ref,
            "L_strap_reg": L_strap_reg,
            "L_strap_vent": L_strap_vent,
            "L_strap_reg_rms": L_strap_rms,
        }

    print("Simulating 13 train & held-out pathology beats for clean base fits...")
    _, bank_waves, bank_reg_waves = project_weights_across_pathology_bank(
        engine, lead_weights=lead_weights, regional_weights=reg_weights, fs=500.0, duration_s=1.0
    )

    manifest_layouts: Dict[str, Any] = {}
    layout_clean_info: Dict[str, Dict[str, Any]] = {}
    generated_files: List[Path] = []

    for lid in layout_ids:
        lp = layout_pre[lid]
        print(f"Fitting & exporting clean + 6 slip variants for {lid}...")
        clean_res = fit_clinical_transfer_matrices(
            layout_name=lid,
            referencing_mode=lp["referencing_mode"],
            electrode_names=lp["electrode_names"],
            electrode_node_ids=lp["node_ids"],
            electrode_coords_m=lp["coords_m"],
            channel_names=lp["channel_names"],
            referencing_matrix=lp["R_ref"],
            L_strap_reg=lp["L_strap_reg"],
            L_strap_vent=lp["L_strap_vent"],
            L_strap_reg_rms=lp["L_strap_reg_rms"],
            L_12_reg=L_12_reg,
            L_12_vent=L_12_vent,
            strap_waveforms_mv=bank_waves[lid],
            std12_waveforms_mv=bank_waves["std12"],
            strap_reg_waveforms_mv=bank_reg_waves[lid],
        )

        clean_paths = export_clean_transfer(
            clean_res,
            output_dir,
            prefix=f"{lid}__clean",
            extra_metadata={
                "bundle_version": output_dir.name,
                "solve_rtol": float(rtol),
                "n_pads": int(len(lp["node_ids"])),
                "n_channels": int(len(lp["channel_names"])),
                "ref_mode_source": lp["entry"]["ref_mode"],
                "ref_spec": lp["entry"]["ref_spec"],
            },
        )
        generated_files.extend(clean_paths.values())

        slip_variants, solver = evaluate_slip_variants(
            mesh=mesh,
            partitions=partitions,
            engine=engine,
            clean_result=clean_res,
            clean_waveforms_mv=bank_waves[lid],
            std12_waveforms_mv=bank_waves["std12"],
            L_12_reg=L_12_reg,
            L_12_vent=L_12_vent,
            slip_specs=SLIP_SPECS_6,
            cache_path=cache_skin_path,
            solver=solver,
            rtol=rtol,
            operator=operator,
        )
        slip_paths = export_slip_perturbations(
            slip_variants, output_dir, prefix=f"{lid}__slips"
        )
        generated_files.extend(slip_paths.values())

        layout_clean_info[lid] = {
            "coords_m": lp["coords_m"],
            "R_ref": lp["R_ref"],
            "T_probes_ui_8": clean_res.T_probes_ui_8,
            "T_fem_8": clean_res.T_fem_8,
        }
        manifest_layouts[lid] = {
            "n_pads": int(len(lp["node_ids"])),
            "n_channels": int(len(lp["channel_names"])),
            "channel_names": list(lp["channel_names"]),
            "kappa_3d": round(float(clean_res.orthogonality.kappa_3d), 4),
            "effective_rank": round(float(clean_res.orthogonality.effective_rank), 4),
            "heldout_probes_ui_r2": round(float(clean_res.heldout_probes_ui_r2), 4),
            "heldout_fem_r2": round(float(clean_res.heldout_forward_r2), 4),
            "heldout_inverse_r2": round(float(clean_res.heldout_inverse_r2), 4),
            "clean_npz": clean_paths["npz"].name,
            "clean_meta": clean_paths["json"].name,
            "slips_npz": slip_paths["npz"].name,
            "slips_meta": slip_paths["json"].name,
            "slip_scenarios": [v.scenario_name for v in slip_variants],
        }

    # Strictly separated external cross-anatomy empirical stress matrices
    print("Fitting external cross-anatomy empirical stress matrices (KIT Sim & Bratislava)...")
    kit_payload, kit_meta = _fit_kit_sim_stress(
        SIM_ROOT / "meshes" / "tier3_datasets" / "kit", frame_bp3d, layout_clean_info
    )
    brat_payload, brat_meta = _fit_bratislava_stress(
        SIM_ROOT / "meshes" / "tier3_datasets" / "bratislava_2026_challenge",
        frame_bp3d,
        layout_clean_info,
    )

    stress_npz = output_dir / "external_cross_anatomy_stress.npz"
    stress_meta_path = output_dir / "external_cross_anatomy_stress_metadata.json"
    stress_payload: Dict[str, np.ndarray] = {}
    stress_payload.update(kit_payload)
    stress_payload.update(brat_payload)
    np.savez(stress_npz, **stress_payload)
    stress_meta = {
        "is_external_empirical_stress": True,
        "purpose": "Stage 3 cross-anatomy domain-shift evaluation ONLY (strictly separate from clean physics).",
        "kit_sim": kit_meta,
        "bratislava_2026": brat_meta,
    }
    stress_meta_path.write_text(json.dumps(stress_meta, indent=2) + "\n", encoding="utf-8")
    generated_files.extend([stress_npz, stress_meta_path])

    manifest = {
        "bundle_version": output_dir.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "solve_rtol": float(rtol),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "layouts": manifest_layouts,
        "external_stress_npz": stress_npz.name,
        "external_stress_meta": stress_meta_path.name,
        "sha256": {
            p.name: _sha256_file(p)
            for p in sorted(set(generated_files), key=lambda x: x.name)
            if p.exists()
        },
    }
    manifest_path = output_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Bundle written to {output_dir} in {manifest['elapsed_s']:.2f} s.")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export ML clinical-to-strap transfer bundle.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "05_ml_pipeline" / "transfer_bundles" / "v1_subpec_z114",
        help="Destination bundle directory.",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=list(DEFAULT_LAYOUT_IDS),
        help="Layout IDs from optimization_results.json.",
    )
    parser.add_argument("--rtol", type=float, default=1e-9, help="FEM CG solve tolerance.")
    args = parser.parse_args()
    build_transfer_bundle(args.output_dir, layout_ids=args.layouts, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
