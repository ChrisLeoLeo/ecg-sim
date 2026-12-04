"""Step 3 verification: Clinical 12-lead <-> chest-strap transfer bridge, orthogonality, and slip separation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from src.asset_manager import ensure_bodyparts3d_mesh
from src.cardiac_tmp_engine import (
    CardiacTMPEngine,
    HEART_REGION_NAMES,
    STANDARD_12_LEAD_NAMES,
    assemble_nodal_lead_weights,
    build_standard_12lead_channel_matrix,
    get_or_compute_12lead_fields,
    partition_heart_wall,
)
from src.clinical_transfer import (
    ANATOMICAL_AXIS_LABELS,
    DEFAULT_HELDOUT_SPECS,
    DEFAULT_TRAIN_PATHOLOGIES,
    EXPAND_8_TO_12_MATRIX,
    INDEPENDENT_8_LEADS,
    build_referencing_matrix,
    compute_regional_lead_vectors,
    evaluate_slip_variants,
    expand_8_to_12_leads,
    export_clean_transfer,
    export_slip_perturbations,
    export_synthetic_stress_beats,
    find_slipped_skin_nodes,
    fit_clinical_transfer_matrices,
    get_or_solve_skin_nodes,
    project_weights_across_pathology_bank,
    rotate_dipole_transfer_matrix,
    select_8_from_12_leads,
    snap_points_to_skin_nodes,
)
from src.fem_leadfield import LeadFieldSolver
from src.mesh_loader import load_bodyparts3d_torso


MSH_PATH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
CACHE_12_PATH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "virtual_12lead_cache.npz"
CACHE_SKIN_PATH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "skin_electrode_cache.npz"
LOG_DIR = SIM_ROOT / "logs"
EXPORT_DIR = LOG_DIR / "step3_exports"


def test_algebraic_8_to_12_and_referencing_modes() -> None:
    """Verify exact 8<->12 conversion, explicit anatomical labels, referencing modes, and 3x3 tilt."""
    rng = np.random.default_rng(7)
    x8 = rng.normal(size=(8, 120))
    x12 = expand_8_to_12_leads(x8)
    assert x12.shape == (12, 120)
    np.testing.assert_allclose(select_8_from_12_leads(x12), x8, atol=1e-12)

    idx12 = {name: i for i, name in enumerate(STANDARD_12_LEAD_NAMES)}
    np.testing.assert_allclose(x12[idx12["III"]], x12[idx12["II"]] - x12[idx12["I"]], atol=1e-12)
    np.testing.assert_allclose(
        x12[idx12["aVR"]], -0.5 * (x12[idx12["I"]] + x12[idx12["II"]]), atol=1e-12
    )
    np.testing.assert_allclose(
        x12[idx12["aVL"]], x12[idx12["I"]] - 0.5 * x12[idx12["II"]], atol=1e-12
    )
    np.testing.assert_allclose(
        x12[idx12["aVF"]], x12[idx12["II"]] - 0.5 * x12[idx12["I"]], atol=1e-12
    )

    elec_names = ("E1", "E2", "E3", "E4")
    R_bip, ch_bip = build_referencing_matrix(elec_names, mode="bipolar")
    assert R_bip.shape == (3, 4)
    assert ch_bip == ("E1-E2", "E2-E3", "E3-E4")
    np.testing.assert_allclose(R_bip.sum(axis=1), 0.0, atol=1e-12)

    R_sh, ch_sh = build_referencing_matrix(elec_names, mode="shared_ref", ref_electrode="E1")
    assert R_sh.shape == (3, 4)
    assert ch_sh == ("E2-E1", "E3-E1", "E4-E1")
    np.testing.assert_allclose(R_sh.sum(axis=1), 0.0, atol=1e-12)

    R_avg, ch_avg = build_referencing_matrix(elec_names, mode="avg_ref")
    assert R_avg.shape == (4, 4)
    assert ch_avg == ("E1-AVG", "E2-AVG", "E3-AVG", "E4-AVG")
    np.testing.assert_allclose(R_avg.sum(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(R_avg.sum(axis=0), 0.0, atol=1e-12)

    assert ANATOMICAL_AXIS_LABELS == (
        "X (Left-Right)",
        "Y (Anterior-Posterior)",
        "Z (Superior-Inferior)",
    )

    L_s = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    L_8 = rng.normal(size=(8, 3))
    T0, R0 = rotate_dipole_transfer_matrix(L_s, L_8, 0.0, 0.0, 0.0)
    T1, R1 = rotate_dipole_transfer_matrix(L_s, L_8, 8.0, -5.0, 12.0)
    np.testing.assert_allclose(R0, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R1 @ R1.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R1), 1.0, atol=1e-12)
    assert not np.allclose(T0, T1)


def _plot_step3_comparison(
    out_png: Path,
    t: np.ndarray,
    res_a,
    res_b,
    ho_beats_a: dict,
    ho_beats_b: dict,
    std12_beats: dict,
    slip_variants: list,
) -> None:
    """Create a 4-panel visual diagnostic comparing Layout A vs Layout B, transfer, heatmap, and slips."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    fig.suptitle(
        "Step 3 Clinical Bridge: Flat Horizontal (Layout A) vs Staggered 5 cm 3D Strap (Layout B)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: 3D Anatomical Axis Coverage & Orthogonality Comparison
    ax = axes[0, 0]
    x_idx = np.arange(len(ANATOMICAL_AXIS_LABELS))
    width = 0.34
    shares_a = [100.0 * res_a.orthogonality.axis_energy_share[lbl] for lbl in ANATOMICAL_AXIS_LABELS]
    shares_b = [100.0 * res_b.orthogonality.axis_energy_share[lbl] for lbl in ANATOMICAL_AXIS_LABELS]
    ax.bar(
        x_idx - width / 2,
        shares_a,
        width,
        label=f"Layout A Flat (kappa_3D={res_a.orthogonality.kappa_3d:.1f}, rank={res_a.orthogonality.effective_rank:.2f})",
        color="#d95f02",
        alpha=0.88,
    )
    ax.bar(
        x_idx + width / 2,
        shares_b,
        width,
        label=f"Layout B Staggered 5cm (kappa_3D={res_b.orthogonality.kappa_3d:.1f}, rank={res_b.orthogonality.effective_rank:.2f})",
        color="#1b9e77",
        alpha=0.88,
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(ANATOMICAL_AXIS_LABELS, fontsize=9)
    ax.set_ylabel("Lead-Field Energy Share (%)")
    ax.set_title("1. Anatomical Axis Coverage & 3D Conditioning")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 2: Held-out Forward Transfer Overlay (T_fem_8 @ 8-lead vs Ground-Truth FEM) on Layout B
    ax = axes[0, 1]
    ho_key = "ischemia_posterior"
    y_true = ho_beats_b[ho_key]
    x8_ho = select_8_from_12_leads(std12_beats[ho_key])
    y_fem = res_b.T_fem_8 @ x8_ho
    y_dip = res_b.T_dipole_8 @ x8_ho
    offsets = np.arange(len(res_b.channel_names))[::-1] * 3.0
    for c_i, ch_name in enumerate(res_b.channel_names):
        off = offsets[c_i]
        ax.plot(t * 1e3, y_true[c_i] + off, "k-", lw=1.8, label="Ground-Truth Strap FEM" if c_i == 0 else None)
        ax.plot(t * 1e3, y_fem[c_i] + off, "--", color="#1b9e77", lw=1.5, label=f"T_fem_8 (R2={res_b.per_pathology_heldout_r2[ho_key]:.3f})" if c_i == 0 else None)
        ax.plot(t * 1e3, y_dip[c_i] + off, ":", color="#7570b3", lw=1.4, label="T_dipole_8 (far-field)" if c_i == 0 else None)
        ax.text(-15, off + 0.25, ch_name, fontsize=8, fontweight="bold", ha="right")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Channel Potential + Offset (mV)")
    ax.set_title(f"2. Layout B Held-Out Generalization ({ho_key})")
    ax.set_xlim(-90, 950)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 3: Regional Geometric Sensitivity Heatmap for Layout B (% across 10 HeartWall regions)
    ax = axes[1, 0]
    im = ax.imshow(res_b.S_geo_pct, aspect="auto", cmap="YlOrRd", vmin=0.0)
    ax.set_yticks(np.arange(len(res_b.channel_names)))
    ax.set_yticklabels(res_b.channel_names, fontsize=9)
    ax.set_xticks(np.arange(len(HEART_REGION_NAMES)))
    ax.set_xticklabels(HEART_REGION_NAMES, rotation=32, ha="right", fontsize=8)
    for r in range(res_b.S_geo_pct.shape[0]):
        for c in range(res_b.S_geo_pct.shape[1]):
            val = res_b.S_geo_pct[r, c]
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center", fontsize=7, color="black" if val < 15 else "white")
    fig.colorbar(im, ax=ax, label="Sensitivity Share (%)")
    ax.set_title("3. Layout B Regional Proximity Sensitivity S_geo")

    # Panel 4: Held-Out Forward/Inverse R2 & Mechanical Slip Degradation Summary
    ax = axes[1, 1]
    labels = [
        f"A Inv\n(Strap->8)",
        f"B Inv\n(Strap->8)",
        f"B Fwd\n(Dipole)",
        f"B Fwd\n(FEM Clean)",
    ] + [f"Slip:\n{v.scenario_name}" for v in slip_variants]
    vals = [
        res_a.heldout_inverse_r2,
        res_b.heldout_inverse_r2,
        res_b.heldout_dipole_r2,
        res_b.heldout_forward_r2,
    ] + [v.heldout_forward_r2 for v in slip_variants]
    colors = ["#d95f02", "#1b9e77", "#7570b3", "#2b8cbe"] + ["#66a61e"] * len(slip_variants)
    bars = ax.bar(np.arange(len(labels)), vals, color=colors, alpha=0.88)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Held-Out R2 Score")
    ax.set_title("4. 12-Lead Reconstruction & Clean vs Slip Transfer Stability")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def test_step3_clinical_transfer_bridge_and_exports() -> None:
    """End-to-end Tier 3 bridge test: Layout A vs B, ischemia_severity, slip variants, separate exports."""
    try:
        ensure_bodyparts3d_mesh(MSH_PATH)
    except (FileNotFoundError, OSError, ValueError, urllib.error.URLError) as exc:
        pytest.skip(f"Torso mesh unavailable at {MSH_PATH}: {exc}")

    t_start = time.perf_counter()
    mesh = load_bodyparts3d_torso(MSH_PATH)
    partitions = partition_heart_wall(mesh)
    cache_12 = get_or_compute_12lead_fields(mesh, partitions, CACHE_12_PATH)
    M_12 = build_standard_12lead_channel_matrix(cache_12.electrode_names)
    psi_12_heart = M_12 @ cache_12.psi_electrodes_heart
    W_12, _ = assemble_nodal_lead_weights(mesh, partitions, psi_12_heart)
    L_12_reg, L_12_vent, _ = compute_regional_lead_vectors(mesh, partitions, psi_12_heart)

    engine = CardiacTMPEngine(mesh, partitions)

    # 1. Verify ischemia_severity scalar explicitly (0.25 vs 1.0 vs normal around ST segment t=0.38s)
    t_sev, ecg_norm, _ = engine.simulate_ecg(W_12, pathology="normal", fs=500.0, duration_s=1.0)
    _, ecg_full, _ = engine.simulate_ecg(
        W_12, pathology="ischemia_anterior", fs=500.0, duration_s=1.0, ischemia_severity=1.0
    )
    _, ecg_mild, _ = engine.simulate_ecg(
        W_12, pathology="ischemia_anterior", fs=500.0, duration_s=1.0, ischemia_severity=0.25
    )
    st_idx = int(np.argmin(np.abs(t_sev - 0.38)))
    v3_idx = STANDARD_12_LEAD_NAMES.index("V3")
    st_full = float(abs(ecg_full[v3_idx, st_idx] - ecg_norm[v3_idx, st_idx]))
    st_mild = float(abs(ecg_mild[v3_idx, st_idx] - ecg_norm[v3_idx, st_idx]))
    sev_ratio = st_mild / max(st_full, 1e-9)
    assert st_full > 0.35, f"Expected pronounced default STEMI ST shift in V3, got {st_full:.3f} mV"
    assert 0.15 < sev_ratio < 0.40, f"Expected ~0.25 ST shift scaling ratio, got {sev_ratio:.3f}"

    # 2. Define Layout A (Flat Horizontal z=1.195m) vs Layout B (Staggered 5cm z=1.170..1.225m)
    elec_names = ("E1", "E2", "E3", "E4")
    targets_a = np.array(
        [
            [-0.060, -0.215, 1.195],  # E1 Right-sternal ref
            [ 0.015, -0.223, 1.195],  # E2 Mid-sternum
            [ 0.085, -0.215, 1.195],  # E3 Apex
            [ 0.165, -0.145, 1.195],  # E4 Left-lateral
        ],
        dtype=np.float64,
    )
    targets_b = np.array(
        [
            [-0.060, -0.215, 1.220],  # E1 Upper right-sternal ref (+2.5 cm)
            [ 0.015, -0.223, 1.170],  # E2 Lower mid-sternum (-2.5 cm)
            [ 0.085, -0.215, 1.225],  # E3 Upper apex (+3.0 cm)
            [ 0.165, -0.145, 1.170],  # E4 Lower left-lateral (-2.5 cm)
        ],
        dtype=np.float64,
    )
    nodes_a, _ = snap_points_to_skin_nodes(mesh, targets_a)
    nodes_b, _ = snap_points_to_skin_nodes(mesh, targets_b)

    R_shared, ch_names = build_referencing_matrix(elec_names, mode="shared_ref", ref_electrode="E1")

    psi_all, solver = get_or_solve_skin_nodes(
        mesh,
        partitions,
        list(nodes_a) + list(nodes_b),
        cache_path=CACHE_SKIN_PATH,
        rtol=1e-9,
    )
    psi_a_chan = R_shared @ psi_all[:4]
    psi_b_chan = R_shared @ psi_all[4:]

    W_a, W_a_reg = assemble_nodal_lead_weights(mesh, partitions, psi_a_chan)
    W_b, W_b_reg = assemble_nodal_lead_weights(mesh, partitions, psi_b_chan)
    L_a_reg, L_a_vent, L_a_rms = compute_regional_lead_vectors(mesh, partitions, psi_a_chan)
    L_b_reg, L_b_vent, L_b_rms = compute_regional_lead_vectors(mesh, partitions, psi_b_chan)

    t, all_waves, all_reg_waves = project_weights_across_pathology_bank(
        engine,
        lead_weights={"std12": W_12, "layout_a": W_a, "layout_b": W_b},
        regional_weights={"layout_a": W_a_reg, "layout_b": W_b_reg},
        fs=500.0,
        duration_s=1.0,
    )

    res_a = fit_clinical_transfer_matrices(
        layout_name="layout_a_flat_horizontal",
        referencing_mode="shared_ref",
        electrode_names=elec_names,
        electrode_node_ids=nodes_a,
        electrode_coords_m=mesh.points[nodes_a],
        channel_names=ch_names,
        referencing_matrix=R_shared,
        L_strap_reg=L_a_reg,
        L_strap_vent=L_a_vent,
        L_strap_reg_rms=L_a_rms,
        L_12_reg=L_12_reg,
        L_12_vent=L_12_vent,
        strap_waveforms_mv=all_waves["layout_a"],
        std12_waveforms_mv=all_waves["std12"],
        strap_reg_waveforms_mv=all_reg_waves["layout_a"],
    )
    res_b = fit_clinical_transfer_matrices(
        layout_name="layout_b_staggered_5cm",
        referencing_mode="shared_ref",
        electrode_names=elec_names,
        electrode_node_ids=nodes_b,
        electrode_coords_m=mesh.points[nodes_b],
        channel_names=ch_names,
        referencing_matrix=R_shared,
        L_strap_reg=L_b_reg,
        L_strap_vent=L_b_vent,
        L_strap_reg_rms=L_b_rms,
        L_12_reg=L_12_reg,
        L_12_vent=L_12_vent,
        strap_waveforms_mv=all_waves["layout_b"],
        std12_waveforms_mv=all_waves["std12"],
        strap_reg_waveforms_mv=all_reg_waves["layout_b"],
    )

    # 3. Verify Layout B strictly beats Layout A on Z (Superior-Inferior) & 3D orthogonality & inverse synthesis
    z_lbl = ANATOMICAL_AXIS_LABELS[2]
    assert res_b.orthogonality.axis_energy_share[z_lbl] > res_a.orthogonality.axis_energy_share[z_lbl]
    assert res_b.orthogonality.axis_l2_norm[z_lbl] > res_a.orthogonality.axis_l2_norm[z_lbl]
    assert res_b.orthogonality.kappa_3d < res_a.orthogonality.kappa_3d
    assert res_b.orthogonality.effective_rank > res_a.orthogonality.effective_rank
    assert res_b.heldout_inverse_r2 > res_a.heldout_inverse_r2

    # 4. Verify near-field multi-region T_fem_8 held-out generalization & outperformance vs T_dipole_8
    assert res_b.heldout_forward_r2 > 0.90, f"Expected heldout R2 > 0.90, got {res_b.heldout_forward_r2:.4f}"
    assert res_b.heldout_forward_r2 > res_b.heldout_dipole_r2
    assert res_b.heldout_forward_nrmse < res_b.heldout_dipole_nrmse
    for k_ho, r2_val in res_b.per_pathology_heldout_r2.items():
        assert r2_val > 0.85, f"Held-out pathology {k_ho} forward R2 too low: {r2_val:.4f}"

    # Verify algebraic 12-lead consistency: T_fem_12 @ M_8_to_12 == T_fem_8 & T_probes_ui_8
    np.testing.assert_allclose(res_b.T_fem_12 @ EXPAND_8_TO_12_MATRIX, res_b.T_fem_8, atol=1e-12)
    assert res_b.T_probes_ui_8.shape == (3, 8)
    assert res_b.T_probes_loro_8.shape == (3, 8)
    assert res_b.T_probes_strap_to_8.shape == (8, 3)
    np.testing.assert_allclose(
        res_b.T_probes_ui_12 @ EXPAND_8_TO_12_MATRIX, res_b.T_probes_ui_8, atol=1e-12
    )
    assert res_b.heldout_probes_ui_r2 > 0.85, (
        f"Expected T_probes_ui_8 heldout R2 > 0.85, got {res_b.heldout_probes_ui_r2:.4f}"
    )

    # 5. Verify regional sensitivity & attribution sum to 100% and anterior dominance
    np.testing.assert_allclose(res_b.S_geo_pct.sum(axis=1), 100.0, atol=1e-9)
    np.testing.assert_allclose(res_b.A_energy_pct.sum(axis=1), 100.0, atol=1e-9)
    reg_idx = {name: i for i, name in enumerate(HEART_REGION_NAMES)}
    ant_mean_sens = float(
        res_b.S_geo_pct[:, [reg_idx["LV_Anterior"], reg_idx["LV_Apex"], reg_idx["RV_FreeWall"]]].mean()
    )
    ra_sens = float(res_b.S_geo_pct[:, reg_idx["RA"]].mean())
    assert ant_mean_sens > ra_sens

    # Verify alternate referencing matrix construction on same pad set (bipolar vs avg_ref)
    R_bip, _ = build_referencing_matrix(elec_names, mode="bipolar")
    W_b_unip, _ = assemble_nodal_lead_weights(mesh, partitions, psi_all[4:])
    np.testing.assert_allclose(R_shared @ W_b_unip, W_b, atol=1e-11)
    assert (R_bip @ W_b_unip).shape == (3, W_b.shape[1])

    # 6. Small slip perturbations on Layout B (strictly separated export!)
    slip_specs = (
        ("sup_0.5cm", "superior", 0.5),
        ("inf_0.5cm", "inferior", 0.5),
        ("sup_1.0cm", "superior", 1.0),
        ("circ_left_1.0cm", "circumferential_left", 1.0),
    )
    slip_variants, solver = evaluate_slip_variants(
        mesh=mesh,
        partitions=partitions,
        engine=engine,
        clean_result=res_b,
        clean_waveforms_mv=all_waves["layout_b"],
        std12_waveforms_mv=all_waves["std12"],
        L_12_reg=L_12_reg,
        L_12_vent=L_12_vent,
        slip_specs=slip_specs,
        cache_path=CACHE_SKIN_PATH,
        solver=solver,
        rtol=1e-9,
    )
    assert len(slip_variants) == 4
    for var in slip_variants:
        assert not np.array_equal(var.electrode_node_ids, res_b.electrode_node_ids)
        assert 0.25 <= var.actual_mean_shift_cm <= 1.8
        assert var.heldout_forward_r2 > 0.88
        assert var.waveform_corr_vs_clean > 0.85

    # 7. Export strictly separated clean, slip, and synthetic stress-beat bundles
    clean_files = export_clean_transfer(res_b, EXPORT_DIR, prefix="clean_transfer_base")
    slip_files = export_slip_perturbations(slip_variants, EXPORT_DIR, prefix="slip_transfer_variants")
    stress_keys = ("ischemia_posterior", "pvc_lv_inferior", "long_qt", "afib", "ischemia_anterior@0.25")
    stress_path = export_synthetic_stress_beats(
        EXPORT_DIR / "synthetic_stress_beats.npz",
        t=t,
        pathology_beats_strap_mv={k: all_waves["layout_b"][k] for k in stress_keys},
        pathology_beats_12_mv={k: all_waves["std12"][k] for k in stress_keys},
        channel_names=res_b.channel_names,
        ischemia_severity=0.25,
    )

    clean_meta = json.loads(clean_files["json"].read_text(encoding="utf-8"))
    slip_meta = json.loads(slip_files["json"].read_text(encoding="utf-8"))
    assert clean_meta["is_perturbed"] is False
    assert slip_meta["is_perturbed"] is True
    with np.load(clean_files["npz"], allow_pickle=False) as clean_npz:
        assert all("slip" not in k for k in clean_npz.files)
        for req_key in ("T_probes_ui_8", "T_probes_loro_8", "T_probes_strap_to_8", "L_12_reg"):
            assert req_key in clean_npz.files
    assert clean_files["csv_probes_ui_8"].exists()
    assert clean_files["csv_probes_loro_8"].exists()
    with np.load(slip_files["npz"], allow_pickle=False) as slip_npz:
        assert any("sup_0.5cm" in k for k in slip_npz.files)
        assert "sup_0.5cm__T_probes_ui_8" in slip_npz.files
    assert stress_path.exists()

    # 8. Visual comparison plot + detailed text report
    png_path = LOG_DIR / "step3_strap_transfer_comparison.png"
    _plot_step3_comparison(
        png_path,
        t=t,
        res_a=res_a,
        res_b=res_b,
        ho_beats_a=all_waves["layout_a"],
        ho_beats_b=all_waves["layout_b"],
        std12_beats=all_waves["std12"],
        slip_variants=slip_variants,
    )
    assert png_path.exists() and png_path.stat().st_size > 20_000

    elapsed = time.perf_counter() - t_start
    report_lines = [
        "=== Step 3 Clinical Transfer & 3D Orthogonality Report ===",
        f"Total runtime: {elapsed:.2f} s",
        f"Ischemia severity check (V3 ST shift at 0.25s): full={st_full:.3f} mV, mild(0.25)={st_mild:.3f} mV, ratio={sev_ratio:.3f}",
        "",
        f"Layout A ({res_a.layout_name}): kappa_3D={res_a.orthogonality.kappa_3d:.2f}, kappa_2D={res_a.orthogonality.kappa_2d:.2f}, eff_rank={res_a.orthogonality.effective_rank:.3f}",
        "  Axis energy shares: " + ", ".join(f"{k}={100*v:.1f}%" for k, v in res_a.orthogonality.axis_energy_share.items()),
        f"  Fwd held-out R2={res_a.heldout_forward_r2:.4f} (NRMSE={res_a.heldout_forward_nrmse:.4f}), Inv Strap->8 R2={res_a.heldout_inverse_r2:.4f}",
        "",
        f"Layout B ({res_b.layout_name}): kappa_3D={res_b.orthogonality.kappa_3d:.2f}, kappa_2D={res_b.orthogonality.kappa_2d:.2f}, eff_rank={res_b.orthogonality.effective_rank:.3f}",
        "  Axis energy shares: " + ", ".join(f"{k}={100*v:.1f}%" for k, v in res_b.orthogonality.axis_energy_share.items()),
        f"  Fwd held-out T_fem_8 R2={res_b.heldout_forward_r2:.4f} (NRMSE={res_b.heldout_forward_nrmse:.4f}, alpha={res_b.selected_ridge_alpha})",
        f"  Fwd held-out T_dipole_8 R2={res_b.heldout_dipole_r2:.4f} (NRMSE={res_b.heldout_dipole_nrmse:.4f})",
        f"  Inv Strap->8 held-out R2={res_b.heldout_inverse_r2:.4f} (NRMSE={res_b.heldout_inverse_nrmse:.4f}, alpha={res_b.selected_inv_ridge_alpha})",
        "  Per held-out pathology R2 (T_fem_8): " + ", ".join(f"{k}={v:.4f}" for k, v in res_b.per_pathology_heldout_r2.items()),
        "",
        "Slip Perturbations (Layout B):",
    ]
    for var in slip_variants:
        report_lines.append(
            f"  - {var.scenario_name}: req={var.requested_shift_cm:.1f} cm, actual_mean={var.actual_mean_shift_cm:.2f} cm, "
            f"heldout_R2={var.heldout_forward_r2:.4f}, corr_vs_clean={var.waveform_corr_vs_clean:.4f}, nrmse_vs_clean={var.waveform_nrmse_vs_clean:.4f}"
        )
    report_path = LOG_DIR / "step3_transfer_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report_lines))
