"""Step 4 verification: HeartLeadOperator, rtol-aware caching, session, and native PyVista/Qt UI."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time
import urllib.error

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
import pytest

SIM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SIM_ROOT.parent
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from scripts.precache_belt import main as precache_main, select_belt_skin_nodes
from src.asset_manager import ensure_bodyparts3d_mesh
from src.cardiac_tmp_engine import (
    HEART_REGION_NAMES,
    assemble_nodal_lead_weights,
    partition_heart_wall,
)
from src.clinical_transfer import (
    ANATOMICAL_AXIS_LABELS,
    HeartLeadOperator,
    compute_regional_lead_vectors,
    get_or_solve_skin_nodes,
    read_cached_skin_rtols,
    snap_points_to_skin_nodes,
)
from src.desktop_app import DEFAULT_STRAP_WIDTH_CM, DEFAULT_Z_CENTER_CM, ECGStrapDesktopApp
from src.desktop_session import (
    SimulationSession,
    build_export_folder_name,
    build_heart_surface_polydata,
    build_strap_band_polydata,
    build_torso_skin_polydata,
    check_electrodes_inside_band,
    load_exported_layout_metadata,
)
from src.fem_leadfield import LeadFieldSolver
from src.mesh_loader import generate_sphere_mesh, load_bodyparts3d_torso


MSH_PATH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
CACHE_SKIN_PATH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "skin_electrode_cache.npz"
PREVIEW_PNG = SIM_ROOT / "logs" / "step4_desktop_app_preview.png"


def test_rtol_aware_skin_cache_and_upgrade(tmp_path: Path) -> None:
    """Verify skin_rtols cache hits at loose rtol and automatic re-solve upgrade at tighter rtol."""
    mesh = generate_sphere_mesh(radius=0.12, n_shells=5, outer_points=300)
    # Build minimal synthetic HeartPartitions over the central heart nodes of the sphere
    htets = np.flatnonzero(mesh.heart_tet_mask).astype(np.int32)
    hnodes, inv = np.unique(mesh.tets[htets].ravel(), return_inverse=True)
    local_tets = inv.reshape(-1, 4).astype(np.int32)
    n_hn = len(hnodes)
    n_ht = len(htets)

    from src.cardiac_tmp_engine import HeartPartitions

    part = HeartPartitions(
        heart_node_ids=hnodes.astype(np.int32),
        heart_tet_ids=htets,
        local_tets=local_tets,
        node_region_ids=np.full(n_hn, 5, dtype=np.int32),
        tet_region_ids=np.full(n_ht, 5, dtype=np.int32),
        node_transmural=np.zeros(n_hn, dtype=np.float64),
        is_atrial_node=np.zeros(n_hn, dtype=bool),
        is_ventricular_node=np.ones(n_hn, dtype=bool),
        apex_pos=mesh.points[hnodes].mean(axis=0),
        base_pos=mesh.points[hnodes].mean(axis=0) + np.array([0.0, 0.0, 0.02]),
        sa_node_pos=mesh.points[hnodes].mean(axis=0),
        la_center_pos=mesh.points[hnodes].mean(axis=0),
    )

    class _CountingSolver(LeadFieldSolver):
        def __init__(self, m):
            super().__init__(m, rtol=1e-6)
            self.solve_calls: list[tuple[int, float]] = []

        def solve_electrode(self, node_idx: int, rtol: float | None = None):
            tol = self.rtol if rtol is None else float(rtol)
            self.solve_calls.append((int(node_idx), tol))
            return super().solve_electrode(node_idx, rtol=tol)

    cache_file = tmp_path / "sphere_skin_cache.npz"
    nid = int(mesh.skin_node_indices[0])
    solver = _CountingSolver(mesh)

    psi_lo, _ = get_or_solve_skin_nodes(
        mesh, part, [nid], cache_path=cache_file, solver=solver, rtol=1e-5
    )
    assert len(solver.solve_calls) == 1
    assert np.isclose(read_cached_skin_rtols(cache_file, part)[nid], 1e-5)

    # Re-requesting at same or looser rtol must hit cache without solving
    psi_hit, _ = get_or_solve_skin_nodes(
        mesh, part, [nid], cache_path=cache_file, solver=solver, rtol=1e-5
    )
    assert len(solver.solve_calls) == 1
    np.testing.assert_allclose(psi_hit, psi_lo, atol=1e-14)

    # Tightening rtol to 1e-10 must automatically trigger upgrade solve & overwrite cache cleanly
    psi_hi, _ = get_or_solve_skin_nodes(
        mesh, part, [nid], cache_path=cache_file, solver=solver, rtol=1e-10
    )
    assert len(solver.solve_calls) == 2
    assert solver.solve_calls[1] == (nid, 1e-10)
    assert np.isclose(read_cached_skin_rtols(cache_file, part)[nid], 1e-10)
    assert psi_hi.shape == psi_lo.shape


def _require_bodyparts3d_or_skip() -> None:
    try:
        ensure_bodyparts3d_mesh(MSH_PATH)
    except (FileNotFoundError, OSError, ValueError, urllib.error.URLError) as exc:
        pytest.skip(f"Torso mesh unavailable at {MSH_PATH}: {exc}")


def test_heart_lead_operator_exact_equivalence_and_geometry() -> None:
    """Verify HeartLeadOperator matches chunked assemblers to <1e-11 and test PyVista builders."""
    _require_bodyparts3d_or_skip()

    mesh = load_bodyparts3d_torso(MSH_PATH)
    partitions = partition_heart_wall(mesh)

    t0 = time.perf_counter()
    op = HeartLeadOperator(mesh, partitions)
    op_build_s = time.perf_counter() - t0

    # Cached Layout B coordinates
    targets_b = np.array(
        [
            [-0.060, -0.215, 1.220],
            [ 0.015, -0.223, 1.170],
            [ 0.085, -0.215, 1.225],
            [ 0.165, -0.145, 1.170],
        ],
        dtype=np.float64,
    )
    node_ids, _ = snap_points_to_skin_nodes(mesh, targets_b)
    psi_unip, _ = get_or_solve_skin_nodes(
        mesh, partitions, node_ids, cache_path=CACHE_SKIN_PATH, rtol=1e-9
    )
    psi_chan = psi_unip[1:] - psi_unip[0:1]

    t1 = time.perf_counter()
    W_op, W_reg_op = op.compute_weights(psi_chan)
    L_reg_op, L_vent_op, L_rms_op = op.compute_lead_vectors(psi_chan, W_reg_op)
    op_eval_s = time.perf_counter() - t1

    W_ref, W_reg_ref = assemble_nodal_lead_weights(mesh, partitions, psi_chan)
    L_reg_ref, L_vent_ref, L_rms_ref = compute_regional_lead_vectors(mesh, partitions, psi_chan)

    np.testing.assert_allclose(W_op, W_ref, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(W_reg_op, W_reg_ref, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(L_reg_op, L_reg_ref, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(L_vent_op, L_vent_ref, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(L_rms_op, L_rms_ref, atol=1e-10, rtol=1e-10)
    assert op_eval_s < 1.5, f"Expected sub-second operator evaluation, took {op_eval_s:.2f} s"
    print(f"\n[Step 4] HeartLeadOperator build={op_build_s:.2f} s, 3-ch eval={op_eval_s:.3f} s")

    # PyVista PolyData geometry & adjustable strap-band checks
    skin_pd = build_torso_skin_polydata(mesh)
    heart_pd = build_heart_surface_polydata(mesh, partitions)
    assert skin_pd.n_cells > 30_000 and "Normals" in skin_pd.point_data and "z_m" in skin_pd.point_data
    assert heart_pd.n_cells > 50_000 and "region_id" in heart_pd.point_data
    assert len(np.unique(heart_pd.point_data["region_id"])) == len(HEART_REGION_NAMES)

    band_pd = build_strap_band_polydata(skin_pd, z_center_m=1.195, width_cm=7.0)
    assert band_pd.n_cells > 500
    assert float(band_pd.points[:, 2].min()) >= 1.160 - 0.015
    assert float(band_pd.points[:, 2].max()) <= 1.230 + 0.015

    mask = check_electrodes_inside_band(
        np.array([[0.0, -0.22, 1.195], [0.0, -0.22, 1.225], [0.0, -0.22, 1.320]]),
        z_center_m=1.195,
        width_cm=7.0,
    )
    assert mask.tolist() == [True, True, False]


def test_simulation_session_live_and_full_export(tmp_path: Path) -> None:
    """Verify sub-pectoral preset, active pad toggles, fast noise path, precache, and exports."""
    _require_bodyparts3d_or_skip()

    # Verify Windows console-less launcher & offline belt precache script
    bat_path = REPO_ROOT / "Launch_ECG_Studio.bat"
    assert bat_path.exists()
    bat_text = bat_path.read_text(encoding="utf-8")
    assert "pythonw.exe" in bat_text and "-m src.desktop_app" in bat_text

    assert precache_main(["--dry-run"]) == 0
    assert precache_main(["--z-center", "114.0", "--width", "6.0", "--dry-run"]) == 0

    session = SimulationSession()
    sub_pads = session.get_preset_placements("subpectoral")
    assert len(sub_pads) == 5
    mean_sub_z_cm = float(np.mean([p.coord_m[2] for p in sub_pads]) * 100.0)
    assert 111.0 <= mean_sub_z_cm <= 117.0
    session.ensure_nodes_solved([p.node_id for p in sub_pads], rtol=1e-6)
    assert session.uncached_node_ids([p.node_id for p in sub_pads], rtol=1e-6) == []

    belt_nodes = select_belt_skin_nodes(
        session.mesh, z_center_cm=114.0, width_cm=6.0, spacing_cm=3.0, anterior_only=True
    )
    assert len(belt_nodes) > 10
    z_belt_cm = session.mesh.points[belt_nodes, 2] * 100.0
    assert float(z_belt_cm.min()) >= 110.9 and float(z_belt_cm.max()) <= 117.1

    pads_4 = session.get_preset_placements("opt_4pad_shared")
    assert len(pads_4) == 4
    session.ensure_nodes_solved([p.node_id for p in pads_4], rtol=1e-6)
    assert session.uncached_node_ids([p.node_id for p in pads_4], rtol=1e-6) == []
    assert all(
        check_electrodes_inside_band(
            np.vstack([p.coord_m for p in pads_4]), 1.140, 6.0
        )
    )

    # 1. All 3 referencing modes + active/inactive pad toggling
    for mode, expected_k in (("shared_ref", 3), ("bipolar", 3), ("avg_ref", 4)):
        snap = session.evaluate_live(
            pads_4, referencing_mode=mode, ref_electrode="E3", rtol=1e-6
        )
        assert len(snap.channel_names) == expected_k
        assert snap.S_geo_pct.shape == (expected_k, 10)
        assert snap.A_energy_pct.shape == (expected_k, 10)
        assert tuple(snap.orthogonality.axis_energy_share.keys()) == ANATOMICAL_AXIS_LABELS

    pads_4[3].active = False
    snap_3pads = session.evaluate_live(pads_4, referencing_mode="shared_ref", ref_electrode="E3", rtol=1e-6)
    assert len(snap_3pads.channel_names) == 2
    pads_4[3].active = True

    # 2. Fast noise reapply (< 50 ms) & ischemia severity check
    snap_clean = session.evaluate_live(
        pads_4, pathology="ischemia_anterior", ischemia_severity=1.0, noise_clean=True, rtol=1e-6
    )
    np.testing.assert_array_equal(snap_clean.strap_ecg_clean_mv, snap_clean.strap_ecg_display_mv)

    t_n0 = time.perf_counter()
    snap_re = session.reapply_noise(snap_clean, noise_clean=False, snr_db=8.0, noise_seed=1)
    assert (time.perf_counter() - t_n0) < 0.2
    assert not np.allclose(snap_re.strap_ecg_display_mv, snap_clean.strap_ecg_clean_mv)

    snap_mild = session.evaluate_live(
        pads_4, pathology="ischemia_anterior", ischemia_severity=0.25, noise_clean=False, snr_db=10.0, rtol=1e-6
    )
    assert not np.allclose(snap_mild.strap_ecg_clean_mv, snap_clean.strap_ecg_clean_mv)
    assert not np.allclose(snap_mild.strap_ecg_display_mv, snap_mild.strap_ecg_clean_mv)

    # 3. Full one-click export with auto-named subfolder + inactive pad metadata roundtrip
    sub_pads[3].active = False  # E4 inactive, 4 of 5 pads active
    out_auto = session.run_full_export(
        output_dir=tmp_path / "auto_root",
        electrodes=sub_pads,
        referencing_mode="shared_ref",
        ref_electrode="E1",
        ischemia_severity=0.25,
        interactive_rtol=1e-6,
        full_precision_1e10=False,
        include_slips=False,
        auto_subfolder=True,
        strap_z_cm=114.0,
        strap_width_cm=6.0,
    )
    folder_name = out_auto["output_dir"].name
    assert folder_name.startswith("Z114.0cm_W6.0cm_SharedRef_k")
    restored = load_exported_layout_metadata(
        out_auto["clean_files"]["json"], session.mesh, session._rtol_cache
    )
    assert len(restored["electrodes"]) == 5
    assert [e.active for e in restored["electrodes"]] == [True, True, True, False, True]
    assert np.isclose(restored["strap_z_cm"], 114.0)
    assert np.isclose(restored["strap_width_cm"], 6.0)
    assert restored["ref_electrode"] == "E1"

    # Also verify slip + clean separation on optimized 4-pad shared_ref (uses cached slip nodes cleanly)
    out_slips = session.run_full_export(
        output_dir=tmp_path / "slips_root",
        electrodes=pads_4,
        referencing_mode="shared_ref",
        ref_electrode="E3",
        ischemia_severity=0.25,
        interactive_rtol=1e-6,
        full_precision_1e10=False,
        include_slips=True,
    )
    clean_meta = json.loads(out_slips["clean_files"]["json"].read_text(encoding="utf-8"))
    slip_meta = json.loads(out_slips["slip_files"]["json"].read_text(encoding="utf-8"))
    assert clean_meta["is_perturbed"] is False
    assert slip_meta["is_perturbed"] is True
    assert clean_meta["heldout_forward_r2"] > 0.90
    assert out_slips["stress_path"].exists()
    del session
    gc.collect()


def _wait_ui_idle(app: QApplication, win: ECGStrapDesktopApp, timeout_s: float = 120.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if (
            not win._busy_solve
            and not win._busy_export
            and not win._param_timer.isActive()
            and not win._noise_timer.isActive()
            and not win._band_timer.isActive()
        ):
            return
        time.sleep(0.02)
    raise TimeoutError("Timed out waiting for desktop UI background work to become idle.")


def test_desktop_app_gui_and_visual_screenshot() -> None:
    """Test sub-pectoral default UI, checkboxes, layout reload, in-place plots, tooltips, PNG."""
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
        or os.environ.get("QT_QPA_PLATFORM")
    ):
        pytest.skip("Headless Linux without DISPLAY; run with 'xvfb-run -a pytest ...'")
    _require_bodyparts3d_or_skip()

    app = QApplication.instance() or QApplication([])
    win = ECGStrapDesktopApp(sync_init=True)
    win.show()
    _wait_ui_idle(app, win)

    # Sub-pectoral default Z=114.0 cm, W=6.0 cm, 5 active pads (bipolar tree), tooltips, and controls
    assert np.isclose(win.spin_z_cm.value(), 114.0)
    assert np.isclose(win.spin_z_cm.value(), DEFAULT_Z_CENTER_CM)
    assert np.isclose(win.spin_width_cm.value(), 6.0)
    assert np.isclose(win.spin_width_cm.value(), DEFAULT_STRAP_WIDTH_CM)
    assert len(win.electrodes) == 5
    assert all(e.active for e in win.electrodes)
    assert all(
        check_electrodes_inside_band(
            np.vstack([e.coord_m for e in win.electrodes]), 1.140, 6.0
        )
    )
    assert win.btn_export.isVisible() and win.btn_load_exported.isVisible() and win.btn_metrics_help.isVisible()
    assert win.chk_export_1e10.isChecked()
    assert any(
        np.isclose(float(win.rtol_combo.itemData(i)), 1e-4)
        for i in range(win.rtol_combo.count())
    )
    assert len(win.lbl_kappa_3d.toolTip()) > 10
    assert win.last_snapshot is not None
    assert win.last_snapshot.referencing_mode == "bipolar"
    assert win.last_snapshot.channel_names == ("E2-E1", "E4-E2", "E4-E3", "E5-E4")
    assert "strap_band" in win.plotter.renderer.actors

    # Toggle electrode E4 active checkbox off (falls back to 3 adjacent channels) & back on (restores 4)
    chk_item = win.elec_table.item(3, 0)
    chk_item.setCheckState(Qt.Unchecked)
    _wait_ui_idle(app, win)
    assert win.electrodes[3].active is False
    assert len(win.last_snapshot.channel_names) == 3

    chk_item = win.elec_table.item(3, 0)
    chk_item.setCheckState(Qt.Checked)
    _wait_ui_idle(app, win)
    assert win.electrodes[3].active is True
    assert len(win.last_snapshot.channel_names) == 4
    assert win.last_snapshot.channel_names == ("E2-E1", "E4-E2", "E4-E3", "E5-E4")

    # Test legacy metadata reload if present on disk, then return cleanly to sub-pectoral preset
    legacy_meta = SIM_ROOT / "logs" / "step3_exports" / "Z114.8-W6.0-Bipolar" / "clean_transfer_base_metadata.json"
    if legacy_meta.exists():
        win.load_exported_layout(legacy_meta)
        _wait_ui_idle(app, win)
        assert win.last_snapshot.referencing_mode == "bipolar"
        win._load_preset("subpectoral")
        win.spin_z_cm.setValue(DEFAULT_Z_CENTER_CM)
        win.spin_width_cm.setValue(DEFAULT_STRAP_WIDTH_CM)
        _wait_ui_idle(app, win)

    # Background non-blocking pathology & mild ischemia severity + noisy overlay + in-place Line2D reuse
    win.pathology_combo.setCurrentText("ischemia_anterior")
    win.slider_isch.setValue(25)
    win.chk_clean_noise.setChecked(False)
    win.slider_snr.setValue(12)
    _wait_ui_idle(app, win)

    assert win.last_snapshot.pathology == "ischemia_anterior"
    assert np.isclose(win.last_snapshot.ischemia_severity, 0.25)
    assert win.last_snapshot.noise_clean is False

    line_ids_before = [id(ln) for ln in win._ecg_disp_lines]
    win.slider_snr.setValue(8)
    _wait_ui_idle(app, win)
    line_ids_after = [id(ln) for ln in win._ecg_disp_lines]
    assert line_ids_before == line_ids_after and len(line_ids_before) == 4

    # Restore SNR=12 dB cleanly for preview capture
    win.slider_snr.setValue(12)
    _wait_ui_idle(app, win)
    win.plotter.render()
    app.processEvents()

    PREVIEW_PNG.parent.mkdir(parents=True, exist_ok=True)
    pixmap = win.grab()
    assert pixmap.save(str(PREVIEW_PNG), "PNG")
    assert PREVIEW_PNG.exists() and PREVIEW_PNG.stat().st_size > 30_000

    win.close()
    app.processEvents()
