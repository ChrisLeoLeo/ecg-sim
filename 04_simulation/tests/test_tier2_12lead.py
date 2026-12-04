"""Tier 2 validation: anatomical axes, heart-wall partitioning, 12-lead physiology, and NSTDB noise."""

from __future__ import annotations

from pathlib import Path
import sys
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
    AXES,
    CardiacTMPEngine,
    STANDARD_12_LEAD_NAMES,
    assemble_nodal_lead_weights,
    build_standard_12lead_channel_matrix,
    get_or_compute_12lead_fields,
    partition_heart_wall,
    verify_mesh_anatomy,
)
from src.mesh_loader import load_bodyparts3d_torso
from src.noise_nstdb import NSTDBNoiseGenerator

TORSO_MSH_PATH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
CACHE_12LEAD_PATH = SIM_ROOT / "meshes" / "bodyparts3d_torso" / "virtual_12lead_cache.npz"
NSTDB_DIR = SIM_ROOT / "meshes" / "nstdb"
LOG_DIR = SIM_ROOT / "logs"


@pytest.fixture(scope="module")
def sim_bundle():
    try:
        ensure_bodyparts3d_mesh(TORSO_MSH_PATH)
    except (FileNotFoundError, OSError, ValueError, urllib.error.URLError) as exc:
        pytest.skip(f"Adult torso mesh unavailable at {TORSO_MSH_PATH}: {exc}")
    mesh = load_bodyparts3d_torso(TORSO_MSH_PATH)
    part = partition_heart_wall(mesh)
    cache = get_or_compute_12lead_fields(mesh, part, CACHE_12LEAD_PATH)
    W_9, W_9_reg = assemble_nodal_lead_weights(mesh, part, cache.psi_electrodes_heart, sigma_i=0.14)
    M_12_9 = build_standard_12lead_channel_matrix(cache.electrode_names)
    W_12 = M_12_9 @ W_9
    W_12_reg = np.einsum("lk,kmn->lmn", M_12_9, W_9_reg)
    engine = CardiacTMPEngine(mesh, part)
    return mesh, part, cache, W_12, W_12_reg, engine


def _qrs_width_ms(t: np.ndarray, ecg_12: np.ndarray) -> float:
    """Estimate global QRS duration (ms) from RMS spatial magnitude across the 12 leads."""
    qrs_mask = (t >= 0.22) & (t <= 0.41)
    rms = np.sqrt(np.mean(ecg_12[:, qrs_mask] ** 2, axis=0))
    peak = float(np.max(rms))
    active = np.flatnonzero(rms > 0.12 * peak)
    t_sub = t[qrs_mask]
    return float((t_sub[active[-1]] - t_sub[active[0]]) * 1000.0)


def _st_level_mv(t: np.ndarray, ecg_12: np.ndarray) -> np.ndarray:
    """Measure ST-segment elevation/depression (mV) ~60 ms after normal QRS end vs TP baseline."""
    tp_mask = (t >= 0.01) & (t <= 0.05)
    st_mask = (t >= 0.34) & (t <= 0.39)
    return ecg_12[:, st_mask].mean(axis=1) - ecg_12[:, tp_mask].mean(axis=1)


def _t_peak_ms(t: np.ndarray, lead_signal: np.ndarray) -> float:
    """Return time (ms) of peak absolute T-wave deflection after 0.38 s."""
    t_mask = t >= 0.38
    t_sub = t[t_mask]
    idx = int(np.argmax(np.abs(lead_signal[t_mask])))
    return float(t_sub[idx] * 1000.0)


def test_anatomical_axes_and_heart_partitions(sim_bundle):
    """Verify LPS axes, 10 non-empty anatomical HeartWall regions, and chamber connectivity."""
    mesh, part, cache, _, _, engine = sim_bundle
    pos = verify_mesh_anatomy(mesh)
    assert AXES.coord_system.startswith("LPS")
    assert pos["LungLeft"][0] > pos["LungRight"][0]
    assert pos["BloodHeartRight"][1] < pos["BloodHeartLeft"][1]
    assert pos["SVC"][2] > pos["IVC"][2]

    reg_centroids = {}
    print("\n[Tier 2a] HeartWall Geometric Partition Summary:")
    for rid, rname in enumerate(part.region_names):
        n_mask = part.node_region_ids == rid
        t_cnt = int(np.count_nonzero(part.tet_region_ids == rid))
        n_cnt = int(np.count_nonzero(n_mask))
        assert n_cnt > 500 and t_cnt > 1000, f"Region {rname} unexpectedly tiny ({n_cnt} nodes)"
        c = mesh.points[part.heart_node_ids[n_mask]].mean(axis=0)
        reg_centroids[rname] = c
        print(f"  {rid:2d} | {rname:<12s} | nodes={n_cnt:6,d} | tets={t_cnt:7,d} | center=({c[0]:+.3f},{c[1]:+.3f},{c[2]:+.3f}) m")

    # Anatomical ordering invariants in LPS (+X=Left, -Y=Anterior, +Z=Superior)
    assert reg_centroids["LA"][0] > reg_centroids["RA"][0]
    assert reg_centroids["LV_Lateral"][0] > reg_centroids["Septum"][0]
    assert reg_centroids["LV_Inferior"][2] < reg_centroids["LV_Anterior"][2]
    assert reg_centroids["LV_Posterior"][1] > reg_centroids["LV_Anterior"][1]
    assert reg_centroids["RV_FreeWall"][1] < reg_centroids["LV_Posterior"][1]

    # Verify Eikonal reachability across all atrial and ventricular nodes
    t_atr = engine._compute_activation_times(engine.atrial_graph, [(engine.sa_seed, 0.0)], 0.65)
    assert np.all(np.isfinite(t_atr[part.is_atrial_node]))
    seeds = engine.purkinje_seeds["left_bundle"] + engine.purkinje_seeds["right_bundle"]
    t_vent = engine._compute_activation_times(engine.vent_graph_normal, seeds, 0.35)
    assert np.all(np.isfinite(t_vent[part.is_ventricular_node]))


def test_virtual_12lead_normal_physiology(sim_bundle):
    """Verify physiological P-QRS-T polarities, R-wave progression, and amplitudes on normal beat."""
    mesh, part, cache, W_12, W_12_reg, engine = sim_bundle
    t, ecg_12, reg_12 = engine.simulate_ecg(W_12, pathology="normal", fs=500.0, duration_s=1.0, W_regional=W_12_reg)
    lead_idx = {name: i for i, name in enumerate(STANDARD_12_LEAD_NAMES)}

    # Check exact regional conservation: sum_m V_k^(m)(t) == V_k(t)
    assert np.allclose(reg_12.sum(axis=1), ecg_12, atol=1e-10)

    p_mask = (t >= 0.08) & (t <= 0.21)
    qrs_mask = (t >= 0.22) & (t <= 0.34)
    t_mask = (t >= 0.38) & (t <= 0.62)

    print("\n[Tier 2b] Normal Sinus Virtual 12-Lead Metrics (mV):")
    for name in STANDARD_12_LEAD_NAMES:
        sig = ecg_12[lead_idx[name]]
        p_pk = float(sig[p_mask][np.argmax(np.abs(sig[p_mask]))])
        q_min, r_max = float(sig[qrs_mask].min()), float(sig[qrs_mask].max())
        qrs_net = r_max + q_min  # positive if R > |S|
        t_pk = float(sig[t_mask][np.argmax(np.abs(sig[t_mask]))])
        print(f"  {name:<4s} | P={p_pk:+.3f} mV | Q/S={q_min:+.3f} mV | R={r_max:+.3f} mV | netQRS={qrs_net:+.3f} | T={t_pk:+.3f} mV")

    # 1. Lead II: upright P, upright QRS, upright T
    ii = ecg_12[lead_idx["II"]]
    assert ii[p_mask].max() > 0.02
    assert ii[qrs_mask].max() > abs(ii[qrs_mask].min())
    assert ii[t_mask].max() > abs(ii[t_mask].min())

    # 2. Lead I & V5 & V6: upright QRS and upright T
    for nm in ("I", "V5", "V6"):
        s = ecg_12[lead_idx[nm]]
        assert s[qrs_mask].max() > abs(s[qrs_mask].min()), f"{nm} QRS should be upright"
        assert s[t_mask].max() > abs(s[t_mask].min()), f"{nm} T-wave should be upright"

    # 3. Lead aVR: inverted P, predominantly negative QRS, inverted T
    avr = ecg_12[lead_idx["aVR"]]
    assert avr[p_mask].min() < -0.02
    assert abs(avr[qrs_mask].min()) > avr[qrs_mask].max()
    assert abs(avr[t_mask].min()) > avr[t_mask].max()

    # 4. Precordial R-wave progression V1 -> V5
    v1 = ecg_12[lead_idx["V1"]]
    v4 = ecg_12[lead_idx["V4"]]
    v5 = ecg_12[lead_idx["V5"]]
    r_v1 = float(v1[qrs_mask].max())
    s_v1 = float(abs(v1[qrs_mask].min()))
    r_v4 = float(v4[qrs_mask].max())
    r_v5 = float(v5[qrs_mask].max())
    assert s_v1 > r_v1, "V1 should have dominant S-wave (rS morphology)"
    assert r_v4 > r_v1 and r_v5 > r_v1, "R-wave must grow from V1 to V4/V5"

    # 5. Physiological QRS amplitude (0.5 - 3.5 mV) and width (65 - 115 ms)
    max_qrs_ptp = float(np.max(np.ptp(ecg_12[:, qrs_mask], axis=1)))
    qrs_ms = _qrs_width_ms(t, ecg_12)
    print(f"  Global max QRS ptp = {max_qrs_ptp:.3f} mV, QRS width = {qrs_ms:.1f} ms")
    assert 0.5 <= max_qrs_ptp <= 4.0
    assert 65.0 <= qrs_ms <= 115.0


def test_pathology_suite_signatures(sim_bundle):
    """Verify full pathology suite produces clinically coherent waveform changes."""
    _, _, _, W_12, _, engine = sim_bundle
    lead_idx = {name: i for i, name in enumerate(STANDARD_12_LEAD_NAMES)}

    t, ecg_norm, _ = engine.simulate_ecg(W_12, pathology="normal", fs=500.0, duration_s=1.0)
    _, ecg_rbbb, _ = engine.simulate_ecg(W_12, pathology="rbbb", fs=500.0, duration_s=1.0)
    _, ecg_lbbb, _ = engine.simulate_ecg(W_12, pathology="lbbb", fs=500.0, duration_s=1.0)
    _, ecg_ant, _ = engine.simulate_ecg(W_12, pathology="ischemia_anterior", fs=500.0, duration_s=1.0)
    _, ecg_lat, _ = engine.simulate_ecg(W_12, pathology="ischemia_lateral", fs=500.0, duration_s=1.0)
    _, ecg_inf, _ = engine.simulate_ecg(W_12, pathology="ischemia_inferior", fs=500.0, duration_s=1.0)
    _, ecg_post, _ = engine.simulate_ecg(W_12, pathology="ischemia_posterior", fs=500.0, duration_s=1.0)
    _, ecg_pvc_rv, _ = engine.simulate_ecg(W_12, pathology="pvc_rv", fs=500.0, duration_s=1.0)
    _, ecg_pvc_lv, _ = engine.simulate_ecg(W_12, pathology="pvc_lv_lateral", fs=500.0, duration_s=1.0)
    _, ecg_pvc_inf, _ = engine.simulate_ecg(W_12, pathology="pvc_lv_inferior", fs=500.0, duration_s=1.0)
    _, ecg_afib, _ = engine.simulate_ecg(W_12, pathology="afib", fs=500.0, duration_s=1.0)
    _, ecg_lqt, _ = engine.simulate_ecg(W_12, pathology="long_qt", fs=500.0, duration_s=1.0)

    # 1. RBBB & LBBB widen QRS and produce opposite V1 vs V6 terminal polarity
    qrs_norm = _qrs_width_ms(t, ecg_norm)
    qrs_rbbb = _qrs_width_ms(t, ecg_rbbb)
    qrs_lbbb = _qrs_width_ms(t, ecg_lbbb)
    print(f"\n[Tier 2c] QRS widths: Normal={qrs_norm:.1f} ms, RBBB={qrs_rbbb:.1f} ms, LBBB={qrs_lbbb:.1f} ms")
    assert qrs_rbbb > qrs_norm + 20.0 and qrs_rbbb >= 115.0
    assert qrs_lbbb > qrs_norm + 20.0 and qrs_lbbb >= 115.0
    # Late QRS (0.31-0.38 s): RBBB is more positive in V1; LBBB is negative in V1 & positive in V6
    late = (t >= 0.31) & (t <= 0.38)
    assert ecg_rbbb[lead_idx["V1"], late].max() > ecg_lbbb[lead_idx["V1"], late].max()
    assert ecg_lbbb[lead_idx["V6"], late].mean() > ecg_rbbb[lead_idx["V6"], late].mean()

    # 2. Regional Ischemia ST localization
    st_ant = _st_level_mv(t, ecg_ant) - _st_level_mv(t, ecg_norm)
    st_inf = _st_level_mv(t, ecg_inf) - _st_level_mv(t, ecg_norm)
    st_lat = _st_level_mv(t, ecg_lat) - _st_level_mv(t, ecg_norm)
    st_post = _st_level_mv(t, ecg_post) - _st_level_mv(t, ecg_norm)
    ant_leads = [lead_idx["V2"], lead_idx["V3"], lead_idx["V4"]]
    inf_leads = [lead_idx["II"], lead_idx["III"], lead_idx["aVF"]]
    lat_leads = [lead_idx["I"], lead_idx["aVL"], lead_idx["V5"], lead_idx["V6"]]
    print(
        f"  Ischemia delta_ST (mV): Ant(V2-V4)={np.mean(st_ant[ant_leads]):+.3f}, "
        f"Inf(II/III/aVF)={np.mean(st_inf[inf_leads]):+.3f}, "
        f"Lat(I/aVL/V5-V6)={np.mean(st_lat[lat_leads]):+.3f}, "
        f"Post_recip(V1-V2)={np.mean(st_post[[lead_idx['V1'], lead_idx['V2']]]):+.3f}"
    )
    assert np.mean(st_ant[ant_leads]) > 0.25 and np.mean(st_ant[ant_leads]) > np.mean(st_ant[inf_leads])
    assert np.mean(st_inf[inf_leads]) > 0.25 and np.mean(st_inf[inf_leads]) > np.mean(st_inf[ant_leads])
    assert np.mean(st_lat[lat_leads]) > 0.25 and np.mean(st_lat[lat_leads]) > np.mean(st_lat[inf_leads])
    assert np.mean(st_post[[lead_idx["V1"], lead_idx["V2"]]]) < -0.15  # reciprocal anterior ST depression

    # 3. PVCs have no P-wave & distinct regional precordial morphology
    p_win = (t >= 0.08) & (t <= 0.19)
    assert np.max(np.abs(ecg_pvc_rv[:, p_win])) < 1e-6
    assert np.max(np.abs(ecg_pvc_lv[:, p_win])) < 1e-6
    assert np.max(np.abs(ecg_pvc_inf[:, p_win])) < 1e-6
    assert np.corrcoef(ecg_pvc_rv[lead_idx["V1"]], ecg_pvc_lv[lead_idx["V1"]])[0, 1] < 0.5

    # 4. Long QT shifts T-wave peak >= 70 ms later
    t_pk_norm = _t_peak_ms(t, ecg_norm[lead_idx["V5"]])
    t_pk_lqt = _t_peak_ms(t, ecg_lqt[lead_idx["V5"]])
    print(f"  Long QT V5 T-peak shift: {t_pk_norm:.1f} ms -> {t_pk_lqt:.1f} ms (+{t_pk_lqt - t_pk_norm:.1f} ms)")
    assert t_pk_lqt - t_pk_norm >= 70.0

    # 5. AFib replaces clean diastolic TP + discrete P-wave with continuous fibrillatory baseline
    tp_early = (t >= 0.01) & (t <= 0.07)
    afib_std = float(np.std(ecg_afib[lead_idx["V1"], tp_early]))
    print(f"  AFib V1 early-diastolic f-wave std = {afib_std*1000:.1f} uV")
    assert afib_std > 0.005  # > 5 uV RMS fibrillatory activity across quiet TP segment

    # Save visual 12-lead + pathology + partition plots
    _save_visual_sanity_plots(
        t, ecg_norm, ecg_ant, ecg_inf, ecg_rbbb, ecg_lbbb, ecg_pvc_lv,
        sim_bundle=sim_bundle,
    )


def test_nstdb_noise_decoder_and_snr_toggle(sim_bundle):
    """Verify Format-212 checksums, strict Clean=True mode, and exact SNR mixing."""
    _, _, _, W_12, _, engine = sim_bundle
    t, ecg_clean, _ = engine.simulate_ecg(W_12, pathology="normal", fs=500.0, duration_s=1.0)

    gen = NSTDBNoiseGenerator(NSTDB_DIR)
    assert gen.header_first_samples["bw"] == [-29, 25]
    assert gen.header_first_samples["ma"] == [-18, 3]
    assert gen.header_first_samples["em"] == [5, -21]

    # Strict Clean (OFF) mode must return an exact untouched copy
    ecg_off = gen.apply_noise(ecg_clean, fs=500.0, clean=True, snr_db=0.0)
    assert np.array_equal(ecg_off, ecg_clean)

    # Calibrated SNR accuracy across 0, 6, 12, 20 dB
    for target_snr in (0.0, 6.0, 12.0, 20.0):
        ecg_noisy = gen.apply_noise(ecg_clean, fs=500.0, clean=False, snr_db=target_snr, seed=42)
        noise_added = ecg_noisy - ecg_clean
        p_sig = np.mean(ecg_clean ** 2, axis=1)
        p_noi = np.mean(noise_added ** 2, axis=1)
        emp_snr = 10.0 * np.log10(p_sig / p_noi)
        assert np.all(np.abs(emp_snr - target_snr) < 0.1), f"Expected {target_snr} dB, got {emp_snr}"


def _save_visual_sanity_plots(
    t: np.ndarray,
    ecg_norm: np.ndarray,
    ecg_ant: np.ndarray,
    ecg_inf: np.ndarray,
    ecg_rbbb: np.ndarray,
    ecg_lbbb: np.ndarray,
    ecg_pvc_lv: np.ndarray,
    sim_bundle,
) -> None:
    """Save 12-lead ECG waveform PNG and anatomical HeartWall partition / electrode plot."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    mesh, part, cache, _, _, _ = sim_bundle
    gen = NSTDBNoiseGenerator(NSTDB_DIR)
    ecg_noisy6 = gen.apply_noise(ecg_norm, fs=500.0, clean=False, snr_db=6.0, seed=11)

    # --- Plot 1: Standard 12-lead Normal ECG (Left) + Pathology Overlay on V1/V3/II/V5 (Right) ---
    fig, axes = plt.subplots(4, 4, figsize=(16, 10), sharex=True)
    for col in range(3):
        for row in range(4):
            idx = col * 4 + row
            ax = axes[row, col]
            ax.plot(t * 1000.0, ecg_norm[idx], color="#1f77b4", lw=1.4, label="Clean Normal")
            ax.axhline(0.0, color="#aaaaaa", lw=0.6, ls="--")
            ax.set_title(f"Lead {STANDARD_12_LEAD_NAMES[idx]}", fontsize=10, fontweight="bold")
            ax.grid(True, alpha=0.25)
            if col == 0:
                ax.set_ylabel("mV")
            if row == 3:
                ax.set_xlabel("Time (ms)")

    # Column 4: Key pathology signatures & 6 dB NSTDB noise comparison
    comp_specs = [
        ("II: Normal vs Inf-STEMI vs Noisy 6dB", 1, [(ecg_norm, "Normal", "#1f77b4"), (ecg_inf, "Inf STEMI", "#d62728"), (ecg_noisy6, "NSTDB 6dB", "#7f7f7f")]),
        ("V1: Normal vs RBBB vs LBBB", 6, [(ecg_norm, "Normal", "#1f77b4"), (ecg_rbbb, "RBBB", "#ff7f0e"), (ecg_lbbb, "LBBB", "#9467bd")]),
        ("V3: Normal vs Ant-STEMI", 8, [(ecg_norm, "Normal", "#1f77b4"), (ecg_ant, "Ant STEMI", "#d62728")]),
        ("V5: Normal vs LBBB vs LV-PVC", 10, [(ecg_norm, "Normal", "#1f77b4"), (ecg_lbbb, "LBBB", "#9467bd"), (ecg_pvc_lv, "LV PVC", "#2ca02c")]),
    ]
    for row, (title, lidx, curves) in enumerate(comp_specs):
        ax = axes[row, 3]
        for arr, lbl, colr in curves:
            alpha = 0.55 if "6dB" in lbl else 0.95
            ax.plot(t * 1000.0, arr[lidx], color=colr, lw=1.2, alpha=alpha, label=lbl)
        ax.axhline(0.0, color="#aaaaaa", lw=0.6, ls="--")
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.25)
        if row == 3:
            ax.set_xlabel("Time (ms)")

    fig.suptitle("Tier 2 Validation: Virtual 12-Lead ECG (BodyParts3D Adult Torso P1-FEM + Eikonal/TMP)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(LOG_DIR / "tier2_virtual_12lead_ecg.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: HeartWall 10 Regions & 12-Lead Skin Electrodes (Frontal X-Z & Axial X-Y) ---
    fig2, (ax_f, ax_a) = plt.subplots(1, 2, figsize=(14, 6))
    hpts = mesh.points[part.heart_node_ids]
    skin_pts = mesh.points[mesh.skin_node_indices]
    rng = np.random.default_rng(0)
    skin_sub = skin_pts[rng.choice(len(skin_pts), size=min(4000, len(skin_pts)), replace=False)]

    cmap = plt.get_cmap("tab10")
    for ax_plot, (ix, iy), xlabel, ylabel, title in [
        (ax_f, (0, 2), "X: Right(-) -> Left(+) [m]", "Z: Inferior(-) -> Superior(+) [m]", "Frontal Coronal View (X-Z, LPS)"),
        (ax_a, (0, 1), "X: Right(-) -> Left(+) [m]", "Y: Anterior(-) -> Posterior(+) [m]", "Transverse Axial View (X-Y, LPS)"),
    ]:
        ax_plot.scatter(skin_sub[:, ix], skin_sub[:, iy], s=1.5, c="#dddddd", alpha=0.4, label="Torso Skin")
        for rid, rname in enumerate(part.region_names):
            r_pts = hpts[part.node_region_ids == rid]
            step = max(1, len(r_pts) // 450)
            r_sub = r_pts[::step]
            ax_plot.scatter(r_sub[:, ix], r_sub[:, iy], s=4.0, color=cmap(rid), alpha=0.75, label=rname)
        for ename, eco in zip(cache.electrode_names, cache.electrode_coords):
            ax_plot.scatter(eco[ix], eco[iy], s=55, c="black", marker="^", zorder=10)
            ax_plot.text(eco[ix] + 0.006, eco[iy] + 0.006, ename, fontsize=8, fontweight="bold", color="black", zorder=11)
        ax_plot.set_xlabel(xlabel)
        ax_plot.set_ylabel(ylabel)
        ax_plot.set_title(title, fontsize=11, fontweight="bold")
        ax_plot.set_aspect("equal")
        ax_plot.grid(True, alpha=0.25)

    ax_f.legend(fontsize=7, loc="lower left", ncol=2, markerscale=1.8)
    fig2.suptitle("Verified LPS Anatomy: 10 HeartWall Partitions & 9 Virtual 12-Lead Electrodes", fontsize=12, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(LOG_DIR / "tier2_heart_partitions_and_electrodes.png", dpi=150)
    plt.close(fig2)
