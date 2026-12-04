"""CPU verification suite for 05_ml_pipeline (Stage 0 bundle, transfer_ops, models, and smoke run)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.datasets.ptbxl import (  # noqa: E402
    SignalNormalizer,
    aggregate_ptbxl_labels,
    create_synthetic_ptbxl_cache,
    load_ptbxl_cached_arrays,
    select_8_leads_from_wfdb,
    verify_patient_disjoint_splits,
)
from src.eval_suite import evaluate_checkpoint_stress_suite  # noqa: E402
from src.models.factory import build_model, count_parameters  # noqa: E402
from src.run_experiment_matrix import run_matrix  # noqa: E402
from src.transfer_ops import (  # noqa: E402
    DEFAULT_BUNDLE_DIR,
    DEFAULT_NSTDB_DIR,
    NSTDBPadNoiseInjector,
    PhysicsAugmentConfig,
    PhysicsAugmentor,
    TransferBundle,
    compute_tilted_transfer_matrix,
    project_reconstructed_8,
    project_strap,
    select_single_lead,
)


def test_stage0_transfer_bundle_integrity() -> None:
    """Verify frozen v1_subpec_z114 bundle shapes, clean/slip/external separation, and R_ref."""
    manifest_path = DEFAULT_BUNDLE_DIR / "bundle_manifest.json"
    if not manifest_path.exists():
        pytest.skip(f"Transfer bundle not yet exported at {DEFAULT_BUNDLE_DIR}")

    bundle = TransferBundle(DEFAULT_BUNDLE_DIR)
    expected_layouts = {
        "5pad_bipolar_tree_balanced",
        "5pad_bipolar_tree_compact_anterior",
        "4pad_bipolar_tree_balanced",
        "6pad_bipolar_tree_balanced",
        "baseline_subpec4_shared_ref",
    }
    assert expected_layouts.issubset(set(bundle.layout_ids))

    primary = bundle.load_layout("5pad_bipolar_tree_balanced")
    assert primary.n_pads == 5 and primary.n_channels == 4
    assert primary.channel_names == ("E2-E1", "E4-E2", "E4-E3", "E5-E4")
    np.testing.assert_allclose(primary.R_ref.sum(axis=1), 0.0, atol=1e-6)
    for mat in (
        primary.T_probes_ui_8,
        primary.T_probes_loro_8,
        primary.T_fem_8,
        primary.T_dipole_8,
        primary.T_probes_strap_to_8,
        primary.T_strap_to_8,
    ):
        assert np.all(np.isfinite(mat))
    assert primary.T_probes_ui_8.shape == (4, 8)
    assert primary.T_probes_strap_to_8.shape == (8, 4)
    assert len(primary.slips) == 6
    assert primary.clean_meta["is_perturbed"] is False
    assert primary.slips_meta["is_perturbed"] is True

    ext = bundle.load_external_stress("5pad_bipolar_tree_balanced")
    assert ext.metadata["is_external_empirical_stress"] is True
    if ext.kit_sim_T_emp_8 is not None:
        assert ext.kit_sim_T_emp_8.shape == (4, 8) and np.all(np.isfinite(ext.kit_sim_T_emp_8))
    if ext.bratislava_T_emp_pooled_8 is not None:
        assert ext.bratislava_T_emp_pooled_8.shape == (4, 8)
    if ext.bratislava_T_emp_lopo_8 is not None:
        assert ext.bratislava_T_emp_lopo_8.shape == (13, 4, 8)


def test_transfer_ops_and_per_pad_nstdb_noise() -> None:
    """Verify SO(3) tilt identity/perturbation, projections, and correlated per-pad nstdb SNR."""
    if not (DEFAULT_BUNDLE_DIR / "bundle_manifest.json").exists():
        pytest.skip("Transfer bundle not exported yet.")

    bundle = TransferBundle(DEFAULT_BUNDLE_DIR)
    ld = bundle.load_layout("5pad_bipolar_tree_balanced")

    # Zero-degree tilt equals base matrix identically
    t0 = compute_tilted_transfer_matrix(ld.T_probes_ui_8, ld.L_strap_vent, ld.L_8_vent, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(t0, ld.T_probes_ui_8, atol=1e-6)
    t1 = compute_tilted_transfer_matrix(ld.T_probes_ui_8, ld.L_strap_vent, ld.L_8_vent, 10.0, -8.0, 12.0)
    assert not np.allclose(t1, ld.T_probes_ui_8)

    rng = np.random.default_rng(11)
    x8 = rng.normal(size=(8, 1000)).astype(np.float32)
    y_strap = project_strap(x8, ld.T_probes_ui_8)
    assert y_strap.shape == (4, 1000)
    x8_rec = project_reconstructed_8(x8, ld.T_probes_ui_8, ld.T_probes_strap_to_8)
    assert x8_rec.shape == (8, 1000)
    assert select_single_lead(x8, mode="lead_I").shape == (1, 1000)
    assert select_single_lead(x8, mode="best_strap_ch", T_fwd=ld.T_probes_ui_8).shape == (1, 1000)

    inj = NSTDBPadNoiseInjector(DEFAULT_NSTDB_DIR)
    y_clean = y_strap
    y_noisy = inj.add_per_pad_noise(y_clean, ld.R_ref, fs=100, snr_db=12.0, rng=np.random.default_rng(5))
    assert y_noisy.shape == y_clean.shape
    noise_diff = y_noisy - y_clean
    # Check median channel empirical SNR is close to target 12 dB
    med_sig_rms = float(np.median(np.sqrt(np.mean(y_clean ** 2, axis=1))))
    med_noise_rms = float(np.median(np.sqrt(np.mean(noise_diff ** 2, axis=1))))
    emp_snr_db = 20.0 * np.log10(med_sig_rms / max(med_noise_rms, 1e-8))
    assert 9.0 <= emp_snr_db <= 15.0

    # Shared E4 pad (channels E4-E2 [row 1] and E4-E3 [row 2], E5-E4 [row 3]) induces non-zero noise correlation
    corr_12 = float(np.corrcoef(noise_diff[1], noise_diff[2])[0, 1])
    assert abs(corr_12) > 0.15


def test_ptbxl_preprocessing_splits_and_normalization(tmp_path: Path) -> None:
    """Verify WFDB sig_name dynamic mapping, strict patient disjointness, and ratio-preserving norm."""
    sig_12 = np.arange(12 * 50, dtype=np.float32).reshape(12, 50)
    # Shuffle channel order to prove dynamic sig_name lookup works
    shuffled_names = ["V6", "V5", "V4", "V3", "V2", "V1", "AVF", "AVL", "AVR", "III", "II", "I"]
    x8 = select_8_leads_from_wfdb(sig_12, shuffled_names)
    np.testing.assert_array_equal(x8[0], sig_12[11])  # Lead I
    np.testing.assert_array_equal(x8[1], sig_12[10])  # Lead II
    np.testing.assert_array_equal(x8[2], sig_12[5])   # V1
    np.testing.assert_array_equal(x8[7], sig_12[0])   # V6

    mock_dir = create_synthetic_ptbxl_cache(tmp_path / "ptbxl_mock", n_records=50, fs=100, seed=7)
    data = load_ptbxl_cached_arrays(mock_dir, fs=100, task="superdiagnostic")
    assert set(data["class_names"]) == {"CD", "HYP", "MI", "NORM", "STTC"}
    verify_patient_disjoint_splits(data["patient_ids"], data["folds"])

    # Train-only normalizer must ignore val/test magnitudes
    X_tr = data["X"][data["train_idx"]][:, :4, :]
    norm = SignalNormalizer(mode="train_channel_zscore").fit(X_tr)
    assert norm.mean.shape == (1, 4, 1) and norm.std.shape == (1, 4, 1)

    # Shared-RMS normalization preserves inter-channel RMS ratios exactly
    sample = np.vstack([np.ones((1, 200)) * 0.26, np.ones((1, 200)) * 0.065]).astype(np.float32)
    shared_norm = SignalNormalizer(mode="recording_shared_rms").fit(sample[None, ...])
    out = shared_norm.transform_one(sample)
    ratio_before = float(np.sqrt(np.mean(sample[0] ** 2)) / np.sqrt(np.mean(sample[1] ** 2)))
    ratio_after = float(np.sqrt(np.mean(out[0] ** 2)) / np.sqrt(np.mean(out[1] ** 2)))
    assert np.isclose(ratio_before, ratio_after, rtol=1e-5)


@pytest.mark.parametrize("arch", ["xresnet1d18", "inception1d"])
@pytest.mark.parametrize("fs,n_samples", [(100, 1000), (500, 5000)])
def test_models_forward_backward_and_param_parity(arch: str, fs: int, n_samples: int) -> None:
    """Verify XResNet1d-18 and Inception1d work for C_in={1,3,4,5,8,12} at 100/500 Hz."""
    params_by_ch = {}
    for c_in in (1, 3, 4, 5, 8, 12):
        model = build_model(arch=arch, in_channels=c_in, num_classes=5, fs=fs, dropout=0.2)
        params_by_ch[c_in] = count_parameters(model)
        x = torch.randn(2, c_in, n_samples)
        logits = model(x)
        assert logits.shape == (2, 5)
        logits.sum().backward()

    rel_diff = abs(params_by_ch[8] - params_by_ch[4]) / float(params_by_ch[8])
    assert rel_diff < 0.01, f"{arch} parameter parity mismatch between 8ch and 4ch: {rel_diff:.4f}"


def test_end_to_end_cpu_smoke_pipeline(tmp_path: Path) -> None:
    """Run full Arm A + Arm B training, Stage 3 stress suite, and Markdown/PNG reporting on CPU."""
    if not (DEFAULT_BUNDLE_DIR / "bundle_manifest.json").exists():
        pytest.skip("Transfer bundle not exported yet.")

    smoke_cfg_src = ML_ROOT / "configs" / "smoke_cpu.yaml"
    import yaml

    cfg = yaml.safe_load(smoke_cfg_src.read_text(encoding="utf-8"))
    cfg["defaults"]["data_dir"] = str(tmp_path / "mock_ptbxl")
    cfg_path = tmp_path / "smoke_local.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_dir = tmp_path / "smoke_out"
    report_path = run_matrix(cfg_path, output_dir=out_dir)
    assert report_path.exists()
    md_text = report_path.read_text(encoding="utf-8")
    assert "smoke_arm_a_clinical_8" in md_text
    assert "smoke_arm_b_5pad_strap" in md_text
    assert "Macro-AUPRC" in md_text
    assert "Sens@95%Spec" in md_text
    assert "Brier" in md_text
    assert "ECE" in md_text
    assert "Per-Class" in md_text
    assert "external__kit_sim_emp_8" in md_text
    assert "noise_per_pad__12dB" in md_text
    summary_json = json.loads((out_dir / "summary_report.json").read_text(encoding="utf-8"))
    assert "delta_macro_auprc_b_minus_a" in summary_json["bootstrap_vs_ref"]["smoke_arm_b_5pad_strap"]
    assert (out_dir / "auroc_arms_comparison.png").exists()
    assert (out_dir / "stress_noise_and_cross_anatomy.png").exists()
    stress_json_path = out_dir / "smoke_arm_b_5pad_strap" / "seed_42" / "stress_eval_results.json"
    assert stress_json_path.exists()
    stress_json = json.loads(stress_json_path.read_text(encoding="utf-8"))
    assert "normmatched__kit_sim_emp_8" in stress_json["scenarios"]
    assert "rowmatched__bratislava_pooled_emp_8" in stress_json["scenarios"]
    assert "transfer_geometry_diagnostics" in stress_json
    assert "external__bratislava_pooled_emp_8" in stress_json["transfer_geometry_diagnostics"]


def test_ml_cold_start_nstdb_and_ptbxl_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cold-start NSTDB auto-download hook and clear PTB-XL bootstrap error."""
    empty_nstdb = tmp_path / "nstdb_empty"
    with pytest.raises(FileNotFoundError, match="setup_assets.py"):
        NSTDBPadNoiseInjector(empty_nstdb, auto_download=False)

    # Verify auto_download=True triggers ensure_nstdb_files and loads cleanly once populated
    def _fake_ensure(nstdb_dir, auto_download=True):
        dst = Path(nstdb_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for rec in ("bw", "ma", "em"):
            for ext in ("hea", "dat"):
                src = DEFAULT_NSTDB_DIR / f"{rec}.{ext}"
                if not src.exists():
                    pytest.skip(f"Local NSTDB reference missing at {src}")
                shutil.copy2(src, dst / f"{rec}.{ext}")
        return dst

    import src.transfer_ops as transfer_ops_mod

    monkeypatch.setattr(transfer_ops_mod, "ensure_nstdb_files", _fake_ensure)
    inj = NSTDBPadNoiseInjector(empty_nstdb, auto_download=True)
    assert set(inj.tracks_360.keys()) == {"bw", "ma", "em"}

    with pytest.raises(FileNotFoundError, match="setup_assets.py --ptbxl"):
        load_ptbxl_cached_arrays(tmp_path / "missing_ptbxl", fs=100)
