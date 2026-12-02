"""Stage 3 Stress Evaluator: cross-transfer, KIT/Bratislava cross-anatomy, slips, tilt, and nstdb noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.datasets.ptbxl import PTBXLDataset, SignalNormalizer, load_ptbxl_cached_arrays  # noqa: E402
from src.metrics import evaluate_multilabel_predictions  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.train import predict_probabilities, select_amp_dtype  # noqa: E402
from src.transfer_ops import (  # noqa: E402
    DEFAULT_BUNDLE_DIR,
    DEFAULT_NSTDB_DIR,
    NSTDBPadNoiseInjector,
    TransferBundle,
    compute_tilted_transfer_matrix,
)


def _fro_norm_match(T_src: np.ndarray, T_ref: np.ndarray) -> np.ndarray:
    """Scale matrix T_src so its Frobenius norm matches T_ref (isolates direction/pattern shift)."""
    src = np.asarray(T_src, dtype=np.float64)
    ref = np.asarray(T_ref, dtype=np.float64)
    src_n = float(np.linalg.norm(src, ord="fro"))
    ref_n = float(np.linalg.norm(ref, ord="fro"))
    if src_n < 1e-12:
        return src.astype(np.float32)
    return (src * (ref_n / src_n)).astype(np.float32)


def _row_norm_match(T_src: np.ndarray, T_ref: np.ndarray) -> np.ndarray:
    """Scale each channel row k of T_src to match ||T_ref[k]||_2 (removes per-channel gain error)."""
    src = np.asarray(T_src, dtype=np.float64)
    ref = np.asarray(T_ref, dtype=np.float64)
    src_row = np.linalg.norm(src, axis=1, keepdims=True)
    ref_row = np.linalg.norm(ref, axis=1, keepdims=True)
    scale = np.where(src_row > 1e-12, ref_row / np.maximum(src_row, 1e-12), 1.0)
    return (src * scale).astype(np.float32)


def _matrix_geometry_stats(T_src: np.ndarray, T_ref: np.ndarray) -> Dict[str, float]:
    """Compute amplitude ratio, raw/norm-matched relative Frobenius difference, and cosine similarity."""
    src = np.asarray(T_src, dtype=np.float64)
    ref = np.asarray(T_ref, dtype=np.float64)
    src_n = float(np.linalg.norm(src, ord="fro"))
    ref_n = float(np.linalg.norm(ref, ord="fro"))
    src_nm = _fro_norm_match(src, ref).astype(np.float64)
    denom = max(ref_n, 1e-12)
    cos_sim = float(np.sum(src * ref) / max(src_n * ref_n, 1e-12))
    return {
        "fro_norm": round(src_n, 5),
        "ref_fro_norm": round(ref_n, 5),
        "norm_ratio_vs_ref": round(src_n / denom, 5),
        "rel_fro_diff_raw": round(float(np.linalg.norm(src - ref, ord="fro")) / denom, 5),
        "rel_fro_diff_normmatched": round(float(np.linalg.norm(src_nm - ref, ord="fro")) / denom, 5),
        "cosine_similarity": round(cos_sim, 5),
    }


def _eval_with_projected_test(
    model: torch.nn.Module,
    normalizer: SignalNormalizer,
    thresholds: np.ndarray,
    class_names: Sequence[str],
    X_te_8: np.ndarray,
    Y_te: np.ndarray,
    arm: str,
    T_fwd: Optional[np.ndarray],
    T_inv: Optional[np.ndarray] = None,
    batch_size: int = 128,
    gain_scalar: float = 1.0,
    noise_injector: Optional[NSTDBPadNoiseInjector] = None,
    R_ref: Optional[np.ndarray] = None,
    fs: int = 100,
    snr_db: Optional[float] = None,
    noise_mode: str = "per_pad",
    noise_seed: int = 2026,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    amp_dtype = select_amp_dtype(device)

    ds = PTBXLDataset(
        X_te_8, Y_te, arm=arm, normalizer=normalizer, T_fwd=T_fwd, T_inv=T_inv, augmentor=None
    )

    if gain_scalar == 1.0 and snr_db is None:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
        yt, yp = predict_probabilities(model, dl, device, use_amp=use_amp, amp_dtype=amp_dtype)
        return evaluate_multilabel_predictions(yt, yp, class_names=class_names, thresholds=thresholds)

    # Materialize deterministic stressed test signals (fold 10)
    rng = np.random.default_rng(noise_seed)
    X_stressed = np.empty(
        (len(ds), ds.project_clean(X_te_8[0]).shape[0], X_te_8.shape[2]), dtype=np.float32
    )
    for i in range(len(ds)):
        sig = ds.project_clean(X_te_8[i]) * np.float32(gain_scalar)
        if snr_db is not None and noise_injector is not None:
            if noise_mode == "per_pad" and R_ref is not None:
                sig = noise_injector.add_per_pad_noise(sig, R_ref, fs=fs, snr_db=snr_db, rng=rng)
            else:
                sig = noise_injector.add_per_channel_noise(sig, fs=fs, snr_db=snr_db, rng=rng)
        X_stressed[i] = normalizer.transform_one(sig)

    tensor_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_stressed), torch.from_numpy(Y_te))
    dl = DataLoader(tensor_ds, batch_size=batch_size, shuffle=False)
    yt, yp = predict_probabilities(model, dl, device, use_amp=use_amp, amp_dtype=amp_dtype)
    return evaluate_multilabel_predictions(yt, yp, class_names=class_names, thresholds=thresholds)


def evaluate_checkpoint_stress_suite(
    run_dir: Path,
    data_dir: Path,
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    nstdb_dir: Path = DEFAULT_NSTDB_DIR,
    snr_levels: Sequence[float] = (24.0, 18.0, 12.0, 6.0),
    clinical_arm_c1_dir: Optional[Path] = None,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Run the full Stage 3 stress suite on a trained strap checkpoint (and optional Arm C1)."""
    cfg_res = json.loads((run_dir / "config_resolved.json").read_text(encoding="utf-8"))
    fs = int(cfg_res["fs"])
    task = str(cfg_res["task"])
    layout_id = str(cfg_res["layout_id"])
    class_names = list(cfg_res["class_names"])

    bundle = TransferBundle(bundle_dir)
    layout_data = bundle.load_layout(layout_id)
    ext_stress = bundle.load_external_stress(layout_id)
    noise_inj = NSTDBPadNoiseInjector(nstdb_dir)

    data = load_ptbxl_cached_arrays(data_dir=data_dir, fs=fs, task=task, use_12_leads=False)
    te_idx = data["test_idx"]
    X_te_8 = data["X"][te_idx]
    Y_te = data["Y"][te_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model = build_model(
        arch=ckpt["arch"],
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        fs=int(ckpt["fs"]),
        dropout=float(ckpt.get("dropout", 0.5)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    normalizer = SignalNormalizer.load(run_dir / "normalizer.npz")
    thresholds = np.load(run_dir / "val_thresholds.npy")

    results: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "layout_id": layout_id,
        "fs": fs,
        "task": task,
        "scenarios": {},
        "transfer_geometry_diagnostics": {},
    }

    T_pui = layout_data.T_probes_ui_8

    # 1. Physics transfer matrix comparison (raw + Frobenius norm-matched to isolate pattern vs. gain)
    for mkey in ("T_probes_ui_8", "T_probes_loro_8", "T_fem_8", "T_dipole_8"):
        T_mat = layout_data.get_matrix(mkey)
        sc_key = f"physics__{mkey}"
        results["scenarios"][sc_key] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=T_mat, batch_size=batch_size,
        )
        results["transfer_geometry_diagnostics"][sc_key] = _matrix_geometry_stats(T_mat, T_pui)
        if mkey != "T_probes_ui_8":
            nm_key = f"normmatched__{mkey}"
            results["scenarios"][nm_key] = _eval_with_projected_test(
                model, normalizer, thresholds, class_names, X_te_8, Y_te,
                arm="strap", T_fwd=_fro_norm_match(T_mat, T_pui), batch_size=batch_size,
            )

    # 2. External cross-anatomy empirical stress matrices (raw, Frobenius norm-matched, row norm-matched)
    if ext_stress.kit_sim_T_emp_8 is not None:
        T_kit = ext_stress.kit_sim_T_emp_8
        results["scenarios"]["external__kit_sim_emp_8"] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=T_kit, batch_size=batch_size,
        )
        results["transfer_geometry_diagnostics"]["external__kit_sim_emp_8"] = _matrix_geometry_stats(T_kit, T_pui)
        results["scenarios"]["normmatched__kit_sim_emp_8"] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=_fro_norm_match(T_kit, T_pui), batch_size=batch_size,
        )
        results["scenarios"]["rowmatched__kit_sim_emp_8"] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=_row_norm_match(T_kit, T_pui), batch_size=batch_size,
        )
    if ext_stress.bratislava_T_emp_pooled_8 is not None:
        T_brat = ext_stress.bratislava_T_emp_pooled_8
        results["scenarios"]["external__bratislava_pooled_emp_8"] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=T_brat, batch_size=batch_size,
        )
        results["transfer_geometry_diagnostics"]["external__bratislava_pooled_emp_8"] = _matrix_geometry_stats(
            T_brat, T_pui
        )
        results["scenarios"]["normmatched__bratislava_pooled_emp_8"] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=_fro_norm_match(T_brat, T_pui), batch_size=batch_size,
        )
        results["scenarios"]["rowmatched__bratislava_pooled_emp_8"] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=_row_norm_match(T_brat, T_pui), batch_size=batch_size,
        )
    if ext_stress.bratislava_T_emp_lopo_8 is not None:
        lopo_aurocs: List[float] = []
        lopo_auprcs: List[float] = []
        lopo_sens95: List[float] = []
        nm_lopo_aurocs: List[float] = []
        nm_lopo_auprcs: List[float] = []
        nm_lopo_sens95: List[float] = []
        for f_i in range(ext_stress.bratislava_T_emp_lopo_8.shape[0]):
            T_f = ext_stress.bratislava_T_emp_lopo_8[f_i]
            m_f = _eval_with_projected_test(
                model, normalizer, thresholds, class_names, X_te_8, Y_te,
                arm="strap", T_fwd=T_f, batch_size=batch_size,
            )
            lopo_aurocs.append(float(m_f["macro_auroc"]))
            lopo_auprcs.append(float(m_f["macro_auprc"]))
            lopo_sens95.append(float(m_f["macro_sens_at_95_spec"]))

            m_nm = _eval_with_projected_test(
                model, normalizer, thresholds, class_names, X_te_8, Y_te,
                arm="strap", T_fwd=_fro_norm_match(T_f, T_pui), batch_size=batch_size,
            )
            nm_lopo_aurocs.append(float(m_nm["macro_auroc"]))
            nm_lopo_auprcs.append(float(m_nm["macro_auprc"]))
            nm_lopo_sens95.append(float(m_nm["macro_sens_at_95_spec"]))
        results["scenarios"]["external__bratislava_lopo_summary"] = {
            "macro_auroc_mean": round(float(np.mean(lopo_aurocs)), 5),
            "macro_auroc_std": round(float(np.std(lopo_aurocs)), 5),
            "macro_auroc_min": round(float(np.min(lopo_aurocs)), 5),
            "macro_auprc_mean": round(float(np.mean(lopo_auprcs)), 5),
            "macro_auprc_std": round(float(np.std(lopo_auprcs)), 5),
            "macro_auprc_min": round(float(np.min(lopo_auprcs)), 5),
            "macro_sens_at_95_spec_mean": round(float(np.mean(lopo_sens95)), 5),
            "per_fold_aurocs": lopo_aurocs,
            "per_fold_auprcs": lopo_auprcs,
        }
        results["scenarios"]["normmatched__bratislava_lopo_summary"] = {
            "macro_auroc_mean": round(float(np.mean(nm_lopo_aurocs)), 5),
            "macro_auroc_std": round(float(np.std(nm_lopo_aurocs)), 5),
            "macro_auroc_min": round(float(np.min(nm_lopo_aurocs)), 5),
            "macro_auprc_mean": round(float(np.mean(nm_lopo_auprcs)), 5),
            "macro_auprc_std": round(float(np.std(nm_lopo_auprcs)), 5),
            "macro_auprc_min": round(float(np.min(nm_lopo_auprcs)), 5),
            "macro_sens_at_95_spec_mean": round(float(np.mean(nm_lopo_sens95)), 5),
            "per_fold_aurocs": nm_lopo_aurocs,
            "per_fold_auprcs": nm_lopo_auprcs,
        }

    # 3. Mechanical slip scenarios (+/-0.5 cm and +/-1.0 cm)
    slip_aurocs: List[float] = []
    slip_auprcs: List[float] = []
    slip_sens95: List[float] = []
    for sc, smats in layout_data.slips.items():
        m_sc = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=smats["T_probes_ui_8"], batch_size=batch_size,
        )
        results["scenarios"][f"slip__{sc}"] = m_sc
        slip_aurocs.append(float(m_sc["macro_auroc"]))
        slip_auprcs.append(float(m_sc["macro_auprc"]))
        slip_sens95.append(float(m_sc["macro_sens_at_95_spec"]))
    if slip_aurocs:
        results["scenarios"]["slip__summary"] = {
            "macro_auroc_mean": round(float(np.mean(slip_aurocs)), 5),
            "macro_auroc_min": round(float(np.min(slip_aurocs)), 5),
            "macro_auprc_mean": round(float(np.mean(slip_auprcs)), 5),
            "macro_auprc_min": round(float(np.min(slip_auprcs)), 5),
            "macro_sens_at_95_spec_mean": round(float(np.mean(slip_sens95)), 5),
        }

    # 4. SO(3) Heart-axis tilt & global gain shifts
    for tag, (rx, ry, rz) in (
        ("tilt__pos12deg", (12.0, -8.0, 10.0)),
        ("tilt__neg12deg", (-12.0, 8.0, -10.0)),
    ):
        T_tilt = compute_tilted_transfer_matrix(
            T_pui, layout_data.L_strap_vent, layout_data.L_8_vent, rx, ry, rz
        )
        results["scenarios"][tag] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=T_tilt, batch_size=batch_size,
        )

    for g_tag, g_val in (("gain__0.7x", 0.7), ("gain__1.4x", 1.4)):
        results["scenarios"][g_tag] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=T_pui, gain_scalar=g_val, batch_size=batch_size,
        )

    # 5. Physical pre-referencing per-pad MIT-BIH nstdb noise sweep
    for snr in snr_levels:
        results["scenarios"][f"noise_per_pad__{int(snr)}dB"] = _eval_with_projected_test(
            model, normalizer, thresholds, class_names, X_te_8, Y_te,
            arm="strap", T_fwd=T_pui, noise_injector=noise_inj,
            R_ref=layout_data.R_ref, fs=fs, snr_db=float(snr), noise_mode="per_pad",
            batch_size=batch_size,
        )

    # 6. Optional Arm C1 zero-shot evaluation of the raw 8-lead clinical CNN on reconstructed strap signals
    if clinical_arm_c1_dir is not None and (clinical_arm_c1_dir / "best_model.pt").exists():
        c_ckpt = torch.load(clinical_arm_c1_dir / "best_model.pt", map_location=device, weights_only=False)
        c_model = build_model(
            arch=c_ckpt["arch"],
            in_channels=int(c_ckpt["in_channels"]),
            num_classes=int(c_ckpt["num_classes"]),
            fs=int(c_ckpt["fs"]),
            dropout=float(c_ckpt.get("dropout", 0.5)),
        ).to(device)
        c_model.load_state_dict(c_ckpt["model_state_dict"])
        c_norm = SignalNormalizer.load(clinical_arm_c1_dir / "normalizer.npz")
        c_thresh = np.load(clinical_arm_c1_dir / "val_thresholds.npy")
        results["scenarios"]["arm_c1_zeroshot__probes_inv"] = _eval_with_projected_test(
            c_model, c_norm, c_thresh, class_names, X_te_8, Y_te,
            arm="reconstructed_8", T_fwd=layout_data.T_probes_ui_8,
            T_inv=layout_data.T_probes_strap_to_8, batch_size=batch_size,
        )
        results["scenarios"]["arm_c1_zeroshot__fem_inv"] = _eval_with_projected_test(
            c_model, c_norm, c_thresh, class_names, X_te_8, Y_te,
            arm="reconstructed_8", T_fwd=layout_data.T_fem_8,
            T_inv=layout_data.T_strap_to_8, batch_size=batch_size,
        )

    out_path = run_dir / "stress_eval_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained strap checkpoint on Stage 3 stress tests.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Trained seed run directory.")
    parser.add_argument("--data-dir", type=Path, default=ML_ROOT / "data" / "ptbxl")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--clinical-c1-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    res = evaluate_checkpoint_stress_suite(
        run_dir=args.run_dir,
        data_dir=args.data_dir,
        bundle_dir=args.bundle_dir,
        clinical_arm_c1_dir=args.clinical_c1_dir,
        batch_size=args.batch_size,
    )
    print(f"Saved Stage 3 stress evaluation -> {args.run_dir / 'stress_eval_results.json'}")
    for k, v in res["scenarios"].items():
        auc = v.get("macro_auroc", v.get("macro_auroc_mean"))
        print(f"  {k}: macro_auroc={auc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
