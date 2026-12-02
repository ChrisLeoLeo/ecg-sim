"""Config-driven PyTorch trainer for PTB-XL clinical vs. chest-strap validation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.datasets.ptbxl import (  # noqa: E402
    PTBXLDataset,
    SignalNormalizer,
    create_synthetic_ptbxl_cache,
    load_ptbxl_cached_arrays,
)
from src.metrics import evaluate_multilabel_predictions, tune_f1_thresholds  # noqa: E402
from src.models.factory import build_model, count_parameters  # noqa: E402
from src.transfer_ops import (  # noqa: E402
    DEFAULT_BUNDLE_DIR,
    DEFAULT_NSTDB_DIR,
    NSTDBPadNoiseInjector,
    PhysicsAugmentConfig,
    PhysicsAugmentor,
    TransferBundle,
    project_reconstructed_8,
    project_strap,
    select_single_lead,
)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_amp_dtype(device: torch.device) -> torch.dtype:
    """Use BF16 only when natively supported in hardware (Ampere+ sm_80); use FP16 on Volta/Turing."""
    if device.type != "cuda":
        return torch.float32
    try:
        native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8
    return torch.bfloat16 if native_bf16 else torch.float16


def resolve_arm_channels(arm: str, layout_n_channels: int = 4) -> int:
    if arm == "clinical_8" or arm == "reconstructed_8":
        return 8
    if arm == "clinical_12":
        return 12
    if arm in ("clinical_lead_I", "best_strap_ch"):
        return 1
    if arm == "strap":
        return int(layout_n_channels)
    raise ValueError(f"Unsupported arm {arm!r}")


def _project_array_for_fit(
    X: np.ndarray,
    arm: str,
    T_fwd: Optional[np.ndarray],
    T_inv: Optional[np.ndarray],
) -> np.ndarray:
    if arm in ("clinical_8", "clinical_12"):
        return X
    if arm == "clinical_lead_I":
        return select_single_lead(X, mode="lead_I")
    if arm == "strap":
        assert T_fwd is not None
        return project_strap(X, T_fwd)
    if arm == "reconstructed_8":
        assert T_fwd is not None and T_inv is not None
        return project_reconstructed_8(X, T_fwd, T_inv)
    if arm == "best_strap_ch":
        assert T_fwd is not None
        return select_single_lead(X, mode="best_strap_ch", T_fwd=T_fwd)
    raise ValueError(f"Unsupported arm {arm!r}")


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: List[np.ndarray] = []
    ps: List[np.ndarray] = []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            logits = model(xb)
            probs = torch.sigmoid(logits)
        ps.append(probs.float().cpu().numpy())
        ys.append(yb.numpy())
    return np.vstack(ys), np.vstack(ps)


def train_single_run(
    cfg: Dict[str, Any],
    seed: int,
    run_dir: Path,
    preloaded_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train one model seed and evaluate cleanly on validation fold 9 and test fold 10."""
    t0 = time.perf_counter()
    set_global_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    fs = int(cfg.get("fs", 100))
    task = str(cfg.get("task", "superdiagnostic"))
    arm = str(cfg.get("arm", "strap"))
    arch = str(cfg.get("arch", "xresnet1d18"))
    layout_id = str(cfg.get("layout_id", "5pad_bipolar_tree_balanced"))
    matrix_key = str(cfg.get("matrix_key", "T_probes_ui_8"))
    inverse_matrix_key = str(cfg.get("inverse_matrix_key", "T_probes_strap_to_8"))
    norm_mode = str(cfg.get("normalization", "train_channel_zscore"))
    epochs = int(cfg.get("epochs", 40))
    batch_size = int(cfg.get("batch_size", 128))
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-2))
    dropout = float(cfg.get("dropout", 0.5))
    num_workers = int(cfg.get("num_workers", 0))

    bundle_dir = Path(cfg.get("bundle_dir", DEFAULT_BUNDLE_DIR))
    bundle = TransferBundle(bundle_dir)
    layout_data = bundle.load_layout(layout_id) if arm in ("strap", "reconstructed_8", "best_strap_ch") else None
    T_fwd = layout_data.get_matrix(matrix_key) if layout_data is not None else None
    T_inv = layout_data.get_inverse_matrix(inverse_matrix_key) if layout_data is not None else None

    if preloaded_data is None:
        data_dir = Path(cfg.get("data_dir", ML_ROOT / "data" / "ptbxl"))
        if cfg.get("use_synthetic_mock", False) and not (data_dir / "cache" / f"X_8_{fs}hz.npy").exists():
            create_synthetic_ptbxl_cache(data_dir, n_records=int(cfg.get("mock_records", 120)), fs=fs)
        data = load_ptbxl_cached_arrays(
            data_dir=data_dir, fs=fs, task=task, use_12_leads=(arm == "clinical_12")
        )
    else:
        data = preloaded_data

    X_all, Y_all = data["X"], data["Y"]
    class_names: List[str] = list(data["class_names"])
    tr_idx, va_idx, te_idx = data["train_idx"], data["val_idx"], data["test_idx"]

    X_tr, Y_tr = X_all[tr_idx], Y_all[tr_idx]
    X_va, Y_va = X_all[va_idx], Y_all[va_idx]
    X_te, Y_te = X_all[te_idx], Y_all[te_idx]

    # Fit normalizer strictly on training fold 1-8 projected signals
    X_tr_proj = _project_array_for_fit(X_tr, arm=arm, T_fwd=T_fwd, T_inv=T_inv)
    normalizer = SignalNormalizer(mode=norm_mode).fit(X_tr_proj)
    del X_tr_proj

    aug_dict = cfg.get("augment", {})
    aug_cfg = PhysicsAugmentConfig(
        enabled=bool(aug_dict.get("enabled", False)),
        slip_prob=float(aug_dict.get("slip_prob", 0.7)),
        tilt_prob=float(aug_dict.get("tilt_prob", 0.7)),
        max_tilt_deg=float(aug_dict.get("max_tilt_deg", 12.0)),
        gain_prob=float(aug_dict.get("gain_prob", 0.8)),
        gain_range=tuple(aug_dict.get("gain_range", (0.65, 1.45))),
        noise_prob=float(aug_dict.get("noise_prob", 0.75)),
        snr_db_range=tuple(aug_dict.get("snr_db_range", (6.0, 24.0))),
        noise_mode=str(aug_dict.get("noise_mode", "per_pad")),
    )
    noise_inj = None
    if aug_cfg.enabled and aug_cfg.noise_prob > 0.0:
        nstdb_dir = Path(cfg.get("nstdb_dir", DEFAULT_NSTDB_DIR))
        noise_inj = NSTDBPadNoiseInjector(nstdb_dir)

    augmentor = PhysicsAugmentor(
        layout_data=layout_data,
        base_matrix_key=matrix_key,
        cfg=aug_cfg,
        noise_injector=noise_inj,
        fs=fs,
    )

    ds_tr = PTBXLDataset(
        X_tr, Y_tr, arm=arm, normalizer=normalizer, T_fwd=T_fwd, T_inv=T_inv, augmentor=augmentor, seed=seed
    )
    ds_va = PTBXLDataset(
        X_va, Y_va, arm=arm, normalizer=normalizer, T_fwd=T_fwd, T_inv=T_inv, augmentor=None, seed=seed
    )
    ds_te = PTBXLDataset(
        X_te, Y_te, arm=arm, normalizer=normalizer, T_fwd=T_fwd, T_inv=T_inv, augmentor=None, seed=seed
    )

    dl_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0 and not aug_cfg.enabled),
    )
    dl_va = DataLoader(
        ds_va,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    dl_te = DataLoader(
        ds_te,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )

    in_channels = resolve_arm_channels(arm, layout_data.n_channels if layout_data is not None else 4)
    model = build_model(arch=arch, in_channels=in_channels, num_classes=len(class_names), fs=fs, dropout=dropout)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    use_amp = device.type == "cuda"
    amp_dtype = select_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(len(dl_tr), 1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch
    )

    best_val_auc = -1.0
    best_epoch = -1
    ckpt_path = run_dir / "best_model.pt"
    history_path = run_dir / "history.jsonl"
    history_lines: List[str] = []

    for epoch in range(1, epochs + 1):
        ds_tr.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                logits = model(xb)
                loss = criterion(logits, yb)
            scale_before = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if (not scaler.is_enabled()) or (scaler.get_scale() >= scale_before):
                scheduler.step()
            loss_sum += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)

        y_va_true, y_va_prob = predict_probabilities(model, dl_va, device, use_amp=use_amp, amp_dtype=amp_dtype)
        val_m = evaluate_multilabel_predictions(y_va_true, y_va_prob, class_names=class_names)
        val_auc = float(val_m["macro_auroc"])
        rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(n_seen, 1), 5),
            "val_macro_auroc": val_auc,
            "val_macro_auprc": float(val_m["macro_auprc"]),
        }
        history_lines.append(json.dumps(rec))
        if val_auc >= best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": arch,
                    "in_channels": in_channels,
                    "num_classes": len(class_names),
                    "class_names": class_names,
                    "fs": fs,
                    "dropout": dropout,
                    "best_epoch": best_epoch,
                    "best_val_macro_auroc": best_val_auc,
                },
                ckpt_path,
            )
        if epoch == 1 or (epoch % 5 == 0) or epoch == epochs:
            print(
                f"  [{cfg.get('name', arm)} | seed={seed} | {amp_dtype}] "
                f"ep {epoch:02d}/{epochs} loss={rec['train_loss']:.4f} "
                f"val_auroc={val_auc:.4f} (best={best_val_auc:.4f}@{best_epoch}) "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    history_path.write_text("\n".join(history_lines) + "\n", encoding="utf-8")

    # Reload best val checkpoint, tune F1 thresholds on val fold 9, evaluate frozen on test fold 10
    best_state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    y_va_true, y_va_prob = predict_probabilities(model, dl_va, device, use_amp=use_amp, amp_dtype=amp_dtype)
    val_thresholds = tune_f1_thresholds(y_va_true, y_va_prob)
    val_final = evaluate_multilabel_predictions(
        y_va_true, y_va_prob, class_names=class_names, thresholds=val_thresholds
    )

    y_te_true, y_te_prob = predict_probabilities(model, dl_te, device, use_amp=use_amp, amp_dtype=amp_dtype)
    test_final = evaluate_multilabel_predictions(
        y_te_true, y_te_prob, class_names=class_names, thresholds=val_thresholds
    )

    normalizer.save(run_dir / "normalizer.npz")
    np.save(run_dir / "val_thresholds.npy", val_thresholds)
    np.savez(run_dir / "test_probs.npz", y_true=y_te_true, y_prob=y_te_prob)

    resolved = dict(cfg)
    resolved.update(
        {
            "seed": seed,
            "in_channels": in_channels,
            "num_classes": len(class_names),
            "class_names": class_names,
            "n_params": count_parameters(model),
            "best_epoch": best_epoch,
            "device": str(device),
            "amp_dtype": str(amp_dtype),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    )
    (run_dir / "config_resolved.json").write_text(
        json.dumps(resolved, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "seed": seed,
        "arm": arm,
        "arch": arch,
        "layout_id": layout_id,
        "matrix_key": matrix_key,
        "normalization": norm_mode,
        "augment_enabled": aug_cfg.enabled,
        "fs": fs,
        "task": task,
        "in_channels": in_channels,
        "n_params": resolved["n_params"],
        "best_epoch": best_epoch,
        "elapsed_s": resolved["elapsed_s"],
        "val": val_final,
        "test": test_final,
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def train_from_config(cfg: Dict[str, Any], output_dir: Path, seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    seed_list = list(seeds) if seeds is not None else [int(s) for s in cfg.get("seeds", [42])]
    seed_summaries: List[Dict[str, Any]] = []
    for seed in seed_list:
        s_dir = output_dir / f"seed_{seed}"
        res = train_single_run(cfg, seed=seed, run_dir=s_dir)
        seed_summaries.append(res)
        print(
            f"[{cfg.get('name', cfg.get('arm'))} | seed={seed}] "
            f"test_macro_auroc={res['test']['macro_auroc']:.4f}, "
            f"test_macro_auprc={res['test']['macro_auprc']:.4f}, "
            f"test_sens95={res['test']['macro_sens_at_95_spec']:.4f}, "
            f"test_macro_f1={res['test']['macro_f1']:.4f}, "
            f"brier={res['test']['brier_score']:.4f}, "
            f"ece={res['test']['ece']:.4f}, "
            f"elapsed={res['elapsed_s']:.1f}s"
        )

    class_names = list(seed_summaries[0]["test"]["per_class_auroc"].keys())
    per_class_summary: Dict[str, Dict[str, Optional[float]]] = {}
    for cname in class_names:
        c_row: Dict[str, Optional[float]] = {}
        for out_prefix, src_key in (
            ("auroc", "per_class_auroc"),
            ("auprc", "per_class_auprc"),
            ("sens95", "per_class_sens_at_95_spec"),
            ("f1", "per_class_f1"),
        ):
            vals = [s["test"][src_key].get(cname) for s in seed_summaries if s["test"][src_key].get(cname) is not None]
            if vals:
                c_row[f"{out_prefix}_mean"] = round(float(np.mean(vals)), 5)
                c_row[f"{out_prefix}_std"] = round(float(np.std(vals)), 5)
            else:
                c_row[f"{out_prefix}_mean"] = None
                c_row[f"{out_prefix}_std"] = None
        per_class_summary[cname] = c_row

    agg: Dict[str, Any] = {
        "name": cfg.get("name", output_dir.name),
        "config": cfg,
        "seeds": seed_list,
        "n_params": seed_summaries[0]["n_params"],
        "in_channels": seed_summaries[0]["in_channels"],
        "class_names": class_names,
    }
    for test_key in (
        "macro_auroc",
        "macro_auprc",
        "macro_sens_at_95_spec",
        "macro_f1",
        "brier_score",
        "ece",
    ):
        vals = [float(s["test"][test_key]) for s in seed_summaries]
        agg[f"test_{test_key}_mean"] = round(float(np.mean(vals)), 5)
        agg[f"test_{test_key}_std"] = round(float(np.std(vals)), 5)
    agg["per_class_test_summary"] = per_class_summary
    agg["per_seed"] = seed_summaries

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "aggregate_metrics.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return agg


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PTB-XL CNN experiment from YAML config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML experiment config.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seed list.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = args.output_dir or (ML_ROOT / "results" / "runs" / args.config.stem)
    train_from_config(cfg, output_dir=out_dir, seeds=args.seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
