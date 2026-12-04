"""PTB-XL label aggregation, patient-disjoint folds, normalizers, and PyTorch Datasets."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.transfer_ops import (
    NSTDBPadNoiseInjector,
    PhysicsAugmentConfig,
    PhysicsAugmentor,
    project_reconstructed_8,
    project_strap,
    select_single_lead,
)


INDEPENDENT_8_LEADS: Tuple[str, ...] = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
STANDARD_12_LEADS: Tuple[str, ...] = (
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)


def select_8_leads_from_wfdb(sig_12: np.ndarray, sig_names: Sequence[str]) -> np.ndarray:
    """Dynamically map WFDB signal channels by name into [I, II, V1, V2, V3, V4, V5, V6]."""
    norm_map = {str(nm).strip().upper(): idx for idx, nm in enumerate(sig_names)}
    indices: List[int] = []
    for lead in INDEPENDENT_8_LEADS:
        key = lead.upper()
        if key not in norm_map:
            raise KeyError(f"Required clinical lead {lead!r} missing from WFDB sig_name={sig_names}")
        indices.append(norm_map[key])
    return np.asarray(sig_12[indices], dtype=np.float32)


def aggregate_ptbxl_labels(
    db_df: pd.DataFrame,
    scp_df: pd.DataFrame,
    task: str = "superdiagnostic",
    min_likelihood: float = 0.0,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Aggregate PTB-XL SCP codes into multi-hot labels following Strodthoff et al. (2021).

    Returns ``(keep_mask, class_names, Y_multihot)`` where ``Y_multihot`` is filtered by ``keep_mask``.
    """
    task_key = task.strip().lower()
    if task_key not in ("superdiagnostic", "subdiagnostic", "rhythm", "all"):
        raise ValueError(f"Unsupported PTB-XL task {task!r}")

    scp_codes_parsed = db_df["scp_codes"].apply(
        lambda v: ast.literal_eval(v) if isinstance(v, str) else dict(v)
    )

    if task_key in ("superdiagnostic", "subdiagnostic"):
        diag_df = scp_df[scp_df["diagnostic"] == 1.0]
        col = "diagnostic_class" if task_key == "superdiagnostic" else "diagnostic_subclass"
        valid_codes = set(diag_df.index.astype(str))
        code_to_target = {
            str(code): str(val)
            for code, val in diag_df[col].items()
            if pd.notna(val) and str(val).strip() != ""
        }
    elif task_key == "rhythm":
        rhy_df = scp_df[scp_df["rhythm"] == 1.0]
        valid_codes = set(rhy_df.index.astype(str))
        code_to_target = {c: c for c in valid_codes}
    else:
        valid_codes = set(scp_df.index.astype(str))
        code_to_target = {c: c for c in valid_codes}

    per_record_targets: List[List[str]] = []
    all_targets = set()
    for code_dict in scp_codes_parsed:
        tgts = []
        for code, likelihood in code_dict.items():
            c_str = str(code)
            if c_str in valid_codes and float(likelihood) >= float(min_likelihood):
                t_name = code_to_target.get(c_str)
                if t_name is not None and t_name not in tgts:
                    tgts.append(t_name)
                    all_targets.add(t_name)
        per_record_targets.append(tgts)

    class_names = sorted(all_targets)
    cls_idx = {c: i for i, c in enumerate(class_names)}
    keep_mask = np.array([len(t) > 0 for t in per_record_targets], dtype=bool)
    Y = np.zeros((int(np.count_nonzero(keep_mask)), len(class_names)), dtype=np.float32)

    kept_rows = [tgts for tgts, keep in zip(per_record_targets, keep_mask) if keep]
    for r_i, tgts in enumerate(kept_rows):
        for t_name in tgts:
            Y[r_i, cls_idx[t_name]] = 1.0

    return keep_mask, class_names, Y


def verify_patient_disjoint_splits(
    patient_ids: np.ndarray,
    folds: np.ndarray,
    train_folds: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
    val_folds: Sequence[int] = (9,),
    test_folds: Sequence[int] = (10,),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx, test_idx) and assert strict patient disjointness."""
    tr_mask = np.isin(folds, list(train_folds))
    va_mask = np.isin(folds, list(val_folds))
    te_mask = np.isin(folds, list(test_folds))

    tr_pids = set(patient_ids[tr_mask].tolist())
    va_pids = set(patient_ids[va_mask].tolist())
    te_pids = set(patient_ids[te_mask].tolist())

    assert tr_pids.isdisjoint(va_pids), "Patient leakage detected between train and val splits!"
    assert tr_pids.isdisjoint(te_pids), "Patient leakage detected between train and test splits!"
    assert va_pids.isdisjoint(te_pids), "Patient leakage detected between val and test splits!"
    return np.flatnonzero(tr_mask), np.flatnonzero(va_mask), np.flatnonzero(te_mask)


@dataclass
class SignalNormalizer:
    """Preserves inter-channel amplitude physics unless shared-RMS ablation is requested."""

    mode: str = "train_channel_zscore"  # "train_channel_zscore" or "recording_shared_rms"
    mean: Optional[np.ndarray] = None   # (1, C, 1)
    std: Optional[np.ndarray] = None    # (1, C, 1)

    def fit(self, X: np.ndarray) -> "SignalNormalizer":
        """Fit per-channel statistics strictly on training split X of shape (N, C, T)."""
        if self.mode == "recording_shared_rms":
            return self
        if self.mode != "train_channel_zscore":
            raise ValueError(f"Unknown normalization mode {self.mode!r}")
        arr = np.asarray(X, dtype=np.float64)
        self.mean = arr.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self.std = np.maximum(arr.std(axis=(0, 2), keepdims=True), 1e-6).astype(np.float32)
        return self

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        """Normalize a single (C, T) tensor without destroying relative channel ratios."""
        arr = np.asarray(x, dtype=np.float32)
        if self.mode == "recording_shared_rms":
            # Scalar RMS across all channels jointly cancels global gain while preserving ratios
            rms = max(float(np.sqrt(np.mean(arr * arr))), 1e-6)
            return (arr / np.float32(rms)).astype(np.float32)
        assert self.mean is not None and self.std is not None, "SignalNormalizer must be fitted first"
        return ((arr - self.mean[0]) / self.std[0]).astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(
            path,
            mode=np.array([self.mode]),
            mean=self.mean if self.mean is not None else np.zeros((1, 1, 1), dtype=np.float32),
            std=self.std if self.std is not None else np.ones((1, 1, 1), dtype=np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> "SignalNormalizer":
        with np.load(path, allow_pickle=False) as d:
            mode = str(d["mode"][0])
            mean = np.array(d["mean"], dtype=np.float32)
            std = np.array(d["std"], dtype=np.float32)
        obj = cls(mode=mode)
        if mode == "train_channel_zscore":
            obj.mean = mean
            obj.std = std
        return obj


def load_ptbxl_cached_arrays(
    data_dir: Path,
    fs: int = 100,
    task: str = "superdiagnostic",
    use_12_leads: bool = False,
) -> Dict[str, Any]:
    """Load pre-cached PTB-XL arrays, aggregate task labels, and verify patient-disjoint folds."""
    data_dir = Path(data_dir)
    cache_dir = data_dir / "cache"
    arr_name = f"X_12_{fs}hz.npy" if use_12_leads else f"X_8_{fs}hz.npy"
    arr_path = cache_dir / arr_name
    meta_path = cache_dir / f"meta_{fs}hz.parquet"
    scp_path = data_dir / "scp_statements.csv"
    missing = [p for p in (arr_path, meta_path, scp_path) if not p.exists()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Pre-cached PTB-XL files missing ({missing_str}). "
            f"Run 'python setup_assets.py --ptbxl --ptbxl-fs {fs}' "
            f"(or 'python 05_ml_pipeline/src/datasets/download_ptbxl.py --data-dir {data_dir} --fs {fs}')."
        )

    X_all = np.load(arr_path, mmap_mode="r")
    meta_df = pd.read_parquet(meta_path)
    scp_df = pd.read_csv(scp_path, index_col=0)

    keep_mask, class_names, Y = aggregate_ptbxl_labels(meta_df, scp_df, task=task)
    X_kept = np.asarray(X_all[keep_mask], dtype=np.float32)
    pids = meta_df.loc[keep_mask, "patient_id"].to_numpy()
    folds = meta_df.loc[keep_mask, "strat_fold"].to_numpy()
    tr_idx, va_idx, te_idx = verify_patient_disjoint_splits(pids, folds)

    return {
        "X": X_kept,
        "Y": Y,
        "class_names": class_names,
        "train_idx": tr_idx,
        "val_idx": va_idx,
        "test_idx": te_idx,
        "patient_ids": pids,
        "folds": folds,
    }


def create_synthetic_ptbxl_cache(
    out_dir: Path,
    n_records: int = 120,
    fs: int = 100,
    seed: int = 123,
) -> Path:
    """Create a realistic synthetic PTB-XL-formatted directory + cache for CPU smoke tests."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    scp_rows = [
        ("NORM", 1.0, "NORM", "NORM", 0.0),
        ("IMI", 1.0, "MI", "IMI", 0.0),
        ("AMI", 1.0, "MI", "AMI", 0.0),
        ("NST_", 1.0, "STTC", "NST_", 0.0),
        ("CLBBB", 1.0, "CD", "CLBBB", 0.0),
        ("CRBBB", 1.0, "CD", "CRBBB", 0.0),
        ("1AVB", 1.0, "CD", "_AVB", 0.0),
        ("LVH", 1.0, "HYP", "LVH", 0.0),
        ("SR", 0.0, np.nan, np.nan, 1.0),
        ("AFIB", 0.0, np.nan, np.nan, 1.0),
        ("PVC", 0.0, np.nan, np.nan, 1.0),
    ]
    scp_df = pd.DataFrame(
        scp_rows,
        columns=["code", "diagnostic", "diagnostic_class", "diagnostic_subclass", "rhythm"],
    ).set_index("code")
    scp_df.to_csv(out_dir / "scp_statements.csv")

    n_samples = fs * 10
    t = np.arange(n_samples, dtype=np.float32) / float(fs)
    X_8 = np.zeros((n_records, 8, n_samples), dtype=np.float32)
    X_12 = np.zeros((n_records, 12, n_samples), dtype=np.float32)

    # Distinct 8-lead dipole prototypes per superclass so CNNs learn genuine spatial signals
    diag_codes = ["NORM", "IMI", "AMI", "NST_", "CLBBB", "CRBBB", "1AVB", "LVH"]
    lead_patterns = {
        "NORM": np.array([0.8, 0.9, -0.5, -0.2, 0.3, 0.7, 0.9, 0.7], dtype=np.float32),
        "IMI": np.array([0.3, -0.8, -0.3, 0.1, 0.4, 0.5, 0.4, 0.3], dtype=np.float32),
        "AMI": np.array([0.5, 0.4, -0.9, -0.8, 0.8, 0.9, 0.5, 0.2], dtype=np.float32),
        "NST_": np.array([0.4, 0.5, -0.2, -0.3, -0.4, -0.5, -0.4, -0.3], dtype=np.float32),
        "CLBBB": np.array([0.9, 0.2, -1.1, -0.9, -0.4, 0.5, 1.0, 1.0], dtype=np.float32),
        "CRBBB": np.array([-0.5, 0.4, 0.9, 0.6, 0.2, 0.1, -0.2, -0.3], dtype=np.float32),
        "1AVB": np.array([0.6, 0.8, -0.3, 0.0, 0.3, 0.5, 0.6, 0.5], dtype=np.float32),
        "LVH": np.array([1.2, 0.9, -1.0, -0.6, 0.2, 0.9, 1.3, 1.2], dtype=np.float32),
    }

    records_meta = []
    folds_cycle = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    for i in range(n_records):
        fold = folds_cycle[i % len(folds_cycle)]
        pid = 1000 + i  # strictly 1 patient per record in synthetic split
        chosen = diag_codes[i % len(diag_codes)]
        rhy = "AFIB" if (i % 5 == 0) else "SR"
        scp_dict = {chosen: 100.0, rhy: 100.0}
        if i % 7 == 0:
            scp_dict["PVC"] = 100.0

        hr_hz = 1.15 + 0.15 * rng.normal()
        qrs_pulse = np.exp(-0.5 * ((np.sin(np.pi * hr_hz * t)) ** 2) / 0.03)
        t_wave = 0.35 * np.sin(2.0 * np.pi * hr_hz * t - 0.8)
        base = (qrs_pulse + t_wave).astype(np.float32)
        if chosen in ("CLBBB", "CRBBB"):
            base = (base + 0.35 * np.sin(6.0 * np.pi * hr_hz * t)).astype(np.float32)
        if rhy == "AFIB":
            base = (base + 0.12 * np.sin(2.0 * np.pi * 6.5 * t)).astype(np.float32)

        x8 = lead_patterns[chosen][:, None] * base[None, :] + 0.05 * rng.normal(
            size=(8, n_samples)
        ).astype(np.float32)
        X_8[i] = x8
        # Fill 12 leads consistently
        X_12[i, 0] = x8[0]
        X_12[i, 1] = x8[1]
        X_12[i, 2] = x8[1] - x8[0]
        X_12[i, 3] = -0.5 * (x8[0] + x8[1])
        X_12[i, 4] = x8[0] - 0.5 * x8[1]
        X_12[i, 5] = x8[1] - 0.5 * x8[0]
        X_12[i, 6:] = x8[2:]

        records_meta.append(
            {
                "ecg_id": i + 1,
                "patient_id": float(pid),
                "strat_fold": fold,
                "scp_codes": repr(scp_dict),
                "filename_lr": f"records100/00000/{i+1:05d}_lr",
                "filename_hr": f"records500/00000/{i+1:05d}_hr",
            }
        )

    meta_df = pd.DataFrame(records_meta).set_index("ecg_id")
    meta_df.to_csv(out_dir / "ptbxl_database.csv")
    meta_df[["patient_id", "strat_fold", "scp_codes", "filename_lr", "filename_hr"]].to_parquet(
        cache_dir / f"meta_{fs}hz.parquet"
    )
    np.save(cache_dir / f"X_8_{fs}hz.npy", X_8)
    np.save(cache_dir / f"X_12_{fs}hz.npy", X_12)
    return out_dir


class PTBXLDataset(Dataset):
    """PyTorch Dataset projecting 8-lead clinical signals into the target arm on the fly."""

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        arm: str,
        normalizer: SignalNormalizer,
        T_fwd: Optional[np.ndarray] = None,
        T_inv: Optional[np.ndarray] = None,
        augmentor: Optional[PhysicsAugmentor] = None,
        seed: int = 42,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float32)
        self.Y = np.asarray(Y, dtype=np.float32)
        self.arm = arm
        self.normalizer = normalizer
        self.T_fwd = T_fwd
        self.T_inv = T_inv
        self.augmentor = augmentor
        self.base_seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def project_clean(self, x: np.ndarray) -> np.ndarray:
        if self.arm in ("clinical_8", "clinical_12"):
            return np.asarray(x, dtype=np.float32)
        if self.arm == "clinical_lead_I":
            return select_single_lead(x, mode="lead_I")
        if self.arm == "strap":
            assert self.T_fwd is not None
            return project_strap(x, self.T_fwd)
        if self.arm == "reconstructed_8":
            assert self.T_fwd is not None and self.T_inv is not None
            return project_reconstructed_8(x, self.T_fwd, self.T_inv)
        if self.arm == "best_strap_ch":
            assert self.T_fwd is not None
            return select_single_lead(x, mode="best_strap_ch", T_fwd=self.T_fwd)
        raise ValueError(f"Unsupported arm {self.arm!r}")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_raw = self.X[idx]
        if self.augmentor is not None and self.augmentor.cfg.enabled:
            rng = np.random.default_rng(self.base_seed + self._epoch * 1_000_003 + idx)
            sig = self.augmentor.transform_sample(x_raw, rng=rng, arm=self.arm)
        else:
            sig = self.project_clean(x_raw)
        sig_norm = self.normalizer.transform_one(sig)
        return torch.from_numpy(np.ascontiguousarray(sig_norm)), torch.from_numpy(self.Y[idx])
