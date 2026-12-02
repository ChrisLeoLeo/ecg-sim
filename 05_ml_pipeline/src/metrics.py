"""Multi-label ECG evaluation metrics, val-threshold tuning, and paired bootstrap CIs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error averaged across (sample, class) predictions."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(yt), 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 == 1.0:
            mask = (yp >= b0) & (yp <= b1)
        else:
            mask = (yp >= b0) & (yp < b1)
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            continue
        acc = float(yt[mask].mean())
        conf = float(yp[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def sensitivity_at_specificity(
    y_true_col: np.ndarray,
    y_prob_col: np.ndarray,
    target_spec: float = 0.95,
) -> float:
    """Return max achievable sensitivity at specificity >= target_spec for one binary class."""
    yt = np.asarray(y_true_col, dtype=np.int32)
    yp = np.asarray(y_prob_col, dtype=np.float64)
    pos_mask = yt == 1
    neg_mask = yt == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        return float("nan")
    neg_probs = np.sort(yp[neg_mask])
    # Threshold at target_spec quantile of negatives
    q_idx = min(int(np.ceil(target_spec * len(neg_probs))) - 1, len(neg_probs) - 1)
    thresh = float(neg_probs[max(q_idx, 0)])
    return float(np.mean(yp[pos_mask] >= thresh))


def tune_f1_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Optimize per-class F1 thresholds strictly on validation fold 9."""
    if grid is None:
        grid = np.linspace(0.05, 0.90, 18)
    n_classes = y_true.shape[1]
    thresholds = np.full(n_classes, 0.5, dtype=np.float32)
    for c in range(n_classes):
        yt_c = y_true[:, c]
        if np.sum(yt_c) == 0:
            continue
        best_th = 0.5
        best_f1 = -1.0
        for th in grid:
            pred_c = (y_prob[:, c] >= th).astype(np.int32)
            score = float(f1_score(yt_c, pred_c, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_th = float(th)
        thresholds[c] = np.float32(best_th)
    return thresholds


def evaluate_multilabel_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute macro/per-class AUROC, AUPRC, Sens@95%Spec, F1, Brier, and ECE."""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n_classes = yt.shape[1]
    if thresholds is None:
        thresholds = np.full(n_classes, 0.5, dtype=np.float32)

    per_class_auroc: Dict[str, Optional[float]] = {}
    per_class_auprc: Dict[str, Optional[float]] = {}
    per_class_sens95: Dict[str, Optional[float]] = {}
    per_class_f1: Dict[str, float] = {}
    valid_aurocs: List[float] = []
    valid_auprcs: List[float] = []
    valid_sens95: List[float] = []
    valid_f1s: List[float] = []

    for c, cname in enumerate(class_names):
        yc = yt[:, c]
        pc = yp[:, c]
        n_pos = int(np.sum(yc == 1))
        n_neg = int(np.sum(yc == 0))
        if n_pos > 0 and n_neg > 0:
            auc = float(roc_auc_score(yc, pc))
            ap = float(average_precision_score(yc, pc))
            s95 = sensitivity_at_specificity(yc, pc, target_spec=0.95)
            per_class_auroc[cname] = round(auc, 5)
            per_class_auprc[cname] = round(ap, 5)
            per_class_sens95[cname] = round(s95, 5)
            valid_aurocs.append(auc)
            valid_auprcs.append(ap)
            if not np.isnan(s95):
                valid_sens95.append(s95)
        else:
            per_class_auroc[cname] = None
            per_class_auprc[cname] = None
            per_class_sens95[cname] = None

        f1_c = float(f1_score(yc, (pc >= float(thresholds[c])).astype(np.int32), zero_division=0))
        per_class_f1[cname] = round(f1_c, 5)
        if n_pos > 0:
            valid_f1s.append(f1_c)

    brier = float(np.mean((yp - yt) ** 2))
    ece = compute_ece(yt, yp, n_bins=10)

    return {
        "macro_auroc": round(float(np.mean(valid_aurocs)), 5) if valid_aurocs else 0.0,
        "macro_auprc": round(float(np.mean(valid_auprcs)), 5) if valid_auprcs else 0.0,
        "macro_sens_at_95_spec": round(float(np.mean(valid_sens95)), 5) if valid_sens95 else 0.0,
        "macro_f1": round(float(np.mean(valid_f1s)), 5) if valid_f1s else 0.0,
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "n_valid_auroc_classes": len(valid_aurocs),
        "per_class_auroc": per_class_auroc,
        "per_class_auprc": per_class_auprc,
        "per_class_sens_at_95_spec": per_class_sens95,
        "per_class_f1": per_class_f1,
    }


def paired_bootstrap_auroc_diff(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for macro-AUROC(B) - macro-AUROC(A) on test fold 10."""
    yt = np.asarray(y_true, dtype=np.int32)
    pa = np.asarray(y_prob_a, dtype=np.float64)
    pb = np.asarray(y_prob_b, dtype=np.float64)
    n_samples, n_classes = yt.shape
    rng = np.random.default_rng(seed)

    def _macro_auc(idx: np.ndarray) -> float:
        ys = yt[idx]
        pas = pa[idx]
        pbs = pb[idx]
        diffs: List[float] = []
        for c in range(n_classes):
            yc = ys[:, c]
            pos = np.sum(yc == 1)
            if 0 < pos < len(yc):
                diffs.append(float(roc_auc_score(yc, pbs[:, c]) - roc_auc_score(yc, pas[:, c])))
        return float(np.mean(diffs)) if diffs else 0.0

    point_diff = _macro_auc(np.arange(n_samples))
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_samples, size=n_samples)
        boot_diffs[b] = _macro_auc(idx)

    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "delta_macro_auroc_b_minus_a": round(float(point_diff), 5),
        "boot_mean_delta": round(float(np.mean(boot_diffs)), 5),
        "ci95_low": round(float(ci_lo), 5),
        "ci95_high": round(float(ci_hi), 5),
    }


def paired_bootstrap_metrics_diff(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% CIs for macro AUROC, AUPRC, and Sens@95%Spec differences (B - A)."""
    yt = np.asarray(y_true, dtype=np.int32)
    pa = np.asarray(y_prob_a, dtype=np.float64)
    pb = np.asarray(y_prob_b, dtype=np.float64)
    n_samples, n_classes = yt.shape
    rng = np.random.default_rng(seed)

    def _macro_diffs(idx: np.ndarray) -> Tuple[float, float, float]:
        ys = yt[idx]
        pas = pa[idx]
        pbs = pb[idx]
        d_auc: List[float] = []
        d_ap: List[float] = []
        d_s95: List[float] = []
        for c in range(n_classes):
            yc = ys[:, c]
            pos = int(np.sum(yc == 1))
            if 0 < pos < len(yc):
                d_auc.append(float(roc_auc_score(yc, pbs[:, c]) - roc_auc_score(yc, pas[:, c])))
                d_ap.append(float(average_precision_score(yc, pbs[:, c]) - average_precision_score(yc, pas[:, c])))
                s_b = sensitivity_at_specificity(yc, pbs[:, c], target_spec=0.95)
                s_a = sensitivity_at_specificity(yc, pas[:, c], target_spec=0.95)
                if not (np.isnan(s_b) or np.isnan(s_a)):
                    d_s95.append(float(s_b - s_a))
        return (
            float(np.mean(d_auc)) if d_auc else 0.0,
            float(np.mean(d_ap)) if d_ap else 0.0,
            float(np.mean(d_s95)) if d_s95 else 0.0,
        )

    pt_auc, pt_ap, pt_s95 = _macro_diffs(np.arange(n_samples))
    boot_auc = np.empty(n_boot, dtype=np.float64)
    boot_ap = np.empty(n_boot, dtype=np.float64)
    boot_s95 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_samples, size=n_samples)
        boot_auc[b], boot_ap[b], boot_s95[b] = _macro_diffs(idx)

    auc_lo, auc_hi = np.percentile(boot_auc, [2.5, 97.5])
    ap_lo, ap_hi = np.percentile(boot_ap, [2.5, 97.5])
    s95_lo, s95_hi = np.percentile(boot_s95, [2.5, 97.5])
    return {
        "delta_macro_auroc_b_minus_a": round(float(pt_auc), 5),
        "boot_mean_delta": round(float(np.mean(boot_auc)), 5),
        "ci95_low": round(float(auc_lo), 5),
        "ci95_high": round(float(auc_hi), 5),
        "auroc_ci95_low": round(float(auc_lo), 5),
        "auroc_ci95_high": round(float(auc_hi), 5),
        "delta_macro_auprc_b_minus_a": round(float(pt_ap), 5),
        "auprc_ci95_low": round(float(ap_lo), 5),
        "auprc_ci95_high": round(float(ap_hi), 5),
        "delta_macro_sens95_b_minus_a": round(float(pt_s95), 5),
        "sens95_ci95_low": round(float(s95_lo), 5),
        "sens95_ci95_high": round(float(s95_hi), 5),
    }
