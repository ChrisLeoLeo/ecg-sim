"""Orchestrate multi-arm PTB-XL experiments, Stage 3 stress tests, bootstrap CIs, and Markdown/PNG reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.eval_suite import evaluate_checkpoint_stress_suite  # noqa: E402
from src.metrics import paired_bootstrap_metrics_diff  # noqa: E402
from src.train import train_from_config  # noqa: E402
from src.transfer_ops import DEFAULT_BUNDLE_DIR, DEFAULT_NSTDB_DIR  # noqa: E402


def _plot_summary_figures(
    exp_aggs: List[Dict[str, Any]],
    stress_results: Dict[str, Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # 1. Multi-metric grouped bar chart of Test Fold 10 metrics across experimental arms
    fig, ax = plt.subplots(figsize=(max(10.5, 2.8 * len(exp_aggs) + 3.5), 5.2), dpi=160)
    names = [e["name"] for e in exp_aggs]
    metric_specs = [
        ("test_macro_auroc_mean", "test_macro_auroc_std", "Macro-AUROC", "#2b8cbe"),
        ("test_macro_auprc_mean", "test_macro_auprc_std", "Macro-AUPRC", "#1b9e77"),
        ("test_macro_f1_mean", "test_macro_f1_std", "Macro-F1", "#7570b3"),
        ("test_macro_sens_at_95_spec_mean", "test_macro_sens_at_95_spec_std", "Sens@95%Spec", "#d95f02"),
    ]
    n_metrics = len(metric_specs)
    x = np.arange(len(names))
    bar_w = min(0.18, 0.78 / n_metrics)
    for m_idx, (m_key, s_key, label, color) in enumerate(metric_specs):
        means = [float(e.get(m_key, 0.0)) for e in exp_aggs]
        stds = [float(e.get(s_key, 0.0)) for e in exp_aggs]
        offset = (m_idx - 0.5 * (n_metrics - 1)) * bar_w
        bars = ax.bar(x + offset, means, width=bar_w, yerr=stds, capsize=3, color=color, alpha=0.90, label=label)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.014, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=16 if len(names) > 2 else 0, ha="right" if len(names) > 2 else "center", fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Test Score (Fold 10)")
    ax.set_title("PTB-XL Fold 10 Comparison: Multi-Metric Discrimination & Operating-Point Performance")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=n_metrics, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=True, fontsize=8.5)
    fig.tight_layout()
    p1 = out_dir / "auroc_arms_comparison.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # 2. 2x2 Noise & Cross-Anatomy Stress Curve (Macro-AUROC top row, Macro-AUPRC bottom row)
    if stress_results:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)
        snrs = [24, 18, 12, 6]
        stress_keys = [
            ("physics__T_probes_ui_8", "Clean T_probes,8"),
            ("physics__T_probes_loro_8", "T_probes,loro"),
            ("physics__T_fem_8", "T_fem,8"),
            ("physics__T_dipole_8", "T_dipole,8"),
            ("external__kit_sim_emp_8", "KIT Fine-FEM"),
            ("external__bratislava_pooled_emp_8", "Bratislava (13 Humans)"),
        ]
        width = min(0.36, 0.72 / max(len(stress_results), 1))
        idx = np.arange(len(stress_keys))

        for row_i, (m_field, row_title) in enumerate((("macro_auroc", "Test Macro-AUROC"), ("macro_auprc", "Test Macro-AUPRC"))):
            ax_snr = axes[row_i, 0]
            ax_bar = axes[row_i, 1]
            for m_i, (label, sres) in enumerate(stress_results.items()):
                sc = sres["scenarios"]
                y_snr = [sc[f"noise_per_pad__{s}dB"][m_field] for s in snrs if f"noise_per_pad__{s}dB" in sc]
                if len(y_snr) == len(snrs):
                    ax_snr.plot(snrs, y_snr, marker="o", lw=2, label=label)
                vals = [sc[k][m_field] if k in sc else np.nan for k, _ in stress_keys]
                offset = (m_i - 0.5 * (len(stress_results) - 1)) * width
                bars = ax_bar.bar(idx + offset, vals, width=width, label=label, alpha=0.88)
                for b, v in zip(bars, vals):
                    if np.isfinite(v):
                        ax_bar.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

            ax_snr.invert_xaxis()
            ax_snr.set_xlabel("Per-Pad MIT-BIH nstdb SNR (dB)")
            ax_snr.set_ylabel(row_title)
            ax_snr.set_title(f"Per-Pad Noise Robustness ({row_title})")
            ax_snr.grid(alpha=0.3)
            if ax_snr.get_legend_handles_labels()[0]:
                ax_snr.legend(fontsize=8)

            ax_bar.set_xticks(idx)
            ax_bar.set_xticklabels([lbl for _, lbl in stress_keys], rotation=20, ha="right", fontsize=8)
            ax_bar.set_ylim(0.0, 1.12)
            ax_bar.set_ylabel(row_title)
            ax_bar.set_title(f"Cross-Transfer & Cross-Anatomy Shift ({row_title})")
            ax_bar.grid(axis="y", alpha=0.3)
            if ax_bar.get_legend_handles_labels()[0]:
                ax_bar.legend(fontsize=8)

        fig.tight_layout()
        p2 = out_dir / "stress_noise_and_cross_anatomy.png"
        fig.savefig(p2)
        plt.close(fig)
        created.append(p2)

    return created


def run_matrix(matrix_cfg_path: Path, output_dir: Optional[Path] = None) -> Path:
    mcfg = yaml.safe_load(matrix_cfg_path.read_text(encoding="utf-8"))
    out_dir = output_dir or (ML_ROOT / "results" / "runs" / matrix_cfg_path.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    defaults = dict(mcfg.get("defaults", {}))
    experiments = mcfg["experiments"]
    exp_aggs: List[Dict[str, Any]] = []
    run_dirs_by_name: Dict[str, Path] = {}

    for exp in experiments:
        merged = dict(defaults)
        merged.update(exp)
        exp_name = str(merged["name"])
        exp_out = out_dir / exp_name
        agg = train_from_config(merged, output_dir=exp_out)
        exp_aggs.append(agg)
        run_dirs_by_name[exp_name] = exp_out

    # Paired bootstrap 95% CI relative to the reference arm (first clinical_8 experiment if present)
    ref_name = mcfg.get("reference_experiment")
    if ref_name is None and exp_aggs:
        ref_name = exp_aggs[0]["name"]

    def _load_mean_probs(exp_name: str, seed_list: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        y_true_arr: Optional[np.ndarray] = None
        probs_acc: List[np.ndarray] = []
        for sd in seed_list:
            z = np.load(run_dirs_by_name[exp_name] / f"seed_{sd}" / "test_probs.npz")
            if y_true_arr is None:
                y_true_arr = z["y_true"]
            probs_acc.append(np.asarray(z["y_prob"], dtype=np.float64))
        assert y_true_arr is not None
        return y_true_arr, np.mean(probs_acc, axis=0)

    bootstrap_vs_ref: Dict[str, Dict[str, float]] = {}
    if ref_name and ref_name in run_dirs_by_name:
        ref_agg = next(e for e in exp_aggs if e["name"] == ref_name)
        y_true_ref, y_prob_ref = _load_mean_probs(ref_name, ref_agg["seeds"])
        for agg in exp_aggs:
            nm = agg["name"]
            if nm == ref_name:
                continue
            _, y_prob_cand = _load_mean_probs(nm, agg["seeds"])
            bootstrap_vs_ref[nm] = paired_bootstrap_metrics_diff(
                y_true_ref, y_prob_ref, y_prob_cand, n_boot=int(mcfg.get("n_boot", 1000))
            )

    # Optional Stage 3 stress tests on designated strap runs
    stress_results: Dict[str, Dict[str, Any]] = {}
    for target_name in mcfg.get("stress_eval_experiments", []):
        if target_name not in run_dirs_by_name:
            continue
        agg = next(e for e in exp_aggs if e["name"] == target_name)
        s0 = agg["seeds"][0]
        c1_dir = None
        if ref_name and ref_name in run_dirs_by_name and target_name != ref_name:
            ref_agg = next(e for e in exp_aggs if e["name"] == ref_name)
            c1_seed = s0 if s0 in ref_agg["seeds"] else ref_agg["seeds"][0]
            c1_dir = run_dirs_by_name[ref_name] / f"seed_{c1_seed}"
        stress_results[target_name] = evaluate_checkpoint_stress_suite(
            run_dir=run_dirs_by_name[target_name] / f"seed_{s0}",
            data_dir=Path(defaults.get("data_dir", ML_ROOT / "data" / "ptbxl")),
            bundle_dir=Path(defaults.get("bundle_dir", DEFAULT_BUNDLE_DIR)),
            nstdb_dir=Path(defaults.get("nstdb_dir", DEFAULT_NSTDB_DIR)),
            clinical_arm_c1_dir=c1_dir,
            batch_size=int(defaults.get("batch_size", 128)),
        )

    figs = _plot_summary_figures(exp_aggs, stress_results, out_dir)

    def _fmt_mean_std(agg_d: Dict[str, Any], key: str) -> str:
        return f"{agg_d[f'test_{key}_mean']:.4f} ± {agg_d[f'test_{key}_std']:.4f}"

    def _fmt_opt(val: Optional[float]) -> str:
        return f"{float(val):.4f}" if val is not None else "—"

    # Write Markdown + JSON report
    md_lines = [
        f"# ML Pipeline Report: `{matrix_cfg_path.stem}`",
        "",
        "## 1. Test Fold 10 Comparison Across Arms",
        "",
        "| Experiment | Arm | Arch | `C_in` | Params | Macro-AUROC | Macro-AUPRC | Sens@95%Spec | Macro-F1 | Brier | ECE | ΔAUROC (95% CI) | ΔAUPRC (95% CI) |",
        "| :--- | :--- | :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for agg in exp_aggs:
        cfg = agg["config"]
        b = bootstrap_vs_ref.get(agg["name"])
        d_auc_str = (
            f"{b['delta_macro_auroc_b_minus_a']:+.4f} ([{b['auroc_ci95_low']:+.4f}, {b['auroc_ci95_high']:+.4f}])"
            if b
            else "*(Reference)*"
        )
        d_ap_str = (
            f"{b['delta_macro_auprc_b_minus_a']:+.4f} ([{b['auprc_ci95_low']:+.4f}, {b['auprc_ci95_high']:+.4f}])"
            if b
            else "*(Reference)*"
        )
        md_lines.append(
            f"| `{agg['name']}` | `{cfg.get('arm')}` | `{cfg.get('arch')}` | "
            f"{agg['in_channels']} | {agg['n_params']:,} | "
            f"{_fmt_mean_std(agg, 'macro_auroc')} | {_fmt_mean_std(agg, 'macro_auprc')} | "
            f"{_fmt_mean_std(agg, 'macro_sens_at_95_spec')} | {_fmt_mean_std(agg, 'macro_f1')} | "
            f"{_fmt_mean_std(agg, 'brier_score')} | {_fmt_mean_std(agg, 'ece')} | "
            f"{d_auc_str} | {d_ap_str} |"
        )

    md_lines.extend(["", "## 2. Per-Class Test Fold 10 Breakdown", ""])
    for agg in exp_aggs:
        md_lines.append(f"### `{agg['name']}`")
        md_lines.append("| Class | AUROC | AUPRC | Sens@95%Spec | F1 |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: |")
        pcs = agg.get("per_class_test_summary", {})
        for cname, cm in pcs.items():
            auc_s = _fmt_opt(cm.get("auroc_mean"))
            ap_s = _fmt_opt(cm.get("auprc_mean"))
            s95_s = _fmt_opt(cm.get("sens95_mean"))
            f1_s = _fmt_opt(cm.get("f1_mean"))
            md_lines.append(f"| `{cname}` | {auc_s} | {ap_s} | {s95_s} | {f1_s} |")
        md_lines.append("")

    if stress_results:
        md_lines.extend(["## 3. Stage 3 Cross-Transfer, Cross-Anatomy & Noise Stress Summary", ""])
        for exp_nm, sres in stress_results.items():
            md_lines.append(f"### `{exp_nm}`")
            md_lines.append("| Stress Scenario | Macro-AUROC | Macro-AUPRC | Sens@95%Spec | Macro-F1 | ECE |")
            md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for sc_nm, sc_m in sres["scenarios"].items():
                if "macro_auroc" in sc_m:
                    md_lines.append(
                        f"| `{sc_nm}` | {sc_m['macro_auroc']:.4f} | {sc_m['macro_auprc']:.4f} | "
                        f"{sc_m['macro_sens_at_95_spec']:.4f} | {sc_m['macro_f1']:.4f} | {sc_m['ece']:.4f} |"
                    )
                elif "macro_auroc_mean" in sc_m:
                    extra = f"±{sc_m['macro_auroc_std']:.4f}" if "macro_auroc_std" in sc_m else f"(min={sc_m['macro_auroc_min']:.4f})"
                    ap_cell = (
                        f"{sc_m['macro_auprc_mean']:.4f} ±{sc_m['macro_auprc_std']:.4f}"
                        if "macro_auprc_std" in sc_m
                        else (f"{sc_m['macro_auprc_mean']:.4f} (min={sc_m['macro_auprc_min']:.4f})" if "macro_auprc_mean" in sc_m else "—")
                    )
                    s95_cell = f"{sc_m['macro_sens_at_95_spec_mean']:.4f}" if "macro_sens_at_95_spec_mean" in sc_m else "—"
                    md_lines.append(f"| `{sc_nm}` | {sc_m['macro_auroc_mean']:.4f} {extra} | {ap_cell} | {s95_cell} | — | — |")
            md_lines.append("")

    report_path = out_dir / "summary_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary_json = {
        "matrix_config": str(matrix_cfg_path),
        "experiments": exp_aggs,
        "bootstrap_vs_ref": bootstrap_vs_ref,
        "stress_results": stress_results,
        "figures": [str(f) for f in figs],
    }
    (out_dir / "summary_report.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Markdown report -> {report_path}")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-experiment matrix and generate report.")
    parser.add_argument("--config", type=Path, required=True, help="Matrix YAML path.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    run_matrix(args.config, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
