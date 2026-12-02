# ML Validation Architecture & Experimental Protocol (`05_ml_pipeline`)

This document explains the **how** and **why** of every stage, model choice, physics operator, normalization rule, stress test, and decision gate in **Phase 2 (`05_ml_pipeline/`)**.

Phase 2 sits deliberately **between** Phase 1 volume-conductor physics ([04_simulation/](../04_simulation/HOW_IT_WORKS.md)) and Phase 3 Edge-AI microcontroller compression (`03_edge_ai_and_hardware/`). Its purpose is to answer two foundational questions on **tens of thousands of real clinical 12-lead ECGs (`PTB-XL`)** before investing more effort in refining the Transfer Problem or shrinking models for an MCU:

1. **Physical strap observability (Clean `Arm A` vs. `Arm B`):** Does our recommended 5-pad / 4-channel sub-pectoral chest strap (`5pad_bipolar_tree_balanced` at `Z = 114.0 cm`, projected via `T_probes,8`) retain nearly the same diagnostic information as 8 independent clinical 12-lead channels (`I, II, V1–V6`)?
2. **Transfer Problem & hardware sensitivity (`Stages 3–4`):** How much diagnostic performance is lost under realistic perturbations—empirical cross-anatomy shifts (`KIT` Fine-FEM and `Bratislava 2026` human BSPMs), `±0.5–1.0 cm` strap slips, `±12°` heart-axis tilt, gain jitter, and pre-referencing electrode-pad noise (`MIT-BIH nstdb`)—and how much of that gap is closed by physics-grounded training augmentation?

---

## 1. End-to-End Pipeline Flow

```mermaid
flowchart LR
    S0["Stage 0: 04_simulation FEM & BSPM -> Frozen Bundle (v1_subpec_z114)"]
    CACHE["PTB-XL v1.0.3 WFDB -> Cached X_8 (I, II, V1..V6) & Patient-Disjoint Folds"]
    PROJ["On-the-Fly Projection (Arm A / B / D / Optional Arm C)"]
    AUG["Optional Stage 4 PhysicsAugmentor (Slip + SO(3) Tilt + Gain + Per-Pad nstdb)"]
    NORM["SignalNormalizer (train_channel_zscore or recording_shared_rms)"]
    CNN["Matched-Capacity 1D-CNN (XResNet1d-18 / Inception1d)"]
    S3["Stage 3 Stress Suite (Cross-Transfer, KIT, Bratislava, Slips, Tilt, nstdb)"]
    OUT["Reports & Plots (summary_report.md, bootstrap 95% CI, PNGs)"]

    S0 --> PROJ
    S0 --> AUG
    S0 --> S3
    CACHE --> PROJ
    PROJ --> AUG
    AUG --> NORM
    NORM --> CNN
    CNN --> S3
    CNN --> OUT
    S3 --> OUT
```

Per [AGENTS.md](../AGENTS.md), MCU SRAM/Flash/power limits apply **only** to the deployed on-device model in Phase 3 (`03_edge_ai_and_hardware/`), never here. Phase 2 intentionally uses full-precision/mixed-precision benchmark CNNs so model underfitting never masks physical strap or transfer limitations.

---

## 2. Experimental Arms Glossary (`Arm A`, `Arm B`, Optional `Arm C`, `Arm D`)

Because a standard 12-lead ECG has 4 algebraically redundant limb leads (`III = II - I`, `aVR = -(I + II)/2`, `aVL = I - II/2`, `aVF = II - I/2`), there are **8 linearly independent clinical channels** (`X_8 = [I, II, V1, V2, V3, V4, V5, V6]^T \in \mathbb{R}^{8 \times T}`). Every arm in [src/train.py](src/train.py) and [src/datasets/ptbxl.py](src/datasets/ptbxl.py) consumes the same recordings and folds (`1–8 / 9 / 10`), varying only the physical projection at dataset read time:

| Arm | YAML `arm` | `C_in` | Signal Transform | Status & Why It Exists |
| :--- | :--- | :---: | :--- | :--- |
| **`Arm A` (Primary Clinical Ref)** | `clinical_8` | `8` | `X_8` directly | **Upper diagnostic bound** from all 8 independent clinical leads (`[I, II, V1..V6]`). All paired bootstrap comparisons (`ΔAUROC vs Ref`) measure relative to this arm. |
| **`Arm A12` (Sanity Check)** | `clinical_12` | `12` | Full 12-lead `X_12` | Verifies empirically that adding the 4 redundant augmented limb leads gives ~0 extra diagnostic AUROC over `X_8`. |
| **`Arm B` (Primary Native Strap)** | `strap` | `K` (`4` default) | `Y_strap = T_fwd @ X_8` | **Core wearable evaluation:** trains the CNN natively on the `K` differential strap channels (for `5pad_bipolar_tree_balanced`: `4` channels `E2-E1, E4-E2, E4-E3, E5-E4` projected via `T_probes_ui_8` at $\alpha = 10^{-2}$). |
| **`Arm C2` (Optional Inverse-Retrained)** | `reconstructed_8` | `8` | `X_hat_8 = T_inv @ (T_fwd @ X_8)` | **Optional ablation only:** tests whether lifting 4 strap channels back into 8 pseudo-clinical leads via `T_probes_strap_to_8` (`8×K`) helps or hurts vs. native 4-channel `Arm B`. |
| **`Arm C1` (Optional Inverse-Zero-Shot)** | `arm_c1_zeroshot` *(eval only)* | `8` | `X_hat_8` fed into trained `Arm A` | **Optional eval baseline:** tests feeding reconstructed `X_hat_8` directly into an unmodified clinical `Arm A` checkpoint during Stage 3 without retraining. |
| **`Arm D` (Single-Lead Lower Bounds)** | `clinical_lead_I`, `best_strap_ch` | `1` | Lead `I` or `E4-E2` alone | **Single-channel baselines** (smartwatch / 2-pad chest patch) quantifying the diagnostic value gained from a multi-channel `5pad` strap. |

### Do You Need the Inverse Matrices (`T_probes_strap_to_8` / `T_strap_to_8`)?

**No.** Your primary ML pipeline trains a native 4-channel CNN (`Arm B`) directly on `Y_strap = T_probes_ui_8 @ X_8` and never touches inverse matrices. `T_probes_strap_to_8` and `T_strap_to_8` are exported into the Stage 0 bundle strictly for the optional `Arm C1` / `Arm C2` comparison baselines. If you do not plan to compare against clinical-lead reconstruction, you can safely remove `arm_c2_reconstructed_8_retrained` from [configs/stage2_strap_clean_100hz.yaml](configs/stage2_strap_clean_100hz.yaml) (saving 3 full training runs) and ignore the two `arm_c1_zeroshot__*` rows in Stage 3 reports.

---

## 3. Model Architecture, Normalization Physics & Statistical Protocol

### 3.1 Matched-Capacity Backbones (`XResNet1d-18` & `Inception1d`)

- **Primary model — `XResNet1d-18` ([src/models/xresnet1d.py](src/models/xresnet1d.py)):** Standard ResNet-D 1D architecture widely benchmarked on `PTB-XL`:
  - **Stem:** 3 sequential `Conv1d + BatchNorm1d + ReLU` blocks (`in_channels -> 32 -> 32 -> 64`, first conv `stride=2`) followed by `MaxPool1d(kernel_size=3, stride=2, padding=1)`.
  - **Only Layer 1 (`stem[0]`) adapts to `C_in` (`8`, `12`, `4`, `3`, `5`, or `1`).** Everything downstream—4 residual stages `(64, 128, 256, 512)` with `layers=(2, 2, 2, 2)` and AvgPool-strided shortcuts, `AdaptiveConcatPool1d` (`max || avg`), and the 2-layer `BatchNorm + Dropout + Linear` head—is identical, keeping parameter counts within **`< 0.5%`** across `C_in = 8` vs. `C_in = 4`.
  - **Sampling-rate receptive field scaling:** kernel size `k = 5` at `100 Hz` (`50 ms`), automatically scaling to `k = 15` at `500 Hz` (`30 ms`) so temporal morphology is preserved at native resolution.
- **Cross-check model — `Inception1d` ([src/models/inception1d.py](src/models/inception1d.py)):** 6 `InceptionModule1d` blocks (`nb_filters = 32`, multi-scale kernels `(9, 19, 39)` at `100 Hz` or `(19, 39, 79)` at `500 Hz`, bottleneck projection, and residual skips every 3 blocks) with the same `AdaptiveConcatPool1d` head. Run in Stage 2 (`arm_b_inception1d_crosscheck`) to ensure conclusions are not `XResNet1d`-specific.

### 3.2 Normalization Physics for Asymmetric Strap Channels

On real human patients (`Bratislava 2026`), median channel RMS across `5pad_bipolar_tree_balanced` varies by **`~4×`**:
- `E4-E2`: `0.2608 mV` (long oblique diagonal vector)
- `E4-E3`: `0.1269 mV`
- `E2-E1`: `0.0759 mV` (right-anterior / atrial sensitivity)
- `E5-E4`: `0.0658 mV` (left-lateral / vertical stagger)

**Why per-recording, per-channel z-scoring (`x_k / std(x_k)`) is NOT used:**
1. Scaling every channel of every recording independently to unit variance **destroys relative inter-channel amplitude ratios** (erasing diagnostic cues for hypertrophy `HYP`, ST elevation, and low-voltage `MI`).
2. It amplifies baseline noise on weak channels (`E5-E4`, `E2-E1`).

**Two physically consistent normalizers implemented in [src/datasets/ptbxl.py](src/datasets/ptbxl.py):**
1. **`train_channel_zscore` (Primary Default):** Computes one mean and standard deviation per channel strictly across **training folds 1–8** (on the projected signal) and freezes them for validation (`fold 9`), test (`fold 10`), and Stage 3 stress tests. This stabilizes `Conv1d` input scale while preserving inter-patient voltage differences and inter-channel ratios.
2. **`recording_shared_rms` (Explicit Ablation):** Divides all $K$ channels of a recording by a **single shared scalar RMS** ($\sqrt{\frac{1}{KT}\sum_{k,t} y_{k,t}^2}$). This cancels unknown global patient gain/chest-wall attenuation $g_p$ while **preserving** the relative vector ratios between `E2-E1 .. E5-E4`.

### 3.3 Training Loop, Patient-Disjoint Splits & Statistical Rigor

- **Strict patient-disjoint splits ([src/datasets/ptbxl.py](src/datasets/ptbxl.py)):** `verify_patient_disjoint_splits()` asserts zero patient overlap across **folds 1–8 (train)**, **fold 9 (validation)**, and **fold 10 (locked test)**.
- **Optimization ([src/train.py](src/train.py)):** Multi-label `BCEWithLogitsLoss`, `AdamW` (`lr=1e-3`, `weight_decay=1e-2`, `dropout=0.5`), `OneCycleLR`, and automatic CUDA mixed precision (`bfloat16` on Ampere/Ada GPUs such as L4, or `float16 + GradScaler` on Volta V100). Best checkpoint is chosen solely by fold-9 `val_macro_auroc`. Per-class F1 thresholds are tuned strictly on fold 9 (`tune_f1_thresholds`) and applied frozen to fold 10.
- **Why 3 seeds (`[42, 43, 44]`) & paired bootstrap 95% CIs ([src/metrics.py](src/metrics.py)):** Single-seed CNN runs fluctuate by `~0.005–0.01` AUROC from weight initialization and batch shuffling. Three seeds quantify run variance (`mean ± std`), and `paired_bootstrap_auroc_diff` resamples the exact same fold-10 patients `1,000` times to compute the **95% confidence interval on `ΔAUROC = AUROC(arm) − AUROC(Arm A)`**.
- **Reported metrics:** `macro_auroc`, `macro_auprc`, `macro_sens_at_95_spec`, `macro_f1`, `brier_score`, `ece`, plus per-class breakdowns for every pathology.

---

## 4. Dataset Policy (`PTB-XL`, `MIT-BIH`, `KIT-20-PVC`, `Bratislava 2026`)

| Dataset | Role in `05_ml_pipeline/` | Why |
| :--- | :--- | :--- |
| **`PTB-XL` v1.0.3** (`21,837` 12-lead ECGs, `18,885` patients) | **Primary train/val/test dataset** (`folds 1–8 / 9 / 10`) | Supplies all 8 independent leads required by `T_probes,8` (`4×8`) across 4 task granularities: `superdiagnostic` (`5`: `NORM, MI, STTC, CD, HYP`), `subdiagnostic` (`23`, separating `CLBBB/CRBBB/AVB/AMI/IMI/PMI`), `rhythm` (`12`, including `AFIB/AFLT/PVC/PAC`), and `all` (`71` SCP codes). |
| **`MIT-BIH nstdb`** (`bw, ma, em` at `360 Hz`) | **Pre-referencing pad noise stress (`Stages 3–4`)** | Resampled to target `fs` (`100` or `500 Hz`) and injected at the **skin-pad level** (`Y_noisy = Y_clean + R_ref @ N_pad`), reproducing correlated noise whenever differential channels share a physical pad (e.g., pad `E4` shared by `E4-E2`, `E4-E3`, `E5-E4`). |
| **`MIT-BIH Arrhythmia (mitdb)`** | **Excluded from `T_probes,8`** | 2-channel Holter recordings (`MLII + V1/V2/V4/V5`), not 12-lead ECGs; unsuitable for linear 8-lead chest-strap projection. |
| **`KIT-20-PVC` & `Bratislava 2026`** | **Stage 3 cross-anatomy stress operators** (`external_cross_anatomy_stress.npz`) | Empirical `K×8` Ridge matrices fitted on `KIT` Fine-FEM (`8` pacing sites) and real human `Bratislava 2026` BSPMs (`13` patients pooled + `13` LOPO folds) measure how well a `BodyParts3D`-trained CNN survives genuine anatomical domain shift. |
| **`Chapman-Shaoxing / Ningbo` & `CinC 2021`** | **Planned Phase 2B expansion** | Additional 12-lead scaling once `PTB-XL` gates pass or to increase rare-class sample counts. |

---

## 5. Stage-by-Stage Deep Dive (How & Why)

### Stage 0 — Freeze `v1_subpec_z114` Transfer Bundle (Completed)
- **Script & Output:** [src/export_transfer_bundle.py](src/export_transfer_bundle.py) → `transfer_bundles/v1_subpec_z114/` (`48` files, `~350 KB`, verified by SHA-256 checksums in [bundle_manifest.json](transfer_bundles/v1_subpec_z114/bundle_manifest.json)).
- **What "freezing" means & why it is done:** Stage 0 pre-computes and locks all volume-conductor transfer matrices from `04_simulation/` (`BodyParts3D` `6.8M`-tet mesh) into dependency-light `.npz`/`.csv` files tracked in Git. This (1) lets the GPU VM train on `PTB-XL` using only `numpy/scipy/pytorch` without installing Gmsh/PyVista/`scikit-sparse` or copying multi-GB FEM meshes, and (2) ensures every ML run references an immutable `v1_subpec_z114` physics snapshot so later improvements to the Transfer Problem (`v2_*`) have an exact, unchanged baseline.
- **Exact contents:**
  - **5 layouts:** primary `5pad_bipolar_tree_balanced` (`5` pads, `4` channels, $\kappa_{3D}=1.4624$, `effective_rank=2.8226`, `heldout_probes_ui_r2=0.9605`) plus `4` comparators (`5pad_bipolar_tree_compact_anterior`, `4pad_bipolar_tree_balanced`, `6pad_bipolar_tree_balanced`, `baseline_subpec4_shared_ref`).
  - **Clean matrices per layout:** `T_probes_ui_8` ($\alpha = 10^{-2}$), `T_probes_loro_8`, `T_fem_8`, `T_dipole_8`, optional inverses (`T_probes_strap_to_8`, `T_strap_to_8`), ventricular lead-fields (`L_strap_vent`, `L_8_vent`), and pad referencing matrix `R_ref`.
  - **6 mechanical slip matrices per layout:** `sup_0.5cm`, `inf_0.5cm`, `sup_1.0cm`, `inf_1.0cm`, `circ_left_1.0cm`, `circ_right_1.0cm`.
  - **`external_cross_anatomy_stress.npz`:** `KIT` (`kit_sim__{layout}__T_emp_8`) and `Bratislava 2026` (`bratislava__{layout}__T_emp_pooled_8` and 13-fold `T_emp_lopo_8`).

### First Pilot (Recommended Before Full Matrices) — 2 Models × 1 Seed (~5–8 min on V100)
- **Why run a pilot first:** Launching a 33-run sweep before verifying end-to-end throughput on real `PTB-XL` risks wasting GPU hours on path/cache issues. A 2-model, 1-seed (`seed=42`, `100 Hz`, `superdiagnostic`) pilot runs only:
  1. `arm_a_clinical_8lead` (confirms your setup matches published `PTB-XL` `XResNet1d-18` `~0.92–0.93` test Macro-AUROC)
  2. `arm_b_5pad_bipolar_probes_ui` (gives your first real `ΔAUROC` + full Stage 3 stress readout).

### Stage 1 — Clinical Reference Verification (`configs/stage1_clinical_100hz.yaml`, 3 × 3 = 9 runs)
- **Why:** Establishes clean upper and lower diagnostic bounds on `PTB-XL 100 Hz superdiagnostic` before evaluating strap geometry.
- **Experiments:** `arm_a_clinical_8lead` (`C_in=8`), `arm_a12_clinical_12lead_sanity` (`C_in=12`, confirming redundant limb leads add no new information), and `arm_d_clinical_lead_I` (`C_in=1` Lead `I` single-lead lower bound).

### Stage 2 — Clean Strap Ceiling, Ablations & Layout Ranking (`configs/stage2_strap_clean_100hz.yaml`, 11 × 3 = 33 runs)
- **Why:** Isolates **pure clean hardware observability** (zero slips, zero tilt, zero added noise) across layouts, transfer operators, normalization modes, and backbones, and triggers Stage 3 stress eval on `arm_b_5pad_bipolar_probes_ui`.
- **What each experiment tests:**
  - `arm_a_clinical_8lead`: 8-lead reference anchor for paired bootstrap CIs.
  - `arm_b_5pad_bipolar_probes_ui`: primary recommended strap (`5pad_bipolar_tree_balanced`) with `T_probes_ui_8`.
  - `arm_b_5pad_bipolar_fem_8`: compares `T_fem_8` vs. `T_probes_ui_8` on the same layout.
  - `arm_c2_reconstructed_8_retrained`: *(optional)* inverse-reconstructed 8-lead baseline (drop if not evaluating inverse reconstruction).
  - `arm_d_best_strap_ch_e4_e2`: best single differential strap channel (`E4-E2`, `C_in=1`) to prove value of the full 4-channel spanning tree.
  - `arm_b_shared_rms_norm_ablation`: tests gain-invariant `recording_shared_rms` normalization vs. `train_channel_zscore`.
  - `arm_b_inception1d_crosscheck`: repeats `arm_b` with `Inception1d` to confirm architecture independence.
  - `comp_5pad_compact_anterior`, `comp_4pad_bipolar_tree`, `comp_6pad_bipolar_tree`, `comp_legacy_subpec4_sternum`: validates whether FEM layout metrics ($\kappa_{3D}$, effective rank, held-out $R^2$) correctly predict real clinical `PTB-XL` AUROC ordering (`6-pad` vs. `5-pad` vs. `4-pad` vs. poorly conditioned shared-reference sternal baseline).

### Stage 3 — Transfer Problem & Hardware Stress Suite ([src/eval_suite.py](src/eval_suite.py) + [configs/stage3_stress_eval.yaml](configs/stage3_stress_eval.yaml))
- **How it runs:** Stage 3 is **test-time evaluation only** (no training). It runs automatically at the end of `stage2`, `stage4`, and `confirm_500hz` for every run named in `stress_eval_experiments:`, or standalone via `eval_suite.py --run-dir ...`.
- **Why it is critical:** A strap classifier trained on clean `T_probes_ui_8` might overfit to exact `BodyParts3D` projection weights. Stage 3 evaluates the frozen checkpoint on **locked fold 10** across 6 stress families (storing `stress_eval_results.json`):
  1. **Transfer-model sensitivity (`physics__*`):** projects fold 10 through `T_probes_ui_8`, `T_probes_loro_8`, `T_fem_8`, and `T_dipole_8`.
  2. **Cross-anatomy Transfer Problem gap (`external__*`):** projects fold 10 through `kit_sim_emp_8` (`KIT` Fine-FEM), `bratislava_pooled_emp_8`, and all `13` individual `bratislava` patient LOPO matrices (`mean / std / min` AUROC). **This directly measures how much diagnostic accuracy is at stake when transferring from a single torso model (`BodyParts3D`) to real diverse humans.**
  3. **Mechanical belt slips (`slip__*`):** all 6 pre-solved `±0.5 cm` and `±1.0 cm` superior/inferior/circumferential slip matrices.
  4. **$SO(3)$ heart-axis tilt & gain shifts (`tilt__*`, `gain__*`):** perturbs $\mathbf{T}$ via $\Delta T = L_{\text{strap,vent}} (R - I) L_{8,\text{vent}}^{+}$ at `(±12°, ∓8°, ±10°)` plus global `0.7×` and `1.4×` amplitude scaling.
  5. **Physical per-pad noise sweep (`noise_per_pad__*`):** blends `bw`, `ma`, and `em` from `MIT-BIH nstdb`, calibrates SNR against median channel RMS / row norm, and injects **prior to pad-pair referencing** (`Y_noisy = Y_clean + R_ref @ N_pad`) at `24, 18, 12, 6 dB`.
  6. *(Optional)* **`Arm C1` zero-shot clinical CNN (`arm_c1_zeroshot__*`)** if a reference `clinical_arm_c1_dir` is supplied.

### Stage 4 — Physics-Augmented Training ([configs/stage4_strap_augmented_100hz.yaml](configs/stage4_strap_augmented_100hz.yaml), 3 × 3 = 9 runs, 45 epochs)
- **Why:** Tests whether training with domain randomization closes the slip, tilt, gain, noise, and cross-anatomy drops measured in Stage 3—separating **augmentable geometric variance** from **irreducible `T_probes,8` modeling error** that requires better transfer matrices.
- **On-the-fly `PhysicsAugmentor` ([src/transfer_ops.py](src/transfer_ops.py)):** During training only (validation fold 9 and test fold 10 stay unaugmented), each sample randomly draws:
  - Interpolated slip matrix $(1 - u) T_{\text{base}} + u T_{\text{slip}}$ (`slip_prob=0.7`, $u \sim U(0,1)$)
  - Continuous 3D heart-axis rotation $(r_x, r_y, r_z) \sim U(-12^\circ, 12^\circ)$ (`tilt_prob=0.7`)
  - Global gain scaling $g \sim U(0.65, 1.45)$ (`gain_prob=0.8`)
  - Pre-referencing per-pad `nstdb` noise at $\text{SNR} \sim U(6, 24)\text{ dB}$ (`noise_prob=0.75`).
- Stage 4 automatically runs Stage 3 on **both** `arm_b_clean` and `arm_b_physics_augmented` and plots them side-by-side (`stress_noise_and_cross_anatomy.png`).

### Native `500 Hz` High-Resolution Confirmation ([configs/confirm_500hz.yaml](configs/confirm_500hz.yaml), 3 × 3 = 9 runs, 40 epochs)
- **Why:** `100 Hz` sweeps (`T = 1000` samples) are ~4–5× faster and ideal for screening layouts and augmentations, while `500 Hz` (`T = 5000`, `k = 15`, `batch_size = 64`) on `PTB-XL subdiagnostic` (`23` fine-grained classes) verifies that high-frequency QRS notching, bundle-branch blocks (`CLBBB`, `CRBBB`, `AVB`), and posterior/inferior/anterior MIs (`AMI`, `IMI`, `PMI`) still hold cleanly at native sampling rate.

> **Practical GPU-Time Tip:** Because `stage1`, `stage2`, and `stage4` each include `arm_a_clinical_8lead` so configs are self-contained, running all configs blindly trains `arm_a` and clean `arm_b` multiple times. After the 2-model pilot passes, running **`stage4_strap_augmented_100hz.yaml` first** (~20–30 min on V100) delivers the highest-value insight immediately (clean vs. physics-augmented strap + full Stage 3 `KIT`/`Bratislava`/slip/tilt/`nstdb` comparison), followed by **`stage2`** (dropping `arm_c2` if unused) and **`confirm_500hz.yaml`**.

---

## 6. Outputs & Quantitative Decision Gates

Every call to [src/run_experiment_matrix.py](src/run_experiment_matrix.py) creates `05_ml_pipeline/results/runs/<config_stem>/`:
- `summary_report.md` & `summary_report.json` — Fold-10 Macro-AUROC/AUPRC (`mean ± std`), `ΔAUROC (95% CI)` vs. `reference_experiment`, plus the Stage 3 stress table.
- `auroc_arms_comparison.png` & `stress_noise_and_cross_anatomy.png` — Publication-ready summary figures.
- `<exp_name>/seed_<s\>/` — `best_model.pt`, `history.jsonl`, `normalizer.npz`, `val_thresholds.npy`, `test_metrics.json`, `test_probs.npz`, `config_resolved.json`, and `stress_eval_results.json` (on stressed runs).

### Decision Gates After Stages 2–4

1. **Gate 1 — Pipeline & Strap Validated (`ΔAUROC ≤ 0.02` vs. 8-lead in Stage 2 AND robust `KIT`/`Bratislava`/slip/tilt AUROC after Stage 4):** Both `5pad_bipolar_tree_balanced` and `T_probes,8` + physics augmentation are validated. Proceed to Phase 3 Edge-AI MCU quantization (`03_edge_ai_and_hardware/`) or multi-cohort scaling (`Chapman` / `CinC 2021`).
2. **Gate 2 — Physical Placement Limit (Large Stage 2 gap on specific pathologies such as `CRBBB` or `PMI`):** Even clean `T_probes,8` misses local cardiac dipole components under the `Z = 114 cm` ring; inspect `comp_6pad_bipolar_tree` and `comp_5pad_compact_anterior` in Stage 2 before tuning transfer models.
3. **Gate 3 — Transfer Problem Bottleneck (Small clean Stage 2 gap, large Stage 3/4 `KIT`/`Bratislava` cross-anatomy drop):** Directly quantifies the AUROC headroom available when returning to the Transfer Problem (e.g., hybrid BSPM-shrunk transfer operators, multi-torso morphed FEM, or nonlinear neural transfer).

---

## 7. GCE GPU Sizing, Compatibility & Security Guardrails

- **Verified GPU configurations:**
  - **`g2-standard-4` (`4 vCPU`, `16 GB RAM`, `1 × NVIDIA L4 24 GB`, `BF16` AMP)** — preferred when regional L4 capacity is available.
  - **`n1-standard-4` + `1 × NVIDIA V100 SXM2` (`4 vCPU`, `15 GB RAM`, `16 GB HBM2 VRAM`, auto-selected `FP16` AMP + `GradScaler`)** — proven European alternative (`europe-west4`) when L4/T4 pools experience stockouts.
  - `PTB-XL` caches require `~0.7 GB` (`100 Hz`) to `~3.5 GB` (`500 Hz`) in float32, well within host RAM and `16 GB` VRAM (`< 4 GB` peak VRAM usage).
- **V100 (`Volta`, `sm_70`) software requirements:** On Deep Learning VM Ubuntu 24.04 R580 images (`common-cu129-ubuntu-2404-nvidia-580`), use Canonical-signed proprietary kernel modules (`linux-modules-nvidia-580-server-gcp`) rather than `-open` modules (which do not support Volta), and install a `sm_70`-compatible PyTorch wheel (`torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124` or `cu126`; `cu128+` drops `sm_70`).
- **Security & billing hygiene:** Keep firewall ports locked down—never open Jupyter, TensorBoard, or web-UI ports to the public internet (bind to `127.0.0.1` on the VM and tunnel via `ssh -L`). Always stop the GPU VM when idle (`--maintenance-policy=TERMINATE` is mandatory because GPU VMs do not support live migration), and delete with `--delete-disks=all` when finished.
