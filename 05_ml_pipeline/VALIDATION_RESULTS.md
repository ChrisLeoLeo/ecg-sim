# Phase 2 ML Validation Results (`05_ml_pipeline`)

> **Status:** Living empirical ledger for Phase 2 (`PTB-XL` validation of **`5pad_bipolar_tree_balanced`** and **`T_probes,8`**).  
> - **Section 1 (Complete):** 1-seed pilot head-to-head benchmark (`head2head_1seed_100hz`) + full Stage 3 stress audit.  
> - **Section 2 (Complete):** Multi-seed (`42, 43, 44`), all-task (`superdiagnostic`, `subdiagnostic`, `rhythm`, `all`) validation at `100 Hz` + Stage 4 `arm_b_physics_augmented` & amplitude-vs-direction Transfer Problem calibration.

---

## 1. Head-to-Head Test (`head2head_1seed_100hz`: Clinical 8-Lead vs. `5pad_bipolar_tree_balanced` + `T_probes,8`)

This first GPU test evaluates whether the recommended chest strap (**`5pad_bipolar_tree_balanced`**, 5 skin pads wired as 4 bipolar-tree differential channels) projected through the geometry-only transfer operator **`T_probes,8` ($\alpha = 10^{-2}$)** retains the diagnostic signal of a standard clinical ECG when both are evaluated fairly on real clinical patients (`PTB-XL`).

### 1.1 What Was Tested & How It Works

#### A. Experimental Arms
| Arm Name | Channel Count (`C_in`) | Physical Signals Fed to CNN | How Inputs Are Constructed |
| :--- | :---: | :--- | :--- |
| **`arm_a_clinical_8lead`** | `8` | Raw clinical `[I, II, V1, V2, V3, V4, V5, V6]` | Loaded directly from `PTB-XL` WFDB channels (`I, II, V1–V6`; the exact 8 linearly independent basis leads of a standard 12-lead ECG). |
| **`arm_b_5pad_bipolar_probes_ui`** | `4` | Simulated chest-strap differential channels `[E2-E1, E4-E2, E4-E3, E5-E4]` | Projected on the fly from `X_8` via the frozen Stage 0 matrix: $Y_{\text{strap}} = T_{\text{probes,ui},8} X_8 \in \mathbb{R}^{4 \times T}$, where $T_{\text{probes,ui},8}$ (`4 × 8`) is fitted purely from `BodyParts3D` 3D P1-FEM Laplace reciprocity lead fields + 30 synthetic probe sources with Ridge regularization $\alpha = 10^{-2}$ (zero external human BSPM fitting leakage). |

#### B. Dataset, Label Task & Strict Patient-Disjoint Splits
- **Dataset:** `PTB-XL` v1.0.3 (`21,799` 10-second ECG records cached at `fs = 100 Hz` $\rightarrow T = 1000$ samples/record).
- **Task & Sanity-Check Scope:** `superdiagnostic` (`5` broad multi-label diagnostic superclasses: `NORM`, `MI`, `STTC`, `CD`, `HYP`). Note that these `5` superclasses are **not** the entire `PTB-XL` label set — the full dataset defines `71` SCP-ECG statements organized into four standard Strodthoff et al. (2021) benchmark levels (`superdiagnostic = 5`, `subdiagnostic = 23`, `rhythm = 12`, `all = 71`). Section 1 intentionally used only the `5` high-prevalence diagnostic superclasses (plus a single seed) as a fast sanity check of end-to-end parity before scaling up to fine regional subclasses, arrhythmias, and all `71` codes in Section 2.
- **Multi-Label Target Structure:** A single 10-second ECG can carry multiple co-occurring conditions (e.g., `MI` + `CD` + `STTC`), so Fold 10 prevalences sum to `> 100%` and each class uses an independent sigmoid output via `BCEWithLogitsLoss`.
- **Splits (`verify_patient_disjoint_splits`):** Training on `strat_fold 1–8`, validation on `strat_fold 9`, and frozen final testing on `strat_fold 10` (`N = 2,158` held-out `strat_fold 10` test ECGs that carry at least one diagnostic superclass label, filtered by `keep_mask` in [src/datasets/ptbxl.py](src/datasets/ptbxl.py); zero patient overlap across train/val/test).

| Superclass | Stands For | Clinical Meaning & Transfer-Physics Role | Fold 10 Support & Prevalence (`N = 2,158`) |
| :--- | :--- | :--- | :---: |
| **`NORM`** | **Normal ECG** | Normal cardiac electrical activity without diagnostic pathology (healthy reference baseline). | `963` (`44.6%`) |
| **`MI`** | **Myocardial Infarction** | Acute, recent, or old heart-muscle injury/necrosis (e.g., `AMI`, `IMI`, `LMI`, `PMI`; pathological Q-waves, regional ST/T injury patterns) — probes 3D regional spatial fidelity of the transfer matrix. | `550` (`25.5%`) |
| **`STTC`** | **ST/T Change** | Ventricular repolarization abnormalities of the ST segment or T wave (e.g., `ISCA`, `ISCI`, `NST_`, non-specific ST/T changes) — sensitive to spatial projection and low-frequency baseline shifts. | `521` (`24.1%`) |
| **`CD`** | **Conduction Disturbance** | Electrical conduction delays/blocks (e.g., `CLBBB`, `CRBBB`, `LAFB/LPFB`, `_AVB`, `IVCD`) — probes QRS morphology and sharp timing fidelity. | `496` (`23.0%`) |
| **`HYP`** | **Hypertrophy** | Chamber wall thickening/enlargement (e.g., `LVH`, `RVH`, `SEHYP`, `LAO/RAO`) — strongly dependent on precordial QRS voltage amplitude, making it the sharpest probe of transfer gain/amplitude fidelity. | `262` (`12.1%`) |

> **How to Read Fold 10 Support & Prevalence:**
> - **Ground-truth composition, not model accuracy:** Each integer is the number of positive test ECGs in locked Fold 10 (class support), and each percentage is **class prevalence** ($\text{Prevalence} = \text{Count} / 2{,}158 \times 100\%$).
> - **Why percentages sum to `129.3%` (`> 100%`):** Because `PTB-XL` is multi-label, co-occurring diagnoses mean the `2,158` Fold 10 ECGs carry `2,792` total positive labels.
> - **Role as the `AUPRC` baseline:** Unlike `AUROC` (where random guessing is always `0.50`), a random classifier's `AUPRC` equals class prevalence. This explains why low-prevalence `HYP` (`12.1%`) has lower raw `AUPRC` (`0.6505` / `0.6115`) than high-prevalence `NORM` (`44.6%`, `0.8967` / `0.9062`) despite similar `AUROC`.

#### C. Matched-Capacity CNN & Training Recipe
- **Architecture ([xresnet1d.py](src/models/xresnet1d.py)):** `XResNet1d-18` with identical residual backbone (`64 → 128 → 256 → 512`), stem kernel size `k = 5` at `100 Hz`, concatenated `AdaptiveAvgPool1d + AdaptiveMaxPool1d` head, and `dropout = 0.5`. Only Layer 1 (`Conv1d(C_in → 32)`) differs (`6,831,877` params for `8` leads vs. `6,831,237` params for `4` strap channels — `< 0.01%` capacity difference).
- **Normalization (`train_channel_zscore` in [ptbxl.py](src/datasets/ptbxl.py)):** Computes one mean and standard deviation per channel strictly across the **projected training fold (`folds 1–8`)** and applies those frozen constants to validation (`fold 9`) and test (`fold 10`). Unlike per-recording z-scoring, this preserves patient-to-patient voltage cues (essential for `HYP`) and natural inter-channel RMS ratios across `E2-E1 .. E5-E4`.
- **Optimization & Hardware:** Single seed (`seed = 42`), `epochs = 40`, `batch_size = 128`, `AdamW` (`lr = 1e-3`, `weight_decay = 1e-2`), `OneCycleLR`, `BCEWithLogitsLoss`, clean unaugmented signals (`augment.enabled = false`). Executed on GCE `n1-standard-4` + `1 × NVIDIA Tesla V100-SXM2-16GB` (`torch==2.6.0+cu124`) using native Volta `torch.float16` AMP + `GradScaler` (after patching `select_amp_dtype()` with `is_bf16_supported(including_emulation=False)` to avoid slow software-emulated `bfloat16` on Volta `sm_70`).
- **Model & Threshold Selection:** Best checkpoint selected purely by `val_macro_auroc` on `fold 9`; per-class F1 thresholds tuned strictly on `fold 9` predictions, then frozen and scored once on `fold 10`.

#### D. Metric Definitions (Threshold-Free, Operating-Point & Calibration)
| Metric | Range | What It Measures & Why It Matters |
| :--- | :---: | :--- |
| **Macro-AUROC** | `[0, 1]` $\uparrow$ | Unweighted mean area under the ROC curve across the 5 classes. Threshold-free ranking measure (random = `0.50`). |
| **Macro-AUPRC** | `[0, 1]` $\uparrow$ | Unweighted mean area under the Precision–Recall curve. **Crucial for imbalanced classes like `HYP` (`12.1%` prevalence)**: a random classifier scores the class prevalence (`~0.12` for `HYP`), so AUPRC exposes false-positive degradation that high AUROC can mask. |
| **Macro Sens@95%Spec** | `[0, 1]` $\uparrow$ | Sensitivity (recall) achieved when each class threshold is fixed at $\ge 95\%$ specificity (`5%` false-alarm rate on negatives) — directly reflects wearable screening utility. |
| **Macro-F1** | `[0, 1]` $\uparrow$ | Unweighted mean $F_1$ score at the frozen `fold 9`-tuned thresholds. |
| **Brier Score** | `[0, 1]` $\downarrow$ | Mean squared error between predicted probabilities and binary ground truth ($\frac{1}{NC}\sum (p - y)^2$); rewards both sharp discrimination and honest probability confidence. |
| **ECE** | `[0, 1]` $\downarrow$ | 10-bin Expected Calibration Error; measures gap between predicted probability confidence and empirical positive fraction. |
| **Paired Bootstrap 95% CI** | $\Delta$ (B − A) | `1,000` paired bootstrap resamples of the exact same `2,158` `fold 10` patients, giving simultaneous uncertainty bounds for `ΔAUROC`, `ΔAUPRC`, and `ΔSens@95%Spec`. |

---

### 1.2 Clean Head-to-Head Results (`fold 10`, `N = 2,158`, `seed = 42`)

Config: [configs/head2head_1seed_100hz.yaml](configs/head2head_1seed_100hz.yaml)

#### Aggregate Fold 10 Comparison
| Experiment | `C_in` | Best Ep | Val AUROC | Val AUPRC | Test Macro-AUROC | Test Macro-AUPRC | Test Sens@95%Spec | Test Macro-F1 | Brier | ECE | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`arm_a_clinical_8lead`** *(Ref)* | 8 | 13 | `0.9126` | `0.7905` | **`0.9059`** | **`0.7873`** | `0.5888` | **`0.7209`** | **`0.1020`** | **`0.0374`** | `125.4 s` |
| **`arm_b_5pad_bipolar_probes_ui`** | 4 | 14 | `0.9121` | `0.7896` | **`0.9035`** | **`0.7806`** | **`0.5935`** | `0.7067` | `0.1056` | `0.0409` | `123.2 s` |
| **Difference (`Arm B − Arm A`, 95% CI)** | — | — | `-0.0006` | `-0.0009` | **`-0.0025`** (`[-0.0085, +0.0033]`) | **`-0.0067`** (`[-0.0172, +0.0043]`) | **`+0.0047`** (`[-0.0238, +0.0338]`) | `-0.0142` | `+0.0036` | `+0.0035` | — |

#### Per-Class Fold 10 Breakdown (`Arm A` vs. `Arm B`)
| Class | Fold 10 Prevalence | `Arm A` AUROC | `Arm B` AUROC | `ΔAUROC` | `Arm A` AUPRC | `Arm B` AUPRC | `ΔAUPRC` | `Arm A` Sens@95% | `Arm B` Sens@95% | `Arm A` F1 | `Arm B` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CD`** (`496`) | `23.0%` | `0.8911` | `0.8900` | `-0.0011` | `0.8073` | `0.7942` | `-0.0131` | `0.6472` | `0.6311` | `0.7305` | `0.7047` |
| **`HYP`** (`262`) | `12.1%` | `0.8963` | `0.8799` | **`-0.0163`** | `0.6505` | `0.6115` | **`-0.0390`** | `0.5878` | `0.5267` | `0.5981` | `0.5615` |
| **`MI`** (`550`) | `25.5%` | `0.8876` | `0.9041` | **`+0.0165`** | `0.7721` | `0.8000` | **`+0.0279`** | `0.5291` | `0.5909` | `0.6833` | `0.7051` |
| **`NORM`** (`963`) | `44.6%` | `0.9280` | `0.9287` | `+0.0007` | `0.8967` | `0.9062` | `+0.0095` | `0.5504` | `0.6044` | `0.8399` | `0.8323` |
| **`STTC`** (`521`) | `24.1%` | `0.9267` | `0.9147` | `-0.0120` | `0.8100` | `0.7914` | `-0.0186` | `0.6296` | `0.6142` | `0.7526` | `0.7297` |

![Head-to-Head Multi-Metric Comparison](results/figures/head2head_1seed_100hz/auroc_arms_comparison.png)

> **Benchmark Sanity Note:** Both models achieved near-identical best validation AUROC (`0.9126` at epoch 13 vs. `0.9121` at epoch 14) before overfitting over epochs 15–40 (`train_loss` reached `0.0022` with `val_macro_auroc ≈ 0.89` at epoch 40). That single-crop `~0.906` test AUROC (vs. published `~0.92–0.93` `XResNet1d-18` numbers that use random 2.5 s crops / test-time averaging and multi-seed ensembles) is consistent across both arms and confirms clean end-to-end training parity.

---

### 1.3 Stage 3 Transfer & Hardware Stress Audit on `arm_b_5pad_bipolar_probes_ui`

To test how well the clean strap-trained CNN (`arm_b_5pad_bipolar_probes_ui`) generalizes beyond the exact training forward matrix `T_probes_ui_8`, its frozen `seed=42` checkpoint was evaluated on `fold 10` projected through six stress families:

1. **Physics Cross-Matrices:** Replacing test-time projection `T_probes_ui_8` with alternative `BodyParts3D` matrices (`T_probes_loro_8`, `T_fem_8`, `T_dipole_8`). Note how weakly regularized matrices amplify gain/noise (`||T_probes_loro_8||_F = 4.926`, `max|T_ij| = 2.766` at $\alpha = 10^{-4}$ vs. `||T_probes_ui_8||_F = 1.260`, `max|T_ij| = 0.469` at $\alpha = 10^{-2}$).
2. **External Cross-Anatomy Shift:** Projecting `fold 10` through empirical Ridge operators fitted on independent anatomies — `KIT Fine-FEM` (`||T||_F = 2.895`, relative matrix diff `1.832` vs. `T_probes_ui_8`) and `Bratislava 2026` (`13` real human patients pooled `||T||_F = 0.958`, `rel_diff = 0.481`, plus all `13` leave-one-patient-out folds).
3. **Mechanical Slips (`±0.5 cm`, `±1.0 cm`):** Re-snapping all `5` strap pads on the `BodyParts3D` skin mesh superiorly, inferiorly, left, and right and projecting through each slipped matrix.
4. **$SO(3)$ Heart-Axis Tilt (`±12°`):** Rotating the cardiac dipole lead vectors in 3D space relative to the torso before re-computing `T_tilt`.
5. **Global Gain Shift (`0.7×` / `1.4×`):** Scaling all strap channels before applying the frozen `train_channel_zscore` normalizer to test chest-wall attenuation sensitivity.
6. **Physical Pre-Referencing Per-Pad `MIT-BIH nstdb` Noise (`24 → 6 dB`):** Adding independent `bw`, `em`, and `ma` noise traces to each of the **5 skin pads** *before* bipolar differencing (`Y_noisy = Y_clean + R_ref @ N_pad`), preserving real shared-pad noise correlations across `E4-E2`, `E4-E3`, and `E5-E4`.
7. **Zero-Shot `Arm C1` Inverse Check:** Evaluating the frozen **clinical `Arm A` (`8-lead`) CNN** directly on strap signals mapped back to `8` virtual clinical leads via `T_probes_strap_to_8` and `T_strap_to_8`.

#### Full Stage 3 Stress Results (`fold 10`, `N = 2,158`)
| Stress Family | Scenario | Macro-AUROC | Macro-AUPRC | Sens@95%Spec | Macro-F1 | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Nominal Clean** | `physics__T_probes_ui_8` | `0.9035` | `0.7806` | `0.5935` | `0.7067` | `0.0409` |
| **Physics Cross-Matrix** | `physics__T_dipole_8` | `0.8908` | `0.7571` | `0.5481` | `0.6877` | `0.0400` |
| | `physics__T_fem_8` ($\alpha = 10^{-4}$) | `0.8785` | `0.7284` | `0.5149` | `0.6641` | `0.0588` |
| | `physics__T_probes_loro_8` ($\alpha = 10^{-4}$) | **`0.7844`** | **`0.5479`** | `0.2869` | `0.5217` | `0.1683` |
| **External Cross-Anatomy** | `external__bratislava_pooled_emp_8` (13 humans) | `0.8861` | `0.7429` | `0.5268` | `0.6517` | `0.0568` |
| | `external__bratislava_lopo_summary` (13 LOPO folds) | `0.8847 ± 0.0037` (`min=0.8755`) | — | — | — | — |
| | `external__kit_sim_emp_8` (`KIT` Fine-FEM) | **`0.8292`** | **`0.6292`** | `0.3871` | `0.5728` | `0.1298` |
| **Mechanical Slips** | `slip__sup_0.5cm` | `0.9039` | `0.7817` | `0.5989` | `0.7050` | `0.0398` |
| | `slip__inf_0.5cm` | `0.9016` | `0.7771` | `0.5898` | `0.7039` | `0.0404` |
| | `slip__sup_1.0cm` | `0.9015` | `0.7786` | `0.5925` | `0.7060` | `0.0402` |
| | `slip__inf_1.0cm` | `0.8983` | `0.7698` | `0.5808` | `0.6929` | `0.0413` |
| | `slip__circ_left_1.0cm` | `0.9030` | `0.7791` | `0.5919` | `0.7050` | `0.0382` |
| | `slip__circ_right_1.0cm` | `0.9024` | `0.7788` | `0.5883` | `0.7054` | `0.0431` |
| **$SO(3)$ Heart-Axis Tilt** | `tilt__pos12deg` | `0.8830` | `0.7429` | `0.5342` | `0.6630` | `0.0758` |
| | `tilt__neg12deg` | `0.8887` | `0.7511` | `0.5374` | `0.6768` | `0.0332` |
| **Gain Mismatch** | `gain__0.7x` | `0.8887` | `0.7395` | `0.5188` | `0.6344` | `0.0489` |
| | `gain__1.4x` | `0.8943` | `0.7647` | `0.5675` | `0.6727` | `0.0524` |
| **Per-Pad `nstdb` Noise** | `noise_per_pad__24dB` | `0.9037` | `0.7807` | `0.5936` | `0.7052` | `0.0410` |
| | `noise_per_pad__18dB` | `0.9040` | `0.7813` | `0.5923` | `0.7046` | `0.0402` |
| | `noise_per_pad__12dB` | `0.9033` | `0.7803` | `0.5882` | `0.7031` | `0.0402` |
| | `noise_per_pad__6dB` | `0.8960` | `0.7679` | `0.5718` | `0.6921` | `0.0450` |
| **Zero-Shot `Arm C1`** | `arm_c1_zeroshot__probes_inv` | `0.8918` | `0.7618` | `0.5626` | `0.6888` | `0.0520` |
| | `arm_c1_zeroshot__fem_inv` | `0.8590` | `0.6988` | `0.4638` | `0.6406` | `0.0701` |

![Stage 3 Noise and Cross-Anatomy Stress](results/figures/head2head_1seed_100hz/stress_noise_and_cross_anatomy.png)

---

### 1.4 Diagnostic Takeaways & Next Planned Section

1. **`5pad_bipolar_tree_balanced` + `T_probes,8` achieves statistical parity with 8-lead clinical ECG in clean projection:** On `seed=42`, `ΔAUROC = -0.0025` (`95% CI [-0.0085, +0.0033]`), `ΔAUPRC = -0.0067` (`[-0.0172, +0.0043]`), and `ΔSens@95%Spec = +0.0047` (`[-0.0238, +0.0338]`). All three CIs span zero.
2. **AUPRC sharpens the clinical picture:** While Macro-AUROC looks close across all superclasses, per-class `AUPRC` isolates `HYP` (`0.6505 → 0.6115`, `-0.0390`) as the main clean gap — and under `0.7×` global gain shift, `HYP` F1 drops to `0.2540` (`AUPRC = 0.4681`) because `train_channel_zscore` relies on absolute amplitude unless trained with gain jitter / shared-RMS normalization.
3. **High hardware robustness to slips and correlated pad noise:** Even an unaugmented strap CNN holds `0.8983` minimum AUROC across `±1.0 cm` slips and `0.9033` AUROC / `0.7803` AUPRC down to `12 dB` per-pad `MIT-BIH nstdb` noise (`0.8960` / `0.7679` at `6 dB`).
4. **Why $\alpha = 10^{-2}$ (`T_probes_ui_8`) beats `T_probes_loro_8` ($\alpha = 10^{-4}$):** Weakly regularized operators (`||T_probes_loro_8||_F = 4.926` vs. `1.260`, `KIT Fine-FEM` `||T||_F = 2.895`) produce ~`2.3–3.9×` larger output norms, pushing unaugmented clean CNN features out of distribution (`AUPRC = 0.5479` for `T_probes_loro_8` and `0.6292` for `KIT Fine-FEM`).
5. **Quantified Transfer Problem headroom:** Across the real-human `Bratislava 2026` cohort (where `||T||_F = 0.958` matches `T_probes_ui_8` amplitude closely), clean unaugmented evaluation loses **`-0.0174` AUROC** (`0.9035 → 0.8861`), **`-0.0377` AUPRC** (`0.7806 → 0.7429`), and **`-0.0667` Sens@95%Spec** (`0.5935 → 0.5268`).

---

## 2. Multi-Seed All-Task Validation & Transfer Problem Calibration (`section2_100hz_*`)

Section 2 expands the validation to **all four Strodthoff et al. (2021) `PTB-XL` label benchmarks** (`superdiagnostic=5`, `subdiagnostic=23`, `rhythm=12`, `all=71`) at `100 Hz` using **3 random seeds (`42, 43, 44`)** per arm (`XResNet1d-18`, 40 epochs, Volta `torch.float16` AMP, strict `fold 1–8 / 9 / 10` patient-disjoint splits), plus **`arm_b_physics_augmented`** (random slips, `±12°` $SO(3)$ heart tilt, `0.65–1.45×` global gain jitter, and `6–24 dB` pre-referencing per-pad `MIT-BIH nstdb` noise) on `superdiagnostic` and **Frobenius/row norm-matched** matrix controls to isolate exactly where the **Clinical → Strap Transfer Problem** errors come from.

---

### 2.1 Multi-Task 3-Seed Headline Comparison (`fold 10`, `fs = 100 Hz`)

Configs: [section2_100hz_superdiagnostic.yaml](configs/section2_100hz_superdiagnostic.yaml), [section2_100hz_subdiagnostic.yaml](configs/section2_100hz_subdiagnostic.yaml), [section2_100hz_rhythm.yaml](configs/section2_100hz_rhythm.yaml), [section2_100hz_all.yaml](configs/section2_100hz_all.yaml).

| Task (`Classes` / Fold 10 `N`) | Experiment | Macro-AUROC (`mean±std`) | Macro-AUPRC (`mean±std`) | Sens@95%Spec (`mean±std`) | Macro-F1 (`mean±std`) | Brier | ECE | 3-Seed Ensemble `ΔAUROC` (95% CI) | 3-Seed Ensemble `ΔAUPRC` (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`superdiagnostic`** (`5` / `2,158`) | `arm_a_clinical_8lead` *(Ref)* | `0.9073 ± 0.0015` | `0.7878 ± 0.0027` | `0.5930 ± 0.0051` | `0.7159 ± 0.0051` | `0.1006` | `0.0313` | — | — |
| | `arm_b_5pad_bipolar_probes_ui` | `0.8998 ± 0.0033` | `0.7691 ± 0.0099` | `0.5717 ± 0.0157` | `0.7036 ± 0.0041` | `0.1018` | `0.0342` | **`-0.0089`** (`[-0.0126, -0.0047]`) | **`-0.0216`** (`[-0.0301, -0.0127]`) |
| | `arm_b_physics_augmented` | `0.8982 ± 0.0040` | `0.7675 ± 0.0078` | `0.5738 ± 0.0188` | `0.7016 ± 0.0039` | `0.0998` | `0.0340` | **`-0.0130`** (`[-0.0177, -0.0086]`) | **`-0.0275`** (`[-0.0372, -0.0181]`) |
| **`subdiagnostic`** (`23` / `2,158`) | `arm_a_clinical_8lead` *(Ref)* | `0.8972 ± 0.0050` | `0.4230 ± 0.0080` | `0.5820 ± 0.0312` | `0.4075 ± 0.0033` | `0.0313` | `0.0145` | — | — |
| | `arm_b_5pad_bipolar_probes_ui` | `0.8913 ± 0.0116` | `0.4077 ± 0.0092` | `0.5712 ± 0.0255` | `0.3919 ± 0.0056` | `0.0305` | `0.0114` | **`-0.0048`** (`[-0.0167, +0.0076]`) | **`-0.0160`** (`[-0.0442, +0.0072]`) |
| **`rhythm`** (`12` / `2,098`) | `arm_a_clinical_8lead` *(Ref)* | `0.9489 ± 0.0063` | `0.5255 ± 0.0172` | `0.7893 ± 0.0240` | `0.5081 ± 0.0147` | `0.0124` | `0.0064` | — | — |
| | `arm_b_5pad_bipolar_probes_ui` | **`0.9571 ± 0.0031`** | **`0.5463 ± 0.0145`** | **`0.8341 ± 0.0060`** | **`0.5168 ± 0.0133`** | `0.0129` | `0.0071` | **`+0.0074`** (`[-0.0007, +0.0167]`) | **`+0.0170`** (`[-0.0153, +0.0515]`) |
| **`all`** (`71` / `2,198`) | `arm_a_clinical_8lead` *(Ref)* | `0.9083 ± 0.0028` | `0.3328 ± 0.0036` | `0.6234 ± 0.0320` | `0.3191 ± 0.0032` | `0.0167` | `0.0053` | — | — |
| | `arm_b_5pad_bipolar_probes_ui` | **`0.9084 ± 0.0029`** | `0.3236 ± 0.0008` | `0.5959 ± 0.0075` | `0.3157 ± 0.0041` | `0.0171` | `0.0062` | **`+0.0023`** (`[-0.0036, +0.0069]`) | **`-0.0175`** (`[-0.0289, -0.0036]`) |

> **Notes:** All `71/71` SCP classes in `all` (`23/23` in `subdiagnostic`, `12/12` in `rhythm`) had non-zero positive counts in Fold 10. Paired bootstrap 95% CIs (`n_boot = 1,000`) compare 3-seed mean probability ensembles (which sharpens `superdiagnostic` `ΔSens@95%Spec = -0.0330 [-0.0522, -0.0044]`). On **`rhythm`**, the 4-channel sub-pectoral strap consistently matches or slightly outperforms clinical 8-lead (`+0.0074` AUROC, `+0.0448` mean single-seed `Sens@95%Spec`) because rhythm features depend on RR timing and P/f-wave periodicity rather than V1–V6 spatial precordial coverage.

![Multi-Task 3-Seed Comparison](results/figures/section2_100hz/multitask_3seed_comparison.png)

---

### 2.2 Transfer Problem Target Calibration (`superdiagnostic`: 3-Seed Clean vs. Physics-Augmented + Amplitude-vs-Direction Decomposition)

To guide the next Transfer Problem iteration, [eval_suite.py](src/eval_suite.py) evaluated all 3 seeds (`42, 43, 44`) of both clean `arm_b_5pad_bipolar_probes_ui` and physics-augmented `arm_b_physics_augmented` under:
- **Raw transfer matrices** (`T_probes_ui_8`, `T_dipole_8`, `T_fem_8`, `T_probes_loro_8`, `KIT Fine-FEM`, `Bratislava 2026`),
- **Frobenius norm-matched (`normmatched__*`)** variants (`T * ||T_probes_ui_8||_F / ||T||_F`) to remove global scalar gain error, and
- **Per-channel row norm-matched (`rowmatched__*`)** variants (`T[k] * ||T_probes_ui_8[k]||_2 / ||T[k]||_2`) on external cohorts to remove per-channel gain ratio drift while preserving pure spatial pattern/direction mismatch.

#### A. Transfer Matrix Geometry Diagnostics (vs. `T_probes_ui_8`)
| Operator | `||T||_F` | Norm Ratio (`||T||_F / ||T_ui||_F`) | Rel. Diff (Raw) | Rel. Diff (Norm-Matched) | Cosine Similarity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `physics__T_probes_ui_8` *(Ref)* | `1.2604` | `1.000×` | `0.000` | `0.000` | `1.000` |
| `external__bratislava_pooled_emp_8` *(13 Humans)* | `0.9579` | `0.760×` | `0.481` | `0.478` | **`0.886`** |
| `physics__T_fem_8` ($\alpha = 10^{-4}$) | `2.4236` | `1.923×` | `1.317` | `0.678` | `0.770` |
| `physics__T_dipole_8` | `0.9292` | `0.737×` | `0.679` | `0.729` | `0.734` |
| `external__kit_sim_emp_8` *(`KIT` Fine-FEM)* | `2.8949` | `2.297×` | `1.832` | `0.854` | `0.636` |
| `physics__T_probes_loro_8` ($\alpha = 10^{-4}$) | `4.9257` | `3.908×` | `3.510` | `0.994` | `0.506` |

#### B. 3-Seed Stage 3 Stress Comparison (`Arm B Clean` vs. `Arm B Physics-Augmented`)
| Scenario | Clean `Arm B` AUROC | Aug `Arm B` AUROC | Clean `Arm B` AUPRC | Aug `Arm B` AUPRC | Clean `Sens@95%` | Aug `Sens@95%` | `ΔAUROC` (Aug−Clean) | `ΔAUPRC` (Aug−Clean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`physics__T_probes_ui_8` *(Nominal Clean)*** | `0.8998 ± 0.0033` | `0.8982 ± 0.0040` | `0.7691 ± 0.0099` | `0.7675 ± 0.0078` | `0.5717` | `0.5738` | `-0.0016` | `-0.0016` |
| `physics__T_dipole_8` | `0.8875 ± 0.0032` | `0.8838 ± 0.0072` | `0.7484 ± 0.0081` | `0.7447 ± 0.0107` | `0.5376` | `0.5335` | `-0.0038` | `-0.0037` |
| `physics__T_fem_8` (Raw) | `0.8693 ± 0.0066` | `0.8711 ± 0.0054` | `0.7081 ± 0.0145` | `0.7139 ± 0.0090` | `0.4832` | `0.4929` | `+0.0018` | `+0.0059` |
| `normmatched__T_fem_8` | `0.8417 ± 0.0072` | `0.8640 ± 0.0045` | `0.6540 ± 0.0101` | `0.7020 ± 0.0057` | `0.4048` | `0.4831` | **`+0.0223`** | **`+0.0479`** |
| `physics__T_probes_loro_8` (Raw) | `0.7711 ± 0.0119` | `0.7805 ± 0.0142` | `0.5263 ± 0.0209` | `0.5418 ± 0.0210` | `0.2725` | `0.2793` | `+0.0094` | `+0.0156` |
| `normmatched__T_probes_loro_8` | `0.7153 ± 0.0185` | `0.7659 ± 0.0101` | `0.4883 ± 0.0122` | `0.5328 ± 0.0148` | `0.2337` | `0.2736` | **`+0.0506`** | **`+0.0445`** |
| **`external__bratislava_pooled_emp_8` (Raw)** | `0.8779 ± 0.0061` | `0.8802 ± 0.0016` | `0.7288 ± 0.0101` | **`0.7390 ± 0.0033`** | `0.5037` | **`0.5266`** | `+0.0023` | **`+0.0102`** |
| `normmatched__bratislava_pooled_emp_8` | `0.8769 ± 0.0070` | `0.8799 ± 0.0037` | `0.7331 ± 0.0119` | `0.7396 ± 0.0055` | `0.5069` | `0.5267` | `+0.0030` | `+0.0065` |
| `rowmatched__bratislava_pooled_emp_8` | `0.8795 ± 0.0035` | `0.8809 ± 0.0010` | `0.7372 ± 0.0070` | `0.7411 ± 0.0008` | `0.5135` | `0.5267` | `+0.0014` | `+0.0038` |
| `external__bratislava_lopo_summary` (13 LOPO) | `0.8767 ± 0.0060` | `0.8794 ± 0.0018` | `0.7269 ± 0.0098` | `0.7375 ± 0.0035` | `0.5004` | `0.5253` | `+0.0027` | `+0.0106` |
| `normmatched__bratislava_lopo_summary` | `0.8748 ± 0.0069` | `0.8788 ± 0.0038` | `0.7293 ± 0.0117` | `0.7375 ± 0.0056` | `0.5002` | `0.5240` | `+0.0040` | `+0.0082` |
| **`external__kit_sim_emp_8` (Raw)** | `0.8186 ± 0.0075` | `0.8273 ± 0.0065` | `0.6099 ± 0.0137` | `0.6302 ± 0.0116` | `0.3610` | `0.3857` | `+0.0086` | `+0.0203` |
| `normmatched__kit_sim_emp_8` | `0.7477 ± 0.0159` | `0.8015 ± 0.0133` | `0.5160 ± 0.0107` | `0.5895 ± 0.0150` | `0.2563` | `0.3260` | **`+0.0537`** | **`+0.0735`** |
| `rowmatched__kit_sim_emp_8` | `0.7042 ± 0.0211` | `0.7573 ± 0.0199` | `0.4704 ± 0.0209` | `0.5364 ± 0.0275` | `0.2457` | `0.2746` | **`+0.0532`** | **`+0.0660`** |
| `slip__summary` (mean of 6 slips) | `0.8982 ± 0.0032` | `0.8971 ± 0.0040` | `0.7664 ± 0.0096` | `0.7655 ± 0.0078` | `0.5693` | `0.5702` | `-0.0011` | `-0.0009` |
| `slip__inf_1.0cm` | `0.8934 ± 0.0037` | `0.8945 ± 0.0033` | `0.7569 ± 0.0106` | `0.7615 ± 0.0066` | `0.5532` | `0.5649` | `+0.0011` | `+0.0046` |
| `tilt__pos12deg` / `tilt__neg12deg` | `0.8851` / `0.8838` | `0.8882` / `0.8875` | `0.7388` / `0.7415` | `0.7447` / `0.7489` | `0.5280` / `0.5223` | `0.5434` / `0.5347` | `+0.0031` / `+0.0037` | `+0.0059` / `+0.0074` |
| **`gain__0.7x`** *(30% attenuation)* | `0.8849 ± 0.0033` | **`0.8944 ± 0.0019`** | `0.7306 ± 0.0104` | **`0.7593 ± 0.0058`** | `0.5137` | **`0.5643`** | **`+0.0095`** | **`+0.0287`** |
| `gain__1.4x` *(40% boost)* | `0.8878 ± 0.0047` | **`0.8955 ± 0.0061`** | `0.7520 ± 0.0091` | **`0.7643 ± 0.0099`** | `0.5477` | **`0.5711`** | `+0.0078` | `+0.0123` |
| `noise_per_pad__12dB` / `6dB` | `0.8989` / `0.8933` | `0.8971` / `0.8937` | `0.7685` / `0.7594` | `0.7666` / `0.7611` | `0.5670` / `0.5534` | `0.5714` / `0.5617` | `-0.0019` / `+0.0004` | `-0.0018` / `+0.0016` |
| `arm_c1_zeroshot__probes_inv` / `fem_inv` | `0.8892` / `0.8578` | *(uses Arm A)* | `0.7570` / `0.6978` | *(uses Arm A)* | `0.5542` / `0.4631` | — | — | — |

> **Specific `HYP` Recovery Under Physics Augmentation (`3`-seed mean):** Clean nominal `HYP` sits at `AUROC = 0.8773`, `AUPRC = 0.6056`, `F1 = 0.5655` (`Arm B clean`) vs. `0.8570 / 0.5778 / 0.5373` (`Arm B aug`). Under **`gain__0.7x`**, clean `Arm B` `HYP` collapses to `AUROC = 0.8289 / AUPRC = 0.4727 / F1 = 0.2879`, whereas `arm_b_physics_augmented` recovers to **`0.8436 / 0.5495 / 0.4336`** (`+0.0768` `HYP` AUPRC, `+0.1457` `HYP` F1). Notice too that norm-matching `KIT` and `T_probes_loro` actually hurts clean `Arm B` (`0.8186 → 0.7477` and `0.7711 → 0.7153`) because dividing out their `2.3–3.9×` norm inflation shrinks poorly aligned signals (cosine sim `0.51–0.64`) below training z-score operating magnitude, which physics augmentation (`0.65–1.45×` gain jitter) restores by `+0.054` / `+0.051` AUROC and `+0.074` / `+0.045` AUPRC.

![Transfer Problem Error Decomposition](results/figures/section2_100hz/transfer_problem_decomposition.png)

---

### 2.3 Regional & Rhythm Granularity (`subdiagnostic`, `rhythm`, `all`)

#### A. `subdiagnostic` (`23` Classes — 3-Seed Clean & Seed-42 Cross-Anatomy Blind Spots)
| Subclass | Fold 10 `N` | `Arm A` AUROC | `Arm B` AUROC | `ΔAUROC` (B−A) | `Arm A` AUPRC | `Arm B` AUPRC | `ΔAUPRC` (B−A) | Bratislava AUROC (`Δ vs A₄₂`) | `KIT` AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ISCI`** *(subendocardial ischemia)* | `40` | `0.9265` | `0.8951` | **`-0.0313`** | `0.3336` | `0.3008` | `-0.0328` | `0.8837` (`-0.0475`) | `0.8133` |
| **`LMI`** *(lateral MI)* | `20` | `0.8649` | `0.8408` | **`-0.0241`** | `0.0673` | `0.0455` | `-0.0218` | `0.8708` (`+0.0120`) | `0.7645` |
| **`IVCD`** *(non-spec. intravent. delay)* | `79` | `0.6861` | `0.6669` | **`-0.0192`** | `0.1059` | `0.1092` | `+0.0032` | `0.7122` (`+0.0411`) | `0.6344` |
| **`AMI`** *(anterior MI)* | `306` | `0.9452` | `0.9315` | **`-0.0137`** | `0.7785` | `0.7410` | **`-0.0375`** | `0.9112` (`-0.0321`) | `0.7905` |
| **`LAFB/LPFB`** *(fascicular block)* | `179` | `0.9568` | `0.9472` | `-0.0096` | `0.7755` | `0.7253` | **`-0.0502`** | `0.9274` (`-0.0296`) | `0.9028` |
| **`CLBBB`** *(complete LBBB)* | `54` | `0.9936` | `0.9862` | `-0.0074` | `0.9315` | `0.9238` | `-0.0077` | `0.9987` (`+0.0040`) | `0.9841` |
| **`IRBBB`** *(incomplete RBBB)* | `112` | `0.9559` | `0.9514` | `-0.0045` | `0.6230` | `0.5708` | **`-0.0522`** | `0.9212` (`-0.0417`) | `0.6862` |
| **`STTC`** *(ST/T change)* | `222` | `0.8658` | `0.8611` | `-0.0046` | `0.4524` | `0.4423` | `-0.0101` | `0.8690` (`-0.0028`) | `0.7726` |
| **`_AVB`** *(AV block)* | `82` | `0.9420` | `0.9384` | `-0.0036` | `0.4451` | `0.4431` | `-0.0020` | `0.9284` (`-0.0083`) | `0.9248` |
| **`IMI`** *(inferior MI)* | `327` | `0.9124` | `0.9121` | `-0.0003` | `0.7055` | `0.6990` | `-0.0064` | `0.8852` (`-0.0239`) | `0.8280` |
| **`LVH`** *(left vent. hypertrophy)* | `214` | `0.9226` | `0.9227` | `+0.0002` | `0.6749` | `0.6774` | `+0.0025` | `0.8988` (`-0.0344`) | `0.8796` |
| **`CRBBB`** *(complete RBBB)* | `54` | `0.9966` | `0.9979` | `+0.0013` | `0.8905` | `0.9015` | `+0.0110` | `0.9984` (`+0.0008`) | `0.9923` |
| **`NST_`** *(non-spec. ST)* | `77` | `0.8245` | `0.8276` | `+0.0031` | `0.1885` | `0.1744` | `-0.0141` | `0.8283` (`+0.0140`) | `0.7472` |
| **`NORM`** *(normal ECG)* | `963` | `0.9254` | `0.9291` | `+0.0037` | `0.8938` | `0.8987` | `+0.0049` | `0.9086` (`-0.0174`) | `0.8517` |
| **`ISC_`** *(ischemia, unspec.)* | `128` | `0.9479` | `0.9532` | `+0.0053` | `0.6358` | `0.6638` | `+0.0280` | `0.9525` (`+0.0003`) | `0.9151` |
| **`ISCA`** *(anterior ischemia)* | `93` | `0.8968` | `0.9070` | `+0.0102` | `0.2869` | `0.3150` | `+0.0281` | `0.8944` (`+0.0145`) | `0.7955` |
| **`LAO/LAE`** *(left atrial enlarg.)* | `42` | `0.7445` | `0.7601` | `+0.0156` | `0.0700` | `0.0802` | `+0.0102` | `0.7479` (`-0.0083`) | `0.7460` |
| *Low-count classes (`N ≤ 12`)* | — | — | — | — | — | — | — | — | — |
| `PMI` (`2`), `SEHYP` (`2`), `RVH` (`12`), `RAO/RAE` (`10`), `WPW` (`8`), `ILBBB` (`8`) | `2–12` | `0.83–0.98` | `0.73–0.98` | `-0.134` to `+0.030` | `0.02–0.26` | `0.04–0.17` | `-0.090` to `+0.029` | `0.82–0.96` | `0.74–0.93` |

*(Seed-42 `subdiagnostic` stress totals: Clean `0.9016 / 0.4188` vs. Bratislava raw `0.8958 / 0.4084`, Bratislava norm-matched `0.8911 / 0.4056`, KIT raw `0.8319 / 0.2981`, Gain `0.7×` `0.9004 / 0.4056`, Noise `6 dB` `0.8928 / 0.3935`.)*

![Subdiagnostic Regional Gaps](results/figures/section2_100hz/subdiagnostic_regional_gaps.png)

#### B. `rhythm` (`12` Classes) & `all` (`71` Statements)
- **`rhythm` (`12` classes, `3`-seed mean):** Key rhythms stay virtually identical or favor `Arm B`: `AFIB` (`N=152`): `Arm A 0.9799 / 0.9392` vs. `Arm B 0.9821 / 0.9363` (AUROC/AUPRC); `PACE` (`N=28`): `0.9269 / 0.6916` vs. `0.9562 / 0.7782`; `STACH` (`N=82`): `0.9947 / 0.9265` vs. `0.9871 / 0.9164`; `SR` (`N=1,674`): `0.9474 / 0.9831` vs. `0.9438 / 0.9816`; `SARRH` (`N=77`): `0.9376 / 0.4585` vs. `0.9190 / 0.3842`; `SBRAD` (`N=64`): `0.9617 / 0.6933` vs. `0.9507 / 0.6697`. On seed-42 stress eval, `rhythm` retains **`0.9588` AUROC / `0.5396` AUPRC** on Bratislava (`KIT` `0.9374 / 0.5192`, `6 dB` noise `0.9370 / 0.5161`).
- **`all` (`71` statements, `3`-seed mean):** Overall Macro-AUROC matches clinical 8-lead (`0.9084` vs. `0.9083`), while Macro-AUPRC trails by `-0.0175` (ensemble bootstrap). Among codes with `N ≥ 15`, the largest `Arm B − Arm A` deficits mirror the exact high/lateral-precordial & vertical-axis blind spots seen in `subdiagnostic`: `LPFB` (`N=18`, `ΔAUROC -0.0569`, `ΔAUPRC -0.0619`), `AMI` (`N=35`, `-0.0513`), `LMI` (`N=20`, `-0.0485`), `LVOLT` (`N=18`, `-0.0278`), `VCLVH` (`N=87`, `-0.0237`, `ΔAUPRC -0.0421`), and `NST_` (`N=77`, `-0.0178`). Under seed-42 stress, `all` drops from `0.9080 / 0.3247` (clean) to `0.8923 / 0.3077` (Bratislava raw) and `0.8454 / 0.2374` (`KIT`).

---

### 2.4 Actionable Handoff to the Transfer Problem

The Section 2 error decomposition cleanly separates the gap between clinical 8-lead ECG and the sub-pectoral chest strap into **five measurable components**:

1. **Pure 4-Channel Spatial Compression Loss (`-0.0048` to `-0.0089` AUROC, `-0.0160` to `-0.0216` AUPRC):**
   - Localized specifically to anterior/lateral/posterior wall ischemia/infarction and vertical fascicular axes (`ISCI`, `LMI`, `AMI`, `LPFB`, `LAFB/LPFB`) because all `5` electrodes lie in a horizontal ring at `Z = 114.0 cm` (sub-pectoral). **Arrhythmias (`rhythm`) and complete bundle branch blocks (`CLBBB`, `CRBBB`) suffer virtually zero loss.**
2. **Global Gain & Per-Channel Gain Ratio (`Bratislava` raw `0.8779 / 0.7288` → row-matched `0.8795 / 0.7372`):**
   - Simply rescaling `||T_brat||_F` or its 4 channel row norms explains **only `+0.0016` AUROC (`+0.0084` AUPRC)** of Bratislava shift cleanly, meaning **scalar amplitude scaling alone is NOT the bottleneck on real human patients** (where `T_probes_ui_8` already matches `||T_brat||_F` within `0.76×` and cosine similarity `0.886`).
   - However, **amplitude calibration + gain jitter during CNN training** is essential for robustness when patient chest-wall attenuation varies (`gain__0.7x`: `arm_b_physics_augmented` lifts `AUPRC +0.0287` and rescues `HYP` F1 `0.2879 → 0.4336`) and protects against ill-conditioned matrix scale jumps (`normmatched__kit` & `normmatched__loro`: `+0.051` to `+0.054` AUROC).
3. **Mechanics & Hardware Robustness (Solved by Placement + Per-Pad Noise):**
   - Even unaugmented models keep `0.8982` mean AUROC across `±0.5–1.0 cm` slips and `0.8933` at `6 dB` per-pad `MIT-BIH nstdb` noise (`arm_b_physics_augmented` nudges `slip__inf_1.0cm` to `0.8945`, `tilt ±12°` by `+0.0034`, and Bratislava `Sens@95%Spec` from `0.5037 → 0.5266`).
4. **Residual Cross-Anatomy Transfer Gap (`~ -0.018` AUROC / `-0.029` AUPRC on Bratislava; `~ -0.07` AUROC / `-0.14` AUPRC on `KIT`):**
   - Even after **both** row-norm matching **and** Stage 4 physics augmentation (`arm_b_physics_augmented`), evaluating on `Bratislava 2026` drops from `0.8982 / 0.7675` (nominal) to **`0.8809 / 0.7411`**, hitting **`ISCI` (`-0.0475`), `IRBBB` (`-0.0417`), `LVH` (`-0.0344`), `AMI` (`-0.0321`), and `LAFB/LPFB` (`-0.0296`)** hardest.
5. **What the Next Transfer Problem Iteration Should Target:**
   - **Priority 1 — Close the `T_probes,8` (`rel_diff = 0.478`, cosine `0.886`) vs. Real Human Gap:** Train/regularize `T` (or hybrid Bayesian shrinkage / morphed multi-torso FEM + `Bratislava`/`KIT`/`EDGAR` BSPM cohorts under strict patient-disjoint LOPO validation, as permitted by `AGENTS.md`) to cut the directional mismatch error on `ISCI/AMI/LVH/IRBBB`.
   - **Priority 2 — Pair Transfer Improvements with Moderate Gain/Tilt Augmentation (or Per-Patient Baseline Calibration):** Stage 4 physics augmentation cuts cross-anatomy `Sens@95%Spec` loss in half (`0.5037 → 0.5266` on Bratislava) and fixes `0.7×` attenuation on `HYP`, though tightening `gain_range` slightly from `[0.65, 1.45]` (or pairing with amplitude calibration) could avoid the slight clean `HYP` trade-off (`0.8773 → 0.8570`).
   - **Priority 3 — Re-assess Inverse Reconstruction (`Arm C`) Only After Forward `T` Improves:** With `T_probes_strap_to_8` achieving `0.8892` AUROC zero-shot on the clinical 8-lead CNN (`arm_c1`), improving the conditioning and cross-anatomy fidelity of `T` directly improves both on-strap inference (`Arm B`) and clinical reconstruction (`Arm C`).
