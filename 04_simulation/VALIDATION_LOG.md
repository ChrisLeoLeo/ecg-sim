# Simulation Validation & Benchmark Log

Structured verification record across **Tier 1** (analytical FEM solver), **Tier 2** (3D cardiac Eikonal/TMP + virtual 12-lead + NSTDB noise), **Step 3** (clinical 12-lead transfer bridge & slip separation), **Step 4** (native desktop GUI, sparse `HeartLeadOperator`, & responsiveness polish), and **Tier 3** (BodyParts3D conductivity/`scikit-fem` stiffness audit + independent KIT fine-FEM & real-human Bratislava/KIT clinical BSPM validation).

---

## Summary Status

| Stage | Scope | Verification Script | Status |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Step 1)** | Analytical spheres, Helmholtz reciprocity, BodyParts3D torso P1-FEM | [test_tier1_validation.py](tests/test_tier1_validation.py) | **4/4 PASSED** (`413.54 s`) |
| **Tier 2 (Step 2)** | LPS anatomy, 10 heart partitions, 12-lead ECG, pathologies, NSTDB | [test_tier2_12lead.py](tests/test_tier2_12lead.py) | **4/4 PASSED** (`233.40 s`) |
| **Step 3** | 3D orthogonality, regional heatmaps, `T_fem_8` / `T_dipole_8`, slips | [test_step3_clinical_transfer.py](tests/test_step3_clinical_transfer.py) | **2/2 PASSED** (`572.59 s`) |
| **Step 4 (Initial + Polish)** | `HeartLeadOperator`, `rtol` cache, PyQt5/PyVista UI, precache, reload | [test_step4_desktop_app.py](tests/test_step4_desktop_app.py) | **4/4 PASSED** (`765.82 s`) |
| **Tier 3A — Physics Audit** | 22-tag Gmsh audit, 2D slices, `scikit-fem` cross-check, Brody/lung ablation | [audit_bodyparts3d_conductivity.py](scripts/audit_bodyparts3d_conductivity.py) | **PASSED** (`528.23 s`) |
| **Tier 3B — External BSPM** | Bratislava (13 humans, pooled + per-ch), KIT Fine-FEM (8 sites), KIT Clinical (39 runs), probes-only ablation, 8-layout ranking | [validate_tier3_external_bspm.py](scripts/validate_tier3_external_bspm.py) | **PASSED** (`639.95 s`) |

---

## Tier 1: P1-FEM Lead-Field Solver Verification (Step 1)

- **Reference Mesh (`Torso with organs.msh`, `zenodo.11047831`):**
  - `1,177,711` nodes, `6,815,244` tetrahedra (`1,703,047` `HeartWall` tets), `36,764` outer skin faces (`18,384` outer skin nodes), `22` organ compartments.
  - Torso span: `X = 41.01 cm`, `Y = 27.06 cm`, `Z = 84.51 cm`.
  - Sparse stiffness matrix: `17,222,963` nonzeros; cached load: `0.807 s`; FEM assembly: `16.148 s`; PyAMG setup: `9.764 s`.
- **Test Results (`pytest -s -v tests/test_tier1_validation.py` — 4/4 Passed in `413.54 s`):**
  1. **Centered Analytical Sphere Dipole:** Relative $L_2$ error = **`0.2823%`**, Pearson $r =$ **`0.999999`** (pass threshold: $< 3\%$).
  2. **Eccentric Analytical Sphere Dipole (Image Series):** Relative $L_2$ error = **`0.6223%`**, Pearson $r =$ **`0.999984`** (pass threshold: $< 5\%$).
  3. **Helmholtz Reciprocity Symmetry ($\boldsymbol{\Psi}_k^T \mathbf{e}_m = \boldsymbol{\Psi}_m^T \mathbf{e}_k$):** Max relative error = **`1.46e-09`** across tested electrode pairs.
  4. **10-Electrode Mid-Thorax Torso Benchmark (`rtol = 1e-10`):** Mean **`13.6145 s`** / electrode (`min = 13.2256 s`, `max = 15.0311 s`, `28.4` CG iters mean, max relative residual `9.73e-11`).
- **Artifacts:** [step1_benchmark_report.txt](logs/step1_benchmark_report.txt).

---

## Tier 2: Cardiac Eikonal/TMP Engine, Virtual 12-Lead & NSTDB Noise (Step 2)

- **Anatomy & Compartmentalization:** Verified LPS orientation (`+X = Left`, `-Y = Anterior`, `+Z = Superior`), insulating fibrous AV ring exclusion (`sum(W12_vent) = 4.6e-15`), and `0.35x` RV wall effective coupling (`RVOT`, `RV_FreeWall`) restoring physiological ~3:1 LV-to-RV mass dominance.
- **Test Results (re-run after `ischemia_severity` + Dijkstra cache update: `pytest -s -v tests/test_tier2_12lead.py` — 4/4 Passed in `233.40 s`):**
  1. `test_anatomical_axes_and_heart_partitions`: Partitioned `403,169` heart nodes / `1,703,047` heart tets across all 10 regions (`RA`, `LA`, `Septum`, `RVOT`, `RV_FreeWall`, `LV_Apex`, `LV_Anterior`, `LV_Lateral`, `LV_Inferior`, `LV_Posterior`).
  2. `test_virtual_12lead_normal_physiology`: QRS width = **`80.0 ms`**, max QRS ptp = **`2.709 mV`** (`Lead I R = +2.493 mV, netQRS = +2.278 mV`; `Lead II netQRS = +1.236 mV`; `aVR = -1.711 mV`; `V1 -> V6` R-progression `-0.296 -> +1.353 mV`).
  3. `test_pathology_suite_signatures`: `RBBB = 154.0 ms`, `LBBB = 136.0 ms`, localized acute STEMIs (`Ant V2-V4 = +0.776 mV`, `Inf = +0.777 mV`, `Lat = +1.029 mV`, reciprocal `V1-V2` in posterior STEMI = `-0.467 mV`), Long QT V5 T-peak shift **`+116.0 ms`** (`566.0 -> 682.0 ms`), AFib V1 f-wave `std = 6.1 uV`.
  4. `test_nstdb_noise_decoder_and_snr_toggle`: Exact WFDB Format-212 + first-sample + 16-bit checksum verification on PhysioNet `bw`, `ma`, `em` tracks, strict `Clean (OFF)` zero-diff identity, and calibrated SNR mixing.
- **Known Calibration Caveats:** Documented in Section 2 of [03_locked_simulation_spec.md](03_locked_simulation_spec.md) (`V2–V3` T-wave inversion, `~2.5 mV` normal Lead I QRS gain, maximal `1.0` default STEMI mitigated via `ischemia_severity`).
- **Artifacts:** [tier2_virtual_12lead_ecg.png](logs/tier2_virtual_12lead_ecg.png), [tier2_heart_partitions_and_electrodes.png](logs/tier2_heart_partitions_and_electrodes.png).

---

## Step 3: Clinical Transfer Bridge & 3D Orthogonality (Step 3)

- **Test Results (`pytest -s -v tests/test_step3_clinical_transfer.py` — 2/2 Passed in `572.59 s`):**
  1. `test_algebraic_8_to_12_and_referencing_modes`: Exact 8<->12 Einthoven/Goldberger matrix roundtrip (`< 1e-12`), `bipolar`/`shared_ref`/`avg_ref` referencing, explicit LPS axis labels, and $SO(3)$ 3×3 dipole rotation.
  2. `test_step3_clinical_transfer_bridge_and_exports`:
     - **`ischemia_severity` Check (V3 ST shift):** `1.0 -> 0.875 mV`, `0.25 -> 0.219 mV` (**`ratio = 0.250`**).
     - **Layout A (Flat horizontal `Z = 1.195 m`) vs. Layout B (Staggered `5 cm`, `Z = 1.170–1.225 m`):**
       - `Z (Superior-Inferior)` energy share: **`0.6%` -> `6.7%`** (~11× gain)
       - $\kappa_{3D}$: **`83.13` -> `3.64`** (22.8× better 3D conditioning)
       - Effective rank: **`1.691` -> `1.878`**
       - Held-out inverse `Strap -> 8` $R^2$: **`0.8154` -> `0.8941`**
     - **Multi-Region `T_fem_8` vs. Pure Dipole `T_dipole_8` (Held-Out Set):**
       - `T_fem_8` overall held-out **$R^2 = 0.9631$** (`NRMSE = 0.1827`, Ridge `alpha = 0.001`), beating `T_dipole_8` (`R^2 = 0.9437`, `NRMSE = 0.2256`).
       - Per unseen pathology $R^2$: `ischemia_posterior = 0.9787`, `pvc_lv_inferior = 0.8995`, `long_qt = 0.9824`, `afib = 0.9813`, `ischemia_anterior@0.25 = 0.9848`.
     - **Separate Small-Slip Perturbations (Layout B, `±0.5` & `±1.0 cm` neighbor skin nodes):**
       - `sup_0.5cm` (`0.78 cm` actual): `heldout_R2 = 0.9630`, `corr = 0.9984`, `nrmse = 0.0656`
       - `inf_0.5cm` (`0.77 cm` actual): `heldout_R2 = 0.9665`, `corr = 0.9980`, `nrmse = 0.0729`
       - `sup_1.0cm` (`1.03 cm` actual): `heldout_R2 = 0.9609`, `corr = 0.9966`, `nrmse = 0.1063`
       - `circ_left_1.0cm` (`0.78 cm` actual): `heldout_R2 = 0.9665`, `corr = 0.9957`, `nrmse = 0.0936`
- **Artifacts:** [step3_strap_transfer_comparison.png](logs/step3_strap_transfer_comparison.png), [step3_transfer_report.txt](logs/step3_transfer_report.txt).

---

## Step 4: Native Desktop Studio, Responsiveness & UX Polish (Step 4)

- **Baseline Step 4 Verification (`test_step4_desktop_app.py` — initial 4/4 Passed in `597.04 s`):**
  - Sparse `HeartLeadOperator` build = `3.83 s`, 3-channel live evaluation = `0.144 s` (matching volumetric chunked assemblers to `< 1e-11`).
  - PyVista skin (`>30k` cells), 10-region HeartWall (`>50k` cells), and `7 cm` Strap-Band overlay verified.
- **Polish Pass Verification (`pytest -s -v tests/test_step4_desktop_app.py` — 4/4 Passed in `765.82 s`):**
  - **Sub-Pectoral Default & Controls:** Verified sub-pectoral staggered default (`Z = 115.5 cm`, `Width = 7.0 cm`, 4 active pads), active/inactive table checkboxes toggling channels live (`4 -> 3` active pads drops `3 -> 2` channels and restores), `1e-4` interactive `rtol` choice, metric tooltips + `? Help` dialog, and Windows `Launch_ECG_Studio.bat` (`pythonw.exe -m src.desktop_app`).
  - **Auto-Named Exports & Layout Reloading:** Verified auto-generated export folder naming (`Z115.5cm_W7.0cm_SharedRef_k...`), full `ui_layout` metadata round-trip restoring inactive pads + strap Z/width + `ref_electrode`, legacy Step 3 metadata loading (`Z114.8-W6.0-Bipolar`), and clean separation from `slip_transfer_variants.*` & `synthetic_stress_beats.npz`.
  - **Offline Precaching CLI (`scripts/precache_belt.py --dry-run`):** Verified `109` spatial nodes selected around `Z = 115.5 +/- 3.5 cm` (`2.5 cm` full circumference) cleanly without cold solves (`18.27 s`).
  - **Post-Polish Speedup Benchmarks (`src.__all__` = `56` symbols, BLAS `project_regional_weights` + unipolar cache + `reapply_noise` + in-place Matplotlib `Line2D` reuse):**
    - `1st evaluate_live` (cold beat build `U` + unipolar caching): `35.22 s` $\to$ **`15.52 s`** (backgrounded in `QThread` so UI stays responsive).
    - `2nd evaluate_live` (referencing switch on cached beat): `5.21 s` $\to$ **`0.218 s`** (~`24x` faster).
    - `reapply_noise` (SNR / clean toggle): `4.82 s` $\to$ **`0.0039 s`** (in-place Matplotlib `Line2D.set_ydata` preserves artist IDs cleanly).
- **Artifacts & Visual Check:** [step4_desktop_app_preview.png](logs/step4_desktop_app_preview.png).

---

## Tier 3A: BodyParts3D Conductivity & Independent `scikit-fem` Audit (GCP `ecg-sim-vm`)

Executed via [audit_bodyparts3d_conductivity.py](scripts/audit_bodyparts3d_conductivity.py) (`528.23 s`, exit code `0`) on Ubuntu 24.04 (`n2-standard-8`, `scikit-fem 12.0.2`).

- **Component A — Raw Gmsh 22-Tag & Cache Parity:** All `22` surviving organ regions (`1,177,711` nodes, `6,815,244` tets, `0` slivers removed) match explicitly in `DEFAULT_CONDUCTIVITIES` with exact array parity between fresh `.msh` parsing (`22.553 s`) and `.cached_fem.npz` (`0.613 s`). Anatomically verified volumes: Total Torso `39.719 L`, `LungLeft = 1.469 L` (`0.07 S/m`), `LungRight = 1.654 L` (`0.07 S/m`), `HeartWall = 225.09 cm^3` (`0.25 S/m`), `BloodHeartLeft = 155.13 cm^3` (`0.65 S/m`), `BloodHeartRight = 200.68 cm^3` (`0.65 S/m`); `HeartWall` centroid `[2.98, -12.53, 122.03] cm`.
- **Component B — Point-in-Tet 2D Slices (`9.372 s`):** Exact barycentric cross-sections (`Axial`, `Coronal`, `Sagittal` through `HeartWall` centroid) verify chamber cavities, septum, great vessels, and bilateral lungs in LPS coordinates.
- **Component C — Independent `scikit-fem` Cross-Check:**
  - **C1 (4-Tissue Phantom, `3,192` nodes / `16,555` tets vs. `spsolve`):** Stiffness rel. Frobenius diff `= 2.03e-16`, `Psi` rel. $L_2 = 4.39\times 10^{-14}$, LeadField rel. $L_2 = 1.29\times 10^{-12}$.
  - **C2 (Real 12 cm Multi-Organ Heart Crop, `816,486` nodes / `4,714,802` tets spanning all `22` organs vs. `skfem` + CG `1e-12`):** Stiffness rel. Frobenius diff **`= 1.74e-16`**, $2\sigma$ scaling check **`= 1.85e-16`**, `Psi` rel. $L_2 =$ **`1.73e-12`**, LeadField rel. $L_2 =$ **`8.78e-10`**.
- **Component D — Full 6.8M-Tet Integrity, Reciprocity & Brody/Lung Ablation:**
  - Matrix symmetry error `2.24e-17`; interior zero row-sum across `1,177,698` interior nodes `3.56e-15` (relative to mean diagonal); positive energy (`min x^T K x = 2.2947e-03`); `virtual_12lead_cache.npz` max rel. $L_2$ parity across `RA, LA, V2, V5` = **`1.34e-13`**; Helmholtz reciprocity `2.23e-12` (`LA<->RA`) and `4.10e-13` (`V5<->V2`).
  - **4-Condition Ablation (`Lead I` / `V5-V2`):**
    - `Baseline_Heterogeneous`: Brody Rad/Tan = **`0.9959`** / **`1.0504`** (`RMS = 67.42` / `125.20`).
    - `Homogeneous_0.20`: Brody = `0.7409` / `0.7092` (vector shift `52.35%` / `37.17%`).
    - `No_Brody_Blood_0.20`: Brody plunges to **`0.6830`** / **`0.6462`** (vector shift `40.53%` / `39.32%`), proving high-$\sigma$ intracardiac blood physics.
    - `No_Lung_Insulator_0.20`: Brody preserved (`0.9929` / `1.0324`), far-field `Lead I` RMS increases `67.42 -> 81.05` (`25.43%` shift vs. `13.43%` on `V5-V2`), proving lung insulation physics.
- **Artifacts:** [bodyparts3d_conductivity_audit.md](logs/tier3_audit/bodyparts3d_conductivity_audit.md), [bodyparts3d_conductivity_slices.png](logs/tier3_audit/bodyparts3d_conductivity_slices.png), [bodyparts3d_ablation_comparison.png](logs/tier3_audit/bodyparts3d_ablation_comparison.png).

---

## Tier 3B: External Clinical BSPM, Per-Channel Audit & Probes-Only Ablation

Executed via [validate_tier3_external_bspm.py](scripts/validate_tier3_external_bspm.py) (`639.95 s`, exit code `0`) using **zero external patient tuning** (`T_fem_8`, `T_probes_8`, `T_dipole_8`, and `T_fem_v6` fitted solely on BodyParts3D):

1. **Test 3A — Bratislava 2026 Challenge (`13` Real Human Patients `P001`–`P036`, 128 BSPM + 6 Limb Leads):**
   - `Layout A (Flat 4)`: Zero-shot `T_fem_8` pooled mean $r =$ **`0.944`** (median `0.961`), unweighted ch median $r =$ **`0.982`** (`IQR 0.064`), $R^2_{\text{raw}} = 0.866$, $R^2_{\text{gain}} =$ **`0.887`** vs. 12-patient `LOPO` $r = 0.947$ / $R^2_{\text{gain}} = 0.895$.
   - `Sub-Pec 4 (Stag)`: Zero-shot `T_fem_8` pooled mean $r =$ **`0.924`** (`median 0.910`), unweighted ch median $r =$ **`0.981`** (`IQR 0.031`), $R^2_{\text{raw}} = 0.703$, $R^2_{\text{gain}} =$ **`0.850`**.
   - `Layout B (Stag 4)`: Zero-shot `T_fem_8` pooled mean $r =$ **`0.925`** (`median 0.966`), unweighted ch median $r =$ **`0.977`** (`IQR 0.102`), $R^2_{\text{raw}} = 0.827$, $R^2_{\text{gain}} =$ **`0.855`**.
   - `Sub-Pec 6 Wrap`: Zero-shot `T_fem_8` pooled mean $r =$ **`0.863`** (`median 0.912`), unweighted ch median $r =$ **`0.964`** (`IQR 0.186`), $R^2_{\text{raw}} = 0.701$, $R^2_{\text{gain}} =$ **`0.752`**.
   - **Per-Channel `Sub-Pec 4` & `P027 E3-E1` Diagnosis:** `E2-E1` median `0.985` (`IQR 0.014`, min `0.853`), `E4-E1` median `0.988` (`IQR 0.010`, min `0.821`), `E3-E1` median `0.954` (`IQR 0.308`, min `0.009` on `P004`, `0.319` on `P027`). True `E3-E1` RMS strongly predicts channel $r$ across the 13 patients (**Spearman $\rho = 0.786, p = 0.0015$**): all 8 patients with RMS $\ge 0.129\text{ mV}$ achieve $r = 0.933\text{–}0.996$, while low-RMS transition-zone patients (`P004 0.064 mV`, `P027 0.066 mV`, `P036 0.082 mV`, `P020 0.123 mV`) flip polarity and are masked in pooled $r$ by high-variance `E4-E1` (`13.5×`–`22.1×` larger $\text{RMS}^2$).
2. **Test 3A/3B/3C Source-Covariance Ablation (`30 Probes Only` vs. `30 Probes + 8 Synthetic Beats`):**
   - **Bratislava (`13` humans):** Geometry-only `T_probes_ui_8` ($\alpha = 10^{-2}$, zero synthetic beats) outperforms `T_fem_8` on **7/8 layouts** in pooled $r$ and **8/8 layouts** in $R^2_{\text{raw}}$ (`+0.028` to `+0.143`) and $R^2_{\text{gain}}$ (`+0.018` to `+0.065`): `Layout A` **`0.959`** ($R^2_{\text{raw}} = 0.908, R^2_{\text{gain}} = 0.918$), `Sub-Pec 4` **`0.933`** (`0.824 / 0.872`), `Layout B` **`0.946`** (`0.855 / 0.896`), `Sub-Pec 6` **`0.885`** (`0.755 / 0.789`) — beating `T_dipole_8` across all 4 core layouts. Lightly regularized `LORO` drops on Bratislava sub-pectoral layouts (`0.888`, `0.775`) under ~20 mm anatomical mismatch.
   - **KIT Fine-FEM (`8` pacing sites, `6.11 mm` registration):** `T_probes_loro_8` achieves the highest correlation on all 8 layouts (`0.912–0.975`, e.g., `Layout A 0.975 / R^2_gain 0.933`, `Layout B 0.974 / 0.923`), while `T_probes_ui_8` ($\alpha = 10^{-2}$) reaches `0.970 / 0.910` (`Layout A`) and `0.969 / 0.909` (`Layout B`).
   - **KIT Clinical (`39` runs, `V1..V6`):** Parity within `±0.014` $r$ (`Layout A`: `0.961` full vs. `0.953` probes-only; `Layout B`: `0.945` full vs. `0.956–0.959` probes-only).
3. **Test 3B — KIT Fine-FEM Simulation (`8` Ventricular Pacing Origins, `163` Electrodes):**
   - Zero-shot `T_fem_8` outperforms dipole across all 8 layouts: `Layout A` ($r =$ **`0.966`**, $R^2_{\text{raw}} = 0.893$, $R^2_{\text{gain}} =$ **`0.906`** vs. dipole $r = 0.942$), `Layout B` ($r =$ **`0.965`**, $R^2_{\text{raw}} = 0.896$, $R^2_{\text{gain}} =$ **`0.901`** vs. dipole $r = 0.919$), `Sub-Pec 4` ($r =$ **`0.927`**, $R^2_{\text{gain}} = 0.807$), `Sub-Pec 6 Wrap` ($r =$ **`0.929`**, $R^2_{\text{gain}} = 0.751$).
4. **Test 3C — KIT Clinical Subject 20 (`39` Real Clinical Runs: `7` Pacing Sites + `9` PVCs, `63`-Ch Anterior Patch):**
   - Zero-shot avg-ref `[V1..V6] -> strap` (`T_fem_v6`): `Layout A` mean $r =$ **`0.961`** (`Pace = 0.956`, **`PVC = 0.976`**, $R^2_{\text{gain}} = 0.894$); `Layout B` mean $r =$ **`0.945`** (`Pace = 0.936`, **`PVC = 0.974`**, $R^2_{\text{gain}} = 0.859$); `Sub-Pec 4` mean $r = 0.829$ (`PVC = 0.891`, `39.66 mm` patch edge offset).
5. **Test 3D — Expanded 8-Layout Strap Design Ranking Validation (`kappa_3D` & Simulated $R^2$ vs. Real-Human & KIT Inverse Reconstruction):**
   - Exact vectorized discrete permutation Spearman tests over $n = 8$ layouts ($8! = 40,320$ exact permutations, `Compact 3 (6cm)` $\to$ `Wide 3D 6 (8cm)`):
     - Simulated `inv R^2` (`0.5518 -> 0.9376`) vs. real-human `Bratislava LOPO inv R^2` (`0.0571 -> 0.8505`): **$\rho = 0.976$** (exact one-sided **$p = 0.00020$**, two-sided **$p = 0.00040$**).
     - `-kappa_3D` (`4.91e+13 -> 2.83`) vs. independent `KIT Fine-FEM LOSO inv R^2` (`0.3278 -> 0.9215`): **$\rho = 0.952$** (exact one-sided **$p = 0.00057$**, two-sided **$p = 0.00114$**).
     - `-kappa_3D` vs. real-human `Bratislava LOPO inv R^2`: **$\rho = 0.929$** (exact one-sided **$p = 0.00112$**, two-sided **$p = 0.00223$**).
     - Simulated `inv R^2` vs. independent `KIT Fine-FEM LOSO inv R^2`: **$\rho = 0.905$** (exact one-sided **$p = 0.00228$**, two-sided **$p = 0.00456$**).
   - *(All 8 layouts in `Test 3A` & `Test 3B` and all 6 anterior/lateral layouts in `Test 3C` reported in [tier3_external_validation.md](logs/tier3_external/tier3_external_validation.md) and synthesized in [VALIDATION_REPORT.md](VALIDATION_REPORT.md).)*
- **Artifacts:** [tier3_external_validation.md](logs/tier3_external/tier3_external_validation.md), [tier3_external_validation.json](logs/tier3_external/tier3_external_validation.json), [tier3_bratislava_zeroshot_summary.png](logs/tier3_external/tier3_bratislava_zeroshot_summary.png), [tier3_kit_pacing_and_layout_ranking.png](logs/tier3_external/tier3_kit_pacing_and_layout_ranking.png).

> *Note:* Full dynamic transmembrane `openCARP` WSL2 simulations were intentionally replaced/deferred in favor of independent `scikit-fem` stiffness verification plus external clinical/FEM BSPM validation above.

---

## Stage 0 (2026-12-01): First-Class `T_probes,8` Exports & `05_ml_pipeline` Bundle Readiness

To validate **`5pad_bipolar_tree_balanced`** and geometry-only **`T_probes,8`** ($\alpha = 10^{-2}$) inside the PyTorch `PTB-XL` ML pipeline before iterating on the Transfer Problem:

1. **Simulation Export Modernization (`src/clinical_transfer.py`, `src/desktop_app.py`):**
   - Added `fit_probes_only_transfer()` and exported `T_probes_ui_8` ($\alpha = 10^{-2}$), `T_probes_ui_12`, `T_probes_loro_8/12`, `T_probes_strap_to_8/12`, `L_12_reg`, and probe held-out metrics directly inside `clean_transfer_base.*` and `slip_transfer_variants.*`.
   - Re-ran [test_step3_clinical_transfer.py](tests/test_step3_clinical_transfer.py): **2/2 PASSED** (`779.30 s`).
   - Re-ran [test_step4_desktop_app.py](tests/test_step4_desktop_app.py): **4/4 PASSED** (`887.13 s`; `HeartLeadOperator build = 4.22 s`, `3-ch eval = 0.176 s`).
2. **Frozen ML Transfer Bundle (`05_ml_pipeline/transfer_bundles/v1_subpec_z114/`):**
   - Generated via [export_transfer_bundle.py](../05_ml_pipeline/src/export_transfer_bundle.py) at `rtol = 1e-9` in `1611.23 s` (`48` files, `350,365` bytes total) covering `5pad_bipolar_tree_balanced`, `5pad_bipolar_tree_compact_anterior`, `4pad_bipolar_tree_balanced`, `6pad_bipolar_tree_balanced`, and `baseline_subpec4_shared_ref` (each with clean base + `6` slip scenarios + separated `KIT` Fine-FEM and `13`-patient `Bratislava` empirical stress matrices).
   - **`5pad_bipolar_tree_balanced` (`5` pads, `4` channels `E2-E1, E4-E2, E4-E3, E5-E4`):** $\kappa_{3D} = 1.4624$, `effective_rank = 2.8226`, `heldout_probes_ui_r2 = 0.9605`, `heldout_fem_r2 = 0.9760`, `heldout_inverse_r2 = 0.9559`; Bratislava zero-shot `T_probes_ui_8` `mean_r = 0.9472` (`lopo_empirical_fwd_mean_r = 0.9540`), KIT Fine-FEM zero-shot `T_probes_ui_8` `mean_r = 0.9403`.
3. **ML Pipeline CPU Verification (`05_ml_pipeline/tests/test_ml_pipeline.py`):**
   - Ran under isolated `05_ml_pipeline/.venv_ml` (`torch 2.15.0+cpu`): **8/8 PASSED** (`66.75 s`), verifying bundle integrity, $SO(3)$ tilt, correlated pre-referencing per-pad `nstdb` noise, `WFDB` dynamic lead selection, patient-disjoint splits, `XResNet1d-18` & `Inception1d` (`C_in ∈ {1..12}`, `100/500 Hz`), and an end-to-end 2-epoch CPU smoke test.
