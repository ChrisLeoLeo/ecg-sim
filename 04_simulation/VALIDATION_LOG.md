# Simulation Validation & Benchmark Log

Structured verification record across **Tier 1** (analytical FEM solver), **Tier 2** (3D cardiac Eikonal/TMP + virtual 12-lead + NSTDB noise), **Step 3** (clinical 12-lead transfer bridge & slip separation), **Step 4** (native desktop GUI, sparse `HeartLeadOperator`, & responsiveness polish), and **Deferred Tier 3** (`openCARP` WSL2 double-check).

---

## Summary Status

| Stage | Scope | Verification Script | Status |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Step 1)** | Analytical spheres, Helmholtz reciprocity, BodyParts3D torso P1-FEM | [test_tier1_validation.py](tests/test_tier1_validation.py) | **4/4 PASSED** (`413.54 s`) |
| **Tier 2 (Step 2)** | LPS anatomy, 10 heart partitions, 12-lead ECG, pathologies, NSTDB | [test_tier2_12lead.py](tests/test_tier2_12lead.py) | **4/4 PASSED** (`233.40 s`) |
| **Step 3** | 3D orthogonality, regional heatmaps, `T_fem_8` / `T_dipole_8`, slips | [test_step3_clinical_transfer.py](tests/test_step3_clinical_transfer.py) | **2/2 PASSED** (`572.59 s`) |
| **Step 4 (Initial + Polish)** | `HeartLeadOperator`, `rtol` cache, PyQt5/PyVista UI, precache, reload | [test_step4_desktop_app.py](tests/test_step4_desktop_app.py) | **4/4 PASSED** (`765.82 s`) |
| **Tier 3 (Step 5)** | Full `openCARP` WSL2 cross-check on torso geometry | `04_simulation/validation_opencarp_wsl/` | **Deferred** (per roadmap) |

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

## Deferred Tier 3: `openCARP` WSL2 Cross-Check (Step 5)

- Intentionally deferred to Step 5 after strap geometry exploration is finalized in the desktop UI.
