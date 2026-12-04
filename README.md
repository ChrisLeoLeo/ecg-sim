# Wearable Edge-AI ECG Research Repository

**Project Focus:** Designing a compact, multi-electrode wearable chest-strap ECG system capable of on-device (microcontroller-based) Edge AI for broad arrhythmia and waveform-morphology diagnostics.

---

## Documentation Map (Start Here)

If you are reviewing the simulation and validation pipeline (`04_simulation/`), read these documents in order:

| Document | Audience & Exact Purpose |
| :--- | :--- |
| [04_simulation/HOW_IT_WORKS.md](04_simulation/HOW_IT_WORKS.md) | **Plain-English Technical Primer:** Explains the two-half architecture (exact 3D `P1-FEM` volume conductor vs. stylized Eikonal/TMP cardiac source), compares `T_FEM,8`, `T_probes,8`, `T_dipole,8`, and `T_FEM, V1-6`, reports the probes-only vs. probes+beats ablation, and explains why real ECGs cannot feed directly into Helmholtz reciprocity. |
| [04_simulation/VALIDATION_REPORT.md](04_simulation/VALIDATION_REPORT.md) | **Scientific Validation Report:** Upfront symbol/matrix glossary, 4 validation pillars (analytical spheres, `scikit-fem` cross-check on `4.71M` tets, synthetic physiology, external Bratislava & KIT zero-shot benchmarks + 8-layout exact permutation ranking), per-channel miss analysis, and limitations. |
| [04_simulation/METRICS_GUIDE.md](04_simulation/METRICS_GUIDE.md) | **Metrics & Strap Design Reference:** Equations and hardware targets for $\kappa_{3D}$, effective rank, $(X,Y,Z)$ shares, live `Probe-FEM R²` vs. export `T_FEM,8` $R^2$, `S_geo` vs. `A_energy`, `Best Clinical Lead Matches`, slip stability, and `nstdb` noise SNR. |
| [04_simulation/VALIDATION_LOG.md](04_simulation/VALIDATION_LOG.md) | **Chronological Engineering Ledger:** Complete pass/fail test run record, execution times, and raw numerical summaries across Tiers 1–3, Build Steps 1–4, and Stage 0 ML bundle exports. |
| [04_simulation/03_locked_simulation_spec.md](04_simulation/03_locked_simulation_spec.md) | **Locked-In Build Specification:** Original design decisions, mesh selection rationale, Step 2 synthetic beat calibration caveats, and 5-step module roadmap. |
| [04_simulation/tests/strap_layout_optimization/README.md](04_simulation/tests/strap_layout_optimization/README.md) | **Sub-Pectoral Strap Optimization:** Automated multi-objective layout study selecting `5pad_bipolar_tree_balanced` (`Z = 114.0 cm`, `W = 6.0 cm`). |
| [05_ml_pipeline/README.md](05_ml_pipeline/README.md) | **Phase 2 ML Operator Runbook:** Step-by-step `PTB-XL` guide (Stage 0 frozen bundle, 2-model pilot, Stages 1–4, `500 Hz` confirmation, outputs, and GCE GPU workflow). |
| [05_ml_pipeline/VALIDATION_RESULTS.md](05_ml_pipeline/VALIDATION_RESULTS.md) | **Phase 2 ML Validation Results:** Head-to-head `PTB-XL` clinical-vs-strap benchmarks, Macro-AUPRC/AUROC/Sens@95%Spec/Brier/ECE tables, Stage 3 stress results, and curated plots. |
| [05_ml_pipeline/ARCHITECTURE_AND_PROTOCOL.md](05_ml_pipeline/ARCHITECTURE_AND_PROTOCOL.md) | **ML Architecture & Experimental Protocol:** `Arm A/B/C/D`, `XResNet1d-18`/`Inception1d` (`8` vs. `4` leads), normalization physics, Stage 0–4 design, stress suite, and decision gates. |

---

## Compute Tiers & Transfer Data Policy

- **Three-Tier Compute Split:**
  1. **Local Laptop (~16 GB RAM) — Smooth Interactive UI:** The PyVista/PyQt5 3D studio (`04_simulation/src/desktop_app.py`) uses `BodyParts3D` (`6.8M` tets) + `.npz` caches so manual electrode placement remains fast locally (default sub-pectoral strap guide: `Z = 114.0 cm`, `Width = 6.0 cm`).
  2. **Google Compute Engine (GCE) — Heavy Offline & Automated Compute:** Cloud VMs are available for compute-intensive automated testing, larger meshes (e.g., `25M`-tet KIT `Torso.vtu`), multi-torso FEM sweeps, `openCARP`, and ML training (machine-local SSH instructions live in the gitignored `LOCAL_GCP_VM_GUIDE.md`).
  3. **MCU Edge-AI Target:** Tight SRAM/Flash limits apply only to the deployed wearable model, not offline transfer training or simulation.
- **BSPM Datasets Allowed for Transfer Training:** External human BSPM cohorts (`Bratislava`, `KIT`, `EDGAR`) are **not** restricted to zero-shot evaluation—they may be used alongside FEM physics for training, Bayesian shrinkage, calibration, and ML clinical-to-strap transfer models (keep patient-disjoint held-out splits when reporting benchmark accuracy).

---

## Core Research Thesis: The Comfort–Capability–Compute Triangle

Wearable ECG design sits at the intersection of three competing constraints:

1. **Diagnostic Capability (Signal Quality & Spatial View):** Clinical morphology (P-waves, QRS duration/notching, ST-segment deviation, QT interval) requires high SNR, visible atrial potentials ($\mu\text{V}$-scale P-waves), and 3D projection across the cardiac electrical vector.
2. **Wearability & Comfort (Form Factor & Placement):** Continuous 24/7 hands-free use favors compact footprints, discreet placements (e.g., upper arm, compact chest/clavicle mini-patch, wrist), and dry/textile electrodes—all of which reduce inter-electrode distance ($d$), attenuate cardiac signal amplitude, and increase motion/EMG artifacts.
3. **Edge AI vs. Physical Footprint (Energy & Compute):** Compensating for weak peripheral signals via on-device denoising, P-wave recovery, or multi-class arrhythmia classification avoids continuous BLE radio streaming, but increases compute/RAM demands and battery volume.

---

## Repository Structure

| File / Directory | Purpose |
| :--- | :--- |
| [AGENTS.md](AGENTS.md) | Concise AI-agent & contributor context: 3-tier compute split (laptop / GCE / MCU) and BSPM transfer data policy. |
| [00_project_scope_and_constraints.md](00_project_scope_and_constraints.md) | Formal project goals, target acquisition mode, candidate body sites, and diagnostic targets. |
| [01_electrode_placement_and_physics/01_placement_and_distance_signal_analysis.md](01_electrode_placement_and_physics/01_placement_and_distance_signal_analysis.md) | Biophysical analysis of lead-vector attenuation, inter-electrode distance scaling ($2\text{–}15\text{ cm}$), body-site comparison, and feasibility verdict. |
| [01_electrode_placement_and_physics/02_chest_strap_and_multichannel_analysis.md](01_electrode_placement_and_physics/02_chest_strap_and_multichannel_analysis.md) | Multi-channel chest-strap analysis (Frontier X2 benchmark), ML/DL benefits, 1-line vs. thoracic-ring physics, regional heart localization, and simulator blueprint. |
| [02_datasets_and_pathologies/01_single_channel_ecg_databases.md](02_datasets_and_pathologies/01_single_channel_ecg_databases.md) | Catalog of single-channel, Holter, quality, and synthesized 12-lead ECG datasets with pathology coverage and single-lead limits. |
| `03_edge_ai_and_hardware/` *(planned)* | MCU/AFE benchmarking, TinyML power/memory footprint modeling, and BLE vs. on-device inference energy budgets (Phase 3). |
| [04_simulation/HOW_IT_WORKS.md](04_simulation/HOW_IT_WORKS.md) | **Technical Primer:** Two-half architecture, transfer matrix definitions, source-covariance ablation, and reciprocity directionality. |
| [04_simulation/VALIDATION_REPORT.md](04_simulation/VALIDATION_REPORT.md) | **Validation Report:** Glossary, 4 scientific pillars, inline figures, external Bratislava/KIT zero-shot & per-channel analysis, and limitations. |
| [04_simulation/METRICS_GUIDE.md](04_simulation/METRICS_GUIDE.md) | **Metrics Guide:** Equations and strap-design interpretation for $\kappa_{3D}$, effective rank, $(X,Y,Z)$ shares, $R^2$, NRMSE, $S_{\text{geo}}$, $A_{\text{energy}}$, slips, and SNR. |
| [04_simulation/VALIDATION_LOG.md](04_simulation/VALIDATION_LOG.md) | **Validation & Benchmark Log:** Chronological pass/fail record and numerical results across Tiers 1–3, Steps 1–4, and Stage 0. |
| [04_simulation/03_locked_simulation_spec.md](04_simulation/03_locked_simulation_spec.md) | **Locked-In Specification:** Finalized design decisions, calibration caveats, and build roadmap. |
| [04_simulation/01_simulation_physics_and_architecture_plan.md](04_simulation/01_simulation_physics_and_architecture_plan.md) | *(Archived Early Design Note)* Pre-build EQS field spreading ($\mu, \varepsilon, \sigma$), Cole–Cole skin impedance, and initial planning notes. |
| [04_simulation/02_opencarp_and_human_mesh_evaluation.md](04_simulation/02_opencarp_and_human_mesh_evaluation.md) | *(Archived Early Design Note)* Pre-build local WSL2/openCARP capability audit and KIT vs. BodyParts3D mesh comparison. |
| [05_ml_pipeline/README.md](05_ml_pipeline/README.md) | **Phase 2 ML Validation Pipeline:** PyTorch `PTB-XL` training/stress-eval suite (`XResNet1d-18`, `Inception1d`, `v1_subpec_z114` transfer bundle, and CPU smoke tests). |
| [setup_assets.py](setup_assets.py) | **Asset Bootstrap & Team Cloud Sync CLI:** Checks asset readiness (`--status`), downloads public `BodyParts3D`/`nstdb` assets (`--sim`), pre-warms FEM caches (`--warm-caches`), fetches `PTB-XL` (`--ptbxl`), and syncs authorized team GCS archives (`--pull-cloud` / `--push-cloud`). |
| [Launch_ECG_Studio.bat](Launch_ECG_Studio.bat) | **One-Click Windows Launcher:** Starts the interactive 3D PyVista/PyQt5 ECG Chest-Strap Studio without a console window (`pythonw.exe`, auto-detecting `.conda_env`, `.venv`, active Conda, or `PATH`). |
| [requirements.txt](requirements.txt) | **Python Dependencies:** Core scientific, sparse FEM, 3D PyVista/PyQt5 GUI, and test requirements. |

---

## Quick Start (Fresh `git clone`)

### 1. Create Environment & Install Dependencies
- **Simulation & 3D Desktop Studio (`04_simulation/`):**
  ```bash
  python -m venv .venv
  # Activate .venv (or use .conda_env), then:
  pip install -r requirements.txt
  ```
- **ML Pipeline (`05_ml_pipeline/`):** keep a separate environment with [05_ml_pipeline/requirements-ml.txt](05_ml_pipeline/requirements-ml.txt) (see [05_ml_pipeline/README.md](05_ml_pipeline/README.md)).

### 2. Assets & First-Start Behavior
- **Automatic on first start (`BodyParts3D` + `MIT-BIH nstdb` + FEM caches):** Launching the desktop studio or simulation tests on a fresh clone automatically downloads `BodyParts3D` (`87.8 MB` from Zenodo `10.5281/zenodo.11047831`, MD5-verified) and `MIT-BIH nstdb` (`5.85 MB` from PhysioNet), then builds `Torso with organs.cached_fem.npz` and `virtual_12lead_cache.npz` (`~3–4 min` once; `~5 s` startups thereafter). Set `ECG_OFFLINE=1` to disable network fetches.
- **Recommended one-command bootstrap & cache warmer:**
  ```bash
  python setup_assets.py --status        # Inspect local meshes, caches, datasets, and ML runs
  python setup_assets.py --sim           # Download BodyParts3D + nstdb upfront
  python setup_assets.py --warm-caches   # Pre-build FEM, 12-lead, and default 5-pad caches
  ```
- **Launch the 3D Studio:**
  ```bash
  cd 04_simulation
  python -m src.desktop_app
  ```
  On Windows, you can double-click [Launch_ECG_Studio.bat](Launch_ECG_Studio.bat).

### 3. Run Verification Tests
- **Simulation tests (`04_simulation/`):**
  ```bash
  pytest 04_simulation/tests
  # On headless Linux without a display server:
  # xvfb-run -a pytest 04_simulation/tests
  ```
- **ML pipeline CPU smoke tests (`05_ml_pipeline/` — uses git-tracked `v1_subpec_z114` bundle, auto-fetches `nstdb`):**
  ```bash
  pytest 05_ml_pipeline/tests/test_ml_pipeline.py
  ```
- **Full `PTB-XL` ML training (`1.8 GB` download, CLI-triggered):**
  ```bash
  python setup_assets.py --ptbxl --ptbxl-fs 100
  ```

### 4. Optional Team Cloud Sync (GCS) for ML Runs & EDGAR Tier-3 Datasets
- Full ML run directories (`05_ml_pipeline/results/runs/`, including `.pt` checkpoints) and registration-gated EDGAR Tier-3 datasets (`04_simulation/meshes/tier3_datasets/`, needed only for [validate_tier3_external_bspm.py](04_simulation/scripts/validate_tier3_external_bspm.py) and full layout re-optimization) are excluded from Git. Authorized collaborators with `gcloud` access can sync them from a shared GCS prefix (`gs://<team-bucket>/ecg-sim` or `$ECG_ASSET_BUCKET`):
  ```bash
  python setup_assets.py --pull-cloud --bucket gs://<team-bucket>/ecg-sim --scope all
  python setup_assets.py --push-cloud --bucket gs://<team-bucket>/ecg-sim --scope runs
  ```

---

## Current Research Status

- **Phase 1 — Simulation & Validation (Complete):** Verified BodyParts3D torso P1-FEM (`Tier 1 4/4`), stylized 3D Eikonal/TMP + `nstdb` noise (`Tier 2 4/4`), clinical transfer bridge (`Step 3 2/2`), interactive `PyQt5` + `PyVista` 3D desktop studio (`Step 4 4/4`), `scikit-fem` stiffness cross-check (`1.74e-16` on `4.71M` tets across 22 organs), external zero-shot validation across Bratislava (`13` humans), KIT Fine-FEM (`8` pacing sites), KIT Clinical (`39` runs), a `30 probes only` vs. `30 probes + 8 beats` ablation, an `8`-layout exact permutation ranking ($p \le 0.0046$ two-sided across `40,320` permutations), and sub-pectoral layout optimization selecting **`5pad_bipolar_tree_balanced`**. Start with [04_simulation/HOW_IT_WORKS.md](04_simulation/HOW_IT_WORKS.md) and [04_simulation/VALIDATION_REPORT.md](04_simulation/VALIDATION_REPORT.md).
- **Phase 2 — ML Pipeline & Head-to-Head Pilot (`05_ml_pipeline/` — Section 1 Complete):** First-class `T_probes,8` exports added (`Step 3 2/2`, `Step 4 4/4`), frozen `v1_subpec_z114` bundle generated (`5pad_bipolar_tree_balanced` + 4 comparator layouts, `6` slip variants each, + `KIT`/`Bratislava` cross-anatomy stress matrices), PyTorch `XResNet1d-18` / `Inception1d` suite verified (`8/8`), and the 1-seed `PTB-XL` (`100 Hz`) head-to-head test completed on GCE GPU (`arm_a_clinical_8lead` `0.9059` vs. `arm_b_5pad_bipolar_probes_ui` `0.9035`, `ΔAUROC = -0.0025`). See [05_ml_pipeline/VALIDATION_RESULTS.md](05_ml_pipeline/VALIDATION_RESULTS.md).
- **Next Up:** Continue multi-seed / multi-task / `500 Hz` `PTB-XL` runs on `arm_a_clinical_8lead` vs. `arm_b_5pad_bipolar_probes_ui` + Stage 4 physics augmentation before proceeding to Phase 3 Edge-AI MCU compression (`03_edge_ai_and_hardware/`) or refining the Transfer Problem.
