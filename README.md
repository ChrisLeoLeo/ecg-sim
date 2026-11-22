# Wearable Edge-AI ECG Research Repository

**Project Focus:** Designing a physically feasible, comfortable 24/7 wearable ECG system capable of on-device (microcontroller-based) Edge AI for broad arrhythmia and waveform-morphology diagnostics.

---

## Core Research Thesis: The Comfort–Capability–Compute Triangle

Wearable ECG design sits at the intersection of three competing constraints:

1. **Diagnostic Capability (Signal Quality & Spatial View):** Clinical morphology (P-waves, QRS duration/notching, ST-segment deviation, QT interval) requires high SNR, visible atrial potentials ($\mu\text{V}$-scale P-waves), and favorable projection onto the cardiac dipole vector.
2. **Wearability & Comfort (Form Factor & Placement):** Continuous 24/7 hands-free use favors compact footprints, discreet placements (e.g., upper arm, compact chest/clavicle mini-patch, wrist), and dry/textile electrodes—all of which reduce inter-electrode distance ($d$), attenuate cardiac signal amplitude, and increase motion/EMG artifacts.
3. **Edge AI vs. Physical Footprint (Energy & Compute):** Compensating for weak peripheral signals via deep denoising, P-wave recovery, or multi-class arrhythmia classification locally on an MCU avoids continuous BLE radio streaming, but increases compute/RAM demands and battery volume.

---

## Repository Structure

| File / Directory | Purpose |
| :--- | :--- |
| [00_project_scope_and_constraints.md](00_project_scope_and_constraints.md) | Formal project goals, target acquisition mode, candidate body sites, and diagnostic targets. |
| [01_electrode_placement_and_physics/01_placement_and_distance_signal_analysis.md](01_electrode_placement_and_physics/01_placement_and_distance_signal_analysis.md) | Biophysical analysis of lead-vector attenuation, inter-electrode distance scaling ($2\text{–}15\text{ cm}$), body-site quantitative comparison, and physical feasibility verdict. |
| [01_electrode_placement_and_physics/02_chest_strap_and_multichannel_analysis.md](01_electrode_placement_and_physics/02_chest_strap_and_multichannel_analysis.md) | Multi-channel chest-strap analysis (Frontier X2 benchmark), ML/DL benefits, 1-line vs. thoracic-ring physics, regional heart localization, and simulator blueprint. |
| [02_datasets_and_pathologies/01_single_channel_ecg_databases.md](02_datasets_and_pathologies/01_single_channel_ecg_databases.md) | Catalog of single-channel, Holter, quality, and synthesized 12-lead ECG datasets with heart disorder coverage and single-lead diagnostic limits. |
| `03_edge_ai_and_hardware/` *(planned)* | MCU/AFE benchmarking, TinyML power/memory footprint modeling, and BLE vs. on-device inference energy budgets. |
| [04_simulation/01_simulation_physics_and_architecture_plan.md](04_simulation/01_simulation_physics_and_architecture_plan.md) | **Simulation Plan & Physics Accuracy Analysis:** EQS field spreading ($\mu, \varepsilon, \sigma$), Cole–Cole skin impedance, 3D heterogeneous torso topology, regional heart-wall attribution, and TMP wave model. |
| [04_simulation/02_opencarp_and_human_mesh_evaluation.md](04_simulation/02_opencarp_and_human_mesh_evaluation.md) | **openCARP & Human Mesh Evaluation:** Local WSL2/Python capability audit, KIT (`zenodo.8285403`) vs. BodyParts3D (`zenodo.11047831`) meshes, and Workflow Options A/B/C. |
| [04_simulation/03_locked_simulation_spec.md](04_simulation/03_locked_simulation_spec.md) | **Locked-In Simulation Specification:** Finalized `/grill-me` design decisions, 3-tier validation plan, PyVista desktop UI, clinical 12-lead transfer bridge, and 5-step build roadmap. |
| [04_simulation/METRICS_GUIDE.md](04_simulation/METRICS_GUIDE.md) | **Metrics Guide:** Detailed equations and strap-design interpretation for $\kappa_{3D}$, effective rank, $(X,Y,Z)$ shares, $R^2$, NRMSE, $S_{\text{geo}}$, $A_{\text{energy}}$, slips, and SNR. |
| [04_simulation/VALIDATION_LOG.md](04_simulation/VALIDATION_LOG.md) | **Validation & Benchmark Log:** Structured pass/fail record and numerical results across Tiers 1–2 and Steps 3–4 (Tier 3 `openCARP` deferred to Step 5). |
| [Launch_ECG_Studio.bat](Launch_ECG_Studio.bat) | **One-Click Windows Launcher:** Starts the interactive 3D PyVista/PyQt5 ECG Chest-Strap Studio cleanly without a console window (`pythonw.exe`). |
| [requirements.txt](requirements.txt) | **Python Dependencies:** Core scientific, sparse FEM, 3D PyVista/PyQt5 GUI, and test requirements. |

---

## Quick Start

```bash
pip install -r requirements.txt
cd 04_simulation
python -m src.desktop_app
```

On Windows with the local environment set up, you can also double-click [Launch_ECG_Studio.bat](Launch_ECG_Studio.bat).

---

## Current Research Status

- **Phase 1, Steps 1–4 + Polish Pass (Complete):** Project scoping, database & placement analysis, locked `/grill-me` spec, BodyParts3D torso P1-FEM Lead-Field solver (Tier 1 `4/4 passed`), 3D Eikonal/TMP engine + MIT-BIH `nstdb` noise + cached Virtual 12-Lead sanity check (Tier 2 `4/4 passed`), clinical 12-lead $\leftrightarrow$ chest-strap transfer bridge (`T_fem_8` held-out $R^2 = 0.9631$, `2/2 passed`), and polished interactive native `PyQt5` + `PyVista` + `Matplotlib` 3D simulator (`4/4 passed`, sub-pectoral default `Z = 115.5 cm`, electrode toggles, auto-named export folders + JSON layout reload, `0.0039 s` noise redraw, `Launch_ECG_Studio.bat`, and `scripts/precache_belt.py`).
- **Next Up:** **Build Step 5 (Deferred Tier 3 Validation)** — Optional final `openCARP` WSL2 cross-check of 1–2 reference beats once hardware layout exploration in the desktop app is complete.
