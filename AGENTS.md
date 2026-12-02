# Agent & Project Context (`ECG`)

Quick orientation for AI agents and contributors working in this repository.

## 1. Three-Tier Compute Model (Do Not Conflate)
1. **Local Laptop (~16 GB RAM) — Smooth Interactive GUI:**
   - The manual 3D desktop studio (`04_simulation/src/desktop_app.py`, PyVista/PyQt5) must stay fast and responsive within ~16 GB RAM using the `BodyParts3D` mesh (`6.8M` tets) plus pre-solved `.npz` caches.
   - Default sub-pectoral chest-strap guide: **`Z = 114.0 cm`**, **`Width = 6.0 cm`** (`[111.0, 117.0] cm`, clear of pectoral muscles).
2. **Google Compute Engine (GCE) — Heavy Offline & Automated Workloads:**
   - Cloud VM compute (scalable beyond laptop RAM/CPU) is available for heavy offline jobs, automated test sweeps, denser meshes (e.g., `25M`-tet KIT `Torso.vtu`), multi-torso / morphed-FEM ensembles, `openCARP` checks, and ML training.
   - Personal SSH/IP/project commands live in the gitignored `LOCAL_GCP_VM_GUIDE.md` (if present on a contributor's machine); never commit secrets or host details.
   - **Security & Firewall Guardrail:** Never open Jupyter, TensorBoard, or other web-UI firewall ports to the public internet; always bind services to `127.0.0.1` on the VM and tunnel via `ssh -L <local_port>:127.0.0.1:<remote_port> <ssh_alias>`.
3. **Microcontroller Deployment Target (Edge AI):**
   - Tight SRAM/Flash/power limits apply **only to the deployed on-device wearable inference model**, never to offline transfer-matrix fitting, FEM solves, or cloud training.

## 2. Clinical -> Strap Transfer Data Policy
- **External real-human BSPM datasets** (e.g., `Bratislava 2026`, `KIT-20-PVC`, `EDGAR` cohorts) **are allowed for training, hybrid Bayesian shrinkage, calibration, and ML/nonlinear transfer models**—not only as zero-shot test benchmarks.
- Note: Existing zero-shot `BodyParts3D` baselines (`T_probes,8`, `T_FEM,8`, `T_dipole,8`) intentionally held out external patients during Pillar 4 validation to isolate pure volume-conductor physics; always keep strict **patient-disjoint** held-out splits (e.g., LOPO or held-out cohorts) when evaluating BSPM-trained or hybrid transfer models.

## 3. Canonical Documentation
- [README.md](README.md) — Repo overview, setup, and research status.
- [04_simulation/HOW_IT_WORKS.md](04_simulation/HOW_IT_WORKS.md) — 3D P1-FEM physics, Helmholtz reciprocity, and baseline transfer matrices.
- [04_simulation/VALIDATION_REPORT.md](04_simulation/VALIDATION_REPORT.md) — Full 4-pillar numerical & external BSPM validation results.
- [04_simulation/METRICS_GUIDE.md](04_simulation/METRICS_GUIDE.md) — $\kappa_{3D}$, effective rank, $(X, Y, Z)$ shares, $R^2$, NRMSE, and regional heatmap definitions.
- [04_simulation/tests/strap_layout_optimization/README.md](04_simulation/tests/strap_layout_optimization/README.md) — Sub-pectoral layout optimization & `5pad_bipolar_tree_balanced` selection.
- [05_ml_pipeline/README.md](05_ml_pipeline/README.md), [05_ml_pipeline/ARCHITECTURE_AND_PROTOCOL.md](05_ml_pipeline/ARCHITECTURE_AND_PROTOCOL.md) & [05_ml_pipeline/VALIDATION_RESULTS.md](05_ml_pipeline/VALIDATION_RESULTS.md) — Phase 2 `PTB-XL` PyTorch validation of `5pad_bipolar_tree_balanced` + `T_probes,8` and empirical results.
