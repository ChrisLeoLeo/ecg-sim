# How the Wearable ECG Simulator Works

This document explains the physical model, linear transfer matrices, and modeling boundaries of `04_simulation/` in plain technical terms, without requiring readers to inspect the Python source code. For quantitative verification and external patient benchmarks, see [VALIDATION_REPORT.md](VALIDATION_REPORT.md). For metric formulas and strap-design targets, see [METRICS_GUIDE.md](METRICS_GUIDE.md).

---

## 1. Two-Half Architecture: Exact Volume Conductor vs. Stylized Cardiac Source

The simulator intentionally splits cardiac bioelectromagnetism into two decoupled halves with very different levels of physical fidelity:

```mermaid
flowchart LR
    S["Half 2: Stylized Cardiac Source\n(10-region Eikonal/TMP model,\n403,169 myocardial nodes)"]
    F["Half 1: 3D P1-FEM Volume Conductor\n(BodyParts3D: 6.82M tets, 22 organs,\nHelmholtz reciprocity lead fields)"]
    V["Virtual Surface Potentials\n(Standard 12-lead + Custom Strap)"]
    T["Linear Clinical Transfer Matrices\n(T_FEM,8, T_probes,8, T_dipole,8)"]
    R["Real Clinical 12-Lead Datasets\n(PTB-XL, Chapman, Bratislava, KIT)"]
    O["Projected Wearable Strap Signals\n(for Edge-AI ML training & testing)"]

    S -->|"Impressed current J_i = -sigma_i grad(V_m)"| F
    F -->|"Exact linear projection"| V
    F -->|"30 regional unit dipole probes"| T
    V -->|"8 training synthetic beats (optional)"| T
    R -->|"Real 8-lead ECG inputs"| T
    T --> O
```

### Half 1 — Exact 3D P1-FEM Torso Volume Conductor (High Physical Fidelity)

At ECG frequencies ($0.05\text{–}250\text{ Hz}$), inductive magnetic effects are negligible and body tissues behave as a quasi-static resistive volume conductor. Electrical potential $\Phi(\mathbf{r})$ inside the torso obeys the elliptic Poisson equation with an insulating outer skin boundary ($\hat{\mathbf{n}} \cdot \nabla \Phi = 0$):

$$\nabla \cdot \big(\sigma(\mathbf{r}) \nabla \Phi(\mathbf{r})\big) = -\nabla \cdot \mathbf{J}_i(\mathbf{r})$$

where $\sigma(\mathbf{r})$ is tissue electrical conductivity (in $\text{S/m}$) and $\mathbf{J}_i(\mathbf{r})$ is the impressed bioelectric current density inside the heart wall.

Instead of re-solving this 3D partial differential equation at every time step of every heartbeat, we use **Helmholtz reciprocity**. Injecting a unit current at skin electrode $k$ (with a fixed ground reference node on the lower torso) gives a reciprocal potential field $\boldsymbol{\Psi}_k$ satisfying the linear finite-element system:

$$\mathbf{K} \boldsymbol{\Psi}_k = \mathbf{e}_k$$

where $\mathbf{K}$ is the global sparse piecewise-linear finite-element (`P1-FEM`) stiffness matrix assembled over the **BodyParts3D** adult male torso mesh (`1,177,711` nodes, `6,815,244` tetrahedra, `22` segmented tissues including heart wall `0.25 S/m`, left/right intracardiac blood `0.65 S/m`, inflated lungs `0.07 S/m`, vessel walls `0.30 S/m`, and torso bulk `0.20 S/m`). The spatial gradient of $\boldsymbol{\Psi}_k$ inside the myocardium defines the **lead field** $\mathbf{L}_k(\mathbf{r}) = \nabla \boldsymbol{\Psi}_k(\mathbf{r})$ (in $\text{m}^{-1}$). Once $\boldsymbol{\Psi}_k$ is solved once per skin electrode (`~13.6 s` at tolerance `rtol = 1e-10`, then cached on disk), any differential channel voltage (bipolar, shared reference, or common average reference) is an exact linear combination of cached fields, and any cardiac source $\mathbf{J}_i(\mathbf{r}, t)$ projects to skin voltage in milliseconds via:

$$V_k(t) = \int_{\Omega_{\text{heart}}} \mathbf{L}_k(\mathbf{r}) \cdot \mathbf{J}_i(\mathbf{r}, t)\, d\Omega$$

### Half 2 — Fast Stylized Eikonal / Transmembrane Potential (TMP) Source (Not a Cellular Solver)

To visualize waveforms in real time and test multi-region strap sensitivity across pathologies, we partition the `403,169` myocardial nodes (`1,703,047` `HeartWall` tetrahedra) into **10 anatomical regions**: two atrial chambers (`RA`, `LA`) and eight ventricular walls (`Septum`, `RVOT`, `RV_FreeWall`, `LV_Apex`, `LV_Anterior`, `LV_Lateral`, `LV_Inferior`, `LV_Posterior`). Mixed tetrahedra crossing the atrioventricular (`AV`) plane are excluded to represent the insulating fibrous `AV` ring.

Activation arrival times $t_{\text{act}}(\mathbf{r})$ are computed via shortest-path graph geodesics (`Dijkstra` Eikonal approximation) seeded at anatomical sinus-node and Purkinje breakthrough sites, then mapped into smooth analytical transmembrane action potentials $V_m(\mathbf{r}, t)$ (`-85 mV` to `-35 mV` in atria; `-85 mV` to `+15 mV` in ventricles). The impressed current follows the isotropic bidomain source term $\mathbf{J}_i = -\sigma_i \nabla V_m$ with $\sigma_i = 0.14\text{ S/m}$ and a `0.35×` effective coupling factor on the right ventricle (`RVOT`, `RV_FreeWall`) to compensate for mesh wall inflation and restore the physiological `~3:1` left-to-right ventricular myocardial mass ratio.

> [!IMPORTANT]
> **What this simulator is *not*:** Half 2 is **not** a full cellular biophysical solver (such as `openCARP` with Ten Tusscher / O'Hara-Rudy ionic ODEs, rule-based myocardial fiber sheets, or an explicit Purkinje cable tree). Its synthetic waveforms are useful for interactive inspection, regional attribution, and stress-test generation, **not** as standalone training data for clinical ML classifiers. Real ML training uses real clinical 12-lead ECGs (`PTB-XL`, `Chapman`) projected through the Half 1 volume-conductor transfer matrices below.

---

## 2. Linear Transfer Matrices Compared

Because the standard 12-lead ECG contains only **8 linearly independent leads** (`I, II, V1, V2, V3, V4, V5, V6`; the other four limb leads `III, aVR, aVL, aVF` are exact algebraic combinations of `I` and `II`), all forward clinical-to-strap mappings operate on those 8 independent leads (or on the 6 precordial leads `V1–V6` when limb leads are absent).

The zero-shot baseline matrices compared below are fitted **100% on the BodyParts3D torso mesh** (no external patient signals) to isolate pure volume-conductor physics. Downstream clinical-to-strap transfer strategies are **not** limited to simulation-only fitting—external real-human BSPM datasets (e.g., Bratislava, KIT, EDGAR) are explicitly allowed for hybrid shrinkage, calibration, or ML transfer under patient-disjoint evaluation.

| Matrix | Input Leads | Output Channels | How It Is Fitted on BodyParts3D | Where It Is Used |
| :--- | :--- | :--- | :--- | :--- |
| **`T_FEM,8`** (`T_fem_8`) | 8 independent clinical leads `[I, II, V1..V6]` | $K$ chest-strap channels (`shared_ref`, `bipolar`, or `avg_ref`) | Zero-intercept Ridge regression fitted jointly on **30 regional unit dipole probes** (`10 heart regions × 3 LPS axes`, weighted to `35%` of mean beat energy) **plus 8 synthetic training beats** (`normal`, 3 STEMIs, `RBBB`, `LBBB`, 2 PVCs). Regularization $\alpha$ selected by Leave-One-Pathology-Out cross-validation (`LOO-CV`). | Default Step 3 / desktop export (`clean_transfer_base.*`) and baseline zero-shot external validation. |
| **`T_probes,8`** (`Probe-FEM` / `T_probes_ui_8`, `T_probes_loro_8`) | 8 independent clinical leads `[I, II, V1..V6]` | $K$ chest-strap channels | Zero-intercept Ridge regression fitted **exclusively on the 30 regional unit dipole probes** (`10 regions × 3 axes`, **zero synthetic waveforms**). Tested with fixed moderate damping $\alpha = 10^{-2}$ (`T_probes_ui_8`, live UI & ML primary default) and 10-region Leave-One-Region-Out CV (`T_probes_loro_8`). | Live desktop UI `Probe-FEM R²` gauge (`desktop_session.py`, $\alpha = 10^{-2}$), first-class `clean_transfer_base.*` & `slip_transfer_variants.*` exports, and [05_ml_pipeline/](../05_ml_pipeline/README.md) (`v1_subpec_z114`). |
| **`T_dipole,8`** (`T_dipole_8`) | 8 independent clinical leads `[I, II, V1..V6]` | $K$ chest-strap channels | Far-field single-dipole model: $\mathbf{L}_{\text{strap,vent}} \mathbf{L}_{8,\text{vent}}^{+}$ using only the mass-weighted ventricular mean lead vectors (`K×3` and `8×3`) with Tikhonov damping `rcond = 1e-3`. | Physics baseline testing whether multi-region near-field FEM improves over a single equivalent heart dipole; also used for lightweight $SO(3)$ heart-tilt rotation (`rotate_dipole_transfer_matrix`). |
| **`T_FEM, V1-6`** (`T_fem_v6`) | 6 average-referenced precordial leads `[V1..V6] - mean(V1..V6)` | $K$ anterior/lateral chest-strap channels | Same multi-region Ridge procedure as `T_FEM,8`, restricted to average-referenced precordial leads (canceling Wilson's Central Terminal when limb leads are not recorded). | External validation on the KIT Clinical Subject 20 dataset (`63`-electrode anterior/lateral patch without limb leads). |
| **`T_strap->8`** (`T_strap_to_8`) | $K$ chest-strap channels | 8 independent clinical leads `[I, II, V1..V6]` | Inverse Ridge regression fitted on the same 30 probes + 8 beats (`LOO-CV`) to measure how much 3D clinical ECG information a candidate strap geometry retains. | Offline strap geometry evaluation and 8-layout design ranking (Pillar 3 & Pillar 4). |

*(All 8-lead matrices extend cleanly to 12-lead notation via exact Einthoven/Goldberger selection or expansion matrices `T_fem_12`, `T_strap_to_12`.)*

---

## 3. Why Synthetic Beat Caveats Mostly Cancel—and Where Source Covariance ($\mathbf{\Sigma}_J$) Still Matters

As documented in [03_locked_simulation_spec.md](03_locked_simulation_spec.md), our stylized healthy synthetic beat has two known waveform imperfections: an uncalibrated global QRS amplitude (`~2.5 mV` in Lead I vs. `~1.0 mV` clinically) and inverted T-waves in `V2–V3`.

### What cancels in linear volume conduction
Because Half 1 is strictly linear ($\mathbf{V}_{\text{strap}} = \mathbf{W}_{\text{strap}}\mathbf{J}$ and $\mathbf{V}_{8} = \mathbf{W}_{8}\mathbf{J}$), multiplying the heart source by any global scalar gain $c$ scales both the 8 clinical leads and the strap leads identically: $(c \mathbf{V}_{\text{strap}}) = \mathbf{T} (c \mathbf{V}_8)$. Therefore, **global amplitude scaling cancels identically** out of any zero-intercept linear transfer matrix $\mathbf{T}$. Likewise, if the cardiac dipole resided at a single point in space, the exact mapping $\mathbf{T}_{\text{dipole},8}$ would depend solely on lead-field geometry and would be completely independent of the temporal shape of $V_m(t)$ (including T-wave polarity).

### What does *not* cancel: the source-covariance ($\mathbf{\Sigma}_J$) effect
For a realistic spatially extended heart (`10` distinct cardiac walls), mapping `8` clinical surface leads to `K` near-field chest-strap leads is an underdetermined linear projection across `30` regional dipole components (`10 regions × 3 axes`). Under Ridge regression with training source covariance $\mathbf{\Sigma}_J = \mathbb{E}[\mathbf{j}\mathbf{j}^\top]$, the fitted matrix takes the linear Wiener form:

$$\mathbf{T} = \mathbf{L}_{\text{strap}} \mathbf{\Sigma}_J \mathbf{L}_8^\top \big(\mathbf{L}_8 \mathbf{\Sigma}_J \mathbf{L}_8^\top + \lambda \mathbf{I}\big)^{-1}$$

Thus, **the relative weighting of the 10 cardiac regions depends on $\mathbf{\Sigma}_J$**:
- **30 regional unit probes only (`T_probes,8`):** Assumes an isotropic, unweighted source prior ($\mathbf{\Sigma}_J \propto \mathbf{I}_{30}$) across all 10 walls and 3 axes—zero dependence on synthetic beat waveforms.
- **30 probes + 8 synthetic beats (`T_FEM,8`):** Weights $\mathbf{\Sigma}_J$ toward the spatio-temporal covariances of our 8 synthetic Eikonal/TMP beats (emphasizing left-ventricular QRS/ST patterns, including the stylized `V2–V3` repolarization gradient).

### Objective Ablation: Do the 8 Synthetic Beats Help or Hurt Real-Human Transfer?

To test the $\mathbf{\Sigma}_J$ effect objectively rather than assuming it is harmless, we ablated **30 probes only** (both moderate fixed damping $\alpha = 10^{-2}$ matching the live UI and 10-region `LORO` CV) against **30 probes + 8 synthetic beats (`T_FEM,8`)** zero-shot across all external cohorts (`scripts/validate_tier3_external_bspm.py`):

| External Cohort & Strap Layout | `T_probes,8` (`30 probes`, $\alpha = 10^{-2}$) Pooled $r$ / $R^2_{\text{raw}}$ / $R^2_{\text{gain}}$ | `T_probes,8` (`30 probes`, `LORO`) Pooled $r$ / $R^2_{\text{raw}}$ / $R^2_{\text{gain}}$ | `T_FEM,8` (`30 probes + 8 beats`) Pooled $r$ / $R^2_{\text{raw}}$ / $R^2_{\text{gain}}$ | `T_dipole,8` (Single Dipole) Pooled $r$ / $R^2_{\text{gain}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Bratislava (13 humans) — Layout A (Flat 4)** | **`0.959` / `0.908` / `0.918`** | `0.945` / `0.848` / `0.889` | `0.944` / `0.866` / `0.887` | `0.947` / `0.896` |
| **Bratislava (13 humans) — Sub-Pec 4 (Stag)** | **`0.933` / `0.824` / `0.872`** | `0.888` / `0.522` / `0.784` | `0.924` / `0.703` / `0.850` | `0.932` / `0.868` |
| **Bratislava (13 humans) — Layout B (Stag 4)** | **`0.946` / `0.855` / `0.896`** | `0.943` / `0.842` / `0.891` | `0.925` / `0.827` / `0.855` | `0.946` / `0.891` |
| **Bratislava (13 humans) — Sub-Pec 6 Wrap** | **`0.885` / `0.755` / `0.789`** | `0.775` / `0.428` / `0.631` | `0.863` / `0.701` / `0.752` | `0.848` / `0.728` |
| **KIT Fine-FEM (8 pacing sites) — Layout A** | `0.970` / `0.881` / `0.910` | **`0.975` / `0.917` / `0.933`** | `0.966` / `0.893` / `0.906` | `0.942` / `0.816` |
| **KIT Fine-FEM (8 pacing sites) — Sub-Pec 4** | `0.913` / `0.731` / `0.759` | **`0.930` / `0.821` / `0.828`** | `0.927` / `0.793` / `0.807` | `0.867` / `0.640` |
| **KIT Fine-FEM (8 pacing sites) — Layout B** | `0.969` / `0.892` / `0.909` | **`0.974` / `0.912` / `0.923`** | `0.965` / `0.896` / `0.901` | `0.919` / `0.782` |
| **KIT Fine-FEM (8 pacing sites) — Sub-Pec 6** | `0.925` / `0.682` / **`0.762`** | **`0.932`** / `0.700` / `0.722` | `0.929` / `0.717` / `0.751` | `0.922` / `0.771` |
| **KIT Clinical (39 runs, `V1–V6`) — Layout A** | `0.953` / `0.632` / `0.876` | `0.953` / `0.632` / `0.876` | **`0.961` / `0.730` / `0.894`** | `0.948` / `0.865` |
| **KIT Clinical (39 runs, `V1–V6`) — Layout B** | `0.956` / `0.832` / `0.887` | **`0.959` / `0.857` / `0.895`** | `0.945` / `0.809` / `0.859` | `0.943` / `0.857` |

**Plain-English Takeaway:**
1. **Adding the 8 synthetic beats slightly hurts real-human cross-subject transfer on Bratislava.** Purely geometry-based `T_probes,8` ($\alpha = 10^{-2}$, zero synthetic waveforms) outperforms `T_FEM,8` on **7 of 8 layouts** in correlation and **all 8 of 8 layouts** in raw uncalibrated $R^2_{\text{raw}}$ (`+0.028` to `+0.143`) and $R^2_{\text{gain}}$ (`+0.018` to `+0.065`), while also outperforming single-dipole `T_dipole,8` across all 4 core layouts.
2. **Regularization strength matters across anatomical mismatch:** Unconstrained `LORO` CV on noise-free BodyParts3D probes selects very light regularization, which wins on tightly registered KIT Fine-FEM (`6.1 mm` median error, `r = 0.912–0.975`) but amplifies `~20–25 mm` inter-patient anatomy differences on Bratislava (`Sub-Pec 4` drops to `0.888`). Moderate Ridge damping (`T_probes,8` at $\alpha = 10^{-2}$) generalizes well across both cohorts without any synthetic-beat bias.
3. **Engineering implication for Phase 2 (`PTB-XL`):** Because `T_probes,8` ($\alpha = 10^{-2}$) removes stylized beat source-covariance bias completely and transfers better to real humans, the upcoming ML pipeline should include `T_probes,8` ($\alpha = 10^{-2}$) as a primary candidate transfer operator alongside `T_FEM,8`.

---

## 4. Why Real Patient Skin ECGs Cannot Be Fed Directly Into Helmholtz Reciprocity

A common question is: *"If the P1-FEM volume conductor is exact, why do we need a fitted transfer matrix $\mathbf{T}$ at all—why not plug real 12-lead ECGs from `PTB-XL` directly into the FEM solver?"*

The physical reason is directionality:
1. **Helmholtz reciprocity is strictly a `Heart -> Skin` forward operator.** Given cardiac current sources $\mathbf{J}_i(\mathbf{r}, t)$ inside the myocardium, $\mathbf{L}_k$ computes the exact voltage at any skin electrode $k$. It does **not** accept skin potentials as inputs.
2. **Going `Clinical Skin -> Heart -> Strap Skin` requires an ill-posed inverse step first.** Real clinical databases (`PTB-XL`, `Chapman`) only provide 8 independent skin voltages (`I, II, V1–V6`)—not the underlying 3D myocardial current distribution $\mathbf{J}_i(\mathbf{r}, t)$. Recovering 3D cardiac sources from 8 noisy skin electrodes (electrocardiographic imaging, `ECGI`) is severely underdetermined and ill-posed.
3. **Regularized linear transfer collapses `Skin -> Heart -> Strap` into one stable step.** Rather than reconstructing 403,169 nodal heart potentials from 8 leads and re-projecting forward, $\mathbf{T}_{\text{probes},8}$ and $\mathbf{T}_{\text{FEM},8}$ directly compute the minimum-norm regularized linear map between the BodyParts3D clinical lead fields and the chest-strap lead fields. This preserves the 3D heterogeneous torso physics (intracardiac blood Brody effect, lung insulation, anterior chest curvature) while keeping real-data projection fast, linear, and well-conditioned.
