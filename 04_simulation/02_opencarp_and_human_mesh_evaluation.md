> [!NOTE]
> **Archived Design Document:** This early feasibility evaluation compares `openCARP` and public meshes prior to implementation. For the current implemented architecture and verified validation results, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md) and [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

# Evaluation: Using openCARP & Open-Source Adult Male Torso–Heart Meshes

**Goal:** Evaluate whether we can use **openCARP** and **existing open-source adult male torso–heart meshes** instead of building idealized geometry from scratch, verify what this machine supports, and detail exact implementation options.

---

## 1. Local Environment & Feasibility Check

Checked directly on this workstation:

| Component | Status | Implication |
| :--- | :--- | :--- |
| **Windows Host** | `Python 3.14.7`, `git 2.45.1` installed; **`docker` not installed** | Cannot run openCARP Docker containers directly on Windows without installing Docker Desktop first. |
| **WSL2 Subsystem** | **Ubuntu 24.04.4 LTS (`noble`)** active on WSL2 (`6.18.58.1-microsoft-standard-WSL2`), `/usr/bin/python3` available | **Fully capable of running openCARP natively in Linux** (no VM setup needed). |
| **openCARP Binary** | Not yet installed inside WSL2 | Can be installed in WSL2 via the official Ubuntu **`.deb` release package (`apt`)** or via **Apptainer** (`apptainer pull docker://docker.opencarp.org/opencarp/opencarp:latest`), provided `sudo` privileges are available inside Ubuntu. |

**Verdict:** Yes—using real adult male human meshes and/or openCARP is **completely feasible** on this machine, either inside WSL2 Ubuntu or by loading the public tetrahedral human meshes directly in Python.

---

## 2. Open-Source Adult Male Human Torso & Heart Meshes Available

| Repository / Source | Anatomy Included | Format & Features | Suitability for Chest-Strap ECG & Regional Localization |
| :--- | :--- | :--- | :--- |
| **KIT Adult Male Torso & Heart FEM Mesh** *(Moss, Wülfers, Seemann, Loewe et al., Zenodo DOI: `10.5281/zenodo.8285403`)* | **Full adult male torso + embedded heart/ventricles** (plus RVOT-subdivided variant) | **VTK Unstructured Grid (`.vtu`)** tetrahedral meshes (`Torso.vtu`: 2.36 GB, **4,252,911 nodes / 24,954,345 tets**; `Torso_RVOTsubdivided.vtu`: 2.56 GB) + `material.tab` | **Too dense for 16 GB laptop RAM:** 24.95M tetrahedra causes excessive memory footprint during 3D sparse FEM assembly and AMG setup on a 15.8 GB machine. |
| **BodyParts3D Torso Organ Meshes *(Selected Active Mesh)*** *(Grychtol, Zenodo DOI: `10.5281/zenodo.11047831`)* | **Adult human torso, left/right lungs, 4-chamber heart wall, left/right intracardiac blood volumes, major vessels & blood** (22 labeled tissues) | **Gmsh `.msh`** (`Torso with organs.msh`, 294.8 MB: **1,177,711 nodes / 6,815,244 tets**; coordinates in mm) | **Selected active mesh:** Fits comfortably inside 15.8 GB RAM (~0.81 s cached load, ~13.6 s/electrode AMG solve) while preserving separate heart walls, blood pools, and lungs. |
| **Strocchi et al. (2020) Four-Chamber Heart Cohort** *(Zenodo DOI: `10.5281/zenodo.3890033`)* | Adult **4-chamber heart** (RA, LA, RV, LV) | Native **openCARP** format (`.pts`, `.elem`) with rule-based fiber orientations (`.lon`), region labels, and Universal Ventricular Coordinates (UVCs) | **Heart-only:** Rich fiber/atrial detail, but **lacks a torso mesh**—requires registering and remeshing inside an outer thorax mesh before simulating chest-strap leads. |
| **ECGSIM (`ecgsim.org`) & EDGAR (`edgar.sci.utah.edu`)** | Adult male **torso, heart, lungs, and blood cavities** | Triangulated Boundary Element (BEM) surface meshes + calibrated Transmembrane Potential (TMP) datasets | **Strong reference:** Validated 12-lead/BSPM organ-surface models, though oriented toward BEM/MATLAB scripts rather than direct volumetric `.vtu` FEM meshes. |

> **Key Gap Across All Public Torso Meshes:** Standard macroscopic torso meshes (`zenodo.8285403`, ECGSIM, EDGAR) model bulk internal organs (heart, lungs, blood, torso), **not** a $10\text{–}40\,\mu\text{m}$ micro-layer for stratum corneum $\varepsilon_{\text{skin}}/\sigma_{\text{skin}}$ or thoracic skeletal muscle EMG bursts. Therefore, **dry chest-strap skin impedance (Cole–Cole) and pectoral EMG interference still need to be layered on in Python post-processing** regardless of which solver generates the torso potentials.

---

## 3. What Needs to Be Done: Comparing 3 Execution Workflows

Using a real adult human mesh is much better than hand-coding an idealized torso cylinder. Below is how the candidate workflows compare on top of the selected **BodyParts3D Torso Organ Mesh (`10.5281/zenodo.11047831`)**:

### Option A: Full `openCARP` Pipeline Inside WSL2 Ubuntu
Run the complete C++/PETSc cardiac electrophysiology simulator (`openCARP` + `carputils` + `meshtool`) inside WSL2:
1. **Install openCARP in WSL2:** Install prerequisite packages and the official Ubuntu `.deb` package (requires `sudo` inside WSL2) or pull an Apptainer image.
2. **Download & Convert the KIT Adult Male Mesh:** Fetch `zenodo.8285403`, inspect `material.tab`, and run `meshtool convert` to translate `.vtu` $\to$ `.pts`/`.elem` (if XML `.vtu` cell arrays trigger warnings in `meshtool`, re-export via Python `meshio` / ParaView to Legacy `.vtk` first).
3. **Add Missing Electrophysiology Definitions:** Raw geometric torso meshes require assigning **myocardial fiber orientations (`.lon`)**, **ionic cell models** (e.g., Ten Tusscher / Mitchell-Schaeffer), **His–Purkinje / stimulus timing sites**, and **atrial sources** (since `zenodo.8285403` provides ventricular meshes, adding an atrial source or dipole model is required to simulate P-waves!).
4. **Compute Lead Fields or `phie` Recovery:** Define chest-strap electrode coordinates on the torso skin mesh and use `carputils` / openCARP's **Lead Field method** (or $\phi_e$ recovery) to compute ECG waveforms.
5. **Python Post-Processing:** Apply the Cole–Cole dry-electrode impedance filter ($\varepsilon_{\text{skin}}, \sigma_{\text{skin}}$), skeletal EMG bursts, and regional heart-wall attribution.

- **Pros:** Gold-standard reaction-diffusion / monodomain / bidomain cellular wave propagation; great academic credibility if your thesis focuses on cardiac biophysics.
- **Cons:** Significant setup friction (`sudo` install in WSL2, `.vtu` $\to$ `.vtk` $\to$ `.elem` conversion, missing `.lon` fibers & missing atria in the torso dataset, slow parameter sweeps if testing dozens of strap placements and pathologies).

---

### Option B: Real Adult Human Torso Mesh (`zenodo.11047831`) + Direct Python 3D FEM Lead-Field Solver *(Implemented in Step 1)*
Use the anatomical **BodyParts3D Torso Organ Mesh (`Torso with organs.msh`, `10.5281/zenodo.11047831`)** directly inside Python (`meshio` + `scipy.sparse` + `pyamg` + `pyvista`):
1. **Download `10.5281/zenodo.11047831` into `04_simulation/meshes/bodyparts3d_torso/`** and cache the compacted 1.18M-node / 6.82M-tet mesh into `.cached_fem.npz` (~0.81 s subsequent load).
2. **Assign Gabriel (1996) Conductivities $\sigma(\mathbf{r})$** across all 22 labeled organ tags (`HeartWall` `0.25 S/m`, `BloodHeartLeft/Right` `0.65 S/m`, `LungLeft/Right` `0.07 S/m`, vessels `0.30 S/m`, `Body` `0.20 S/m`).
3. **Solve the 3D FEM Lead-Field via Helmholtz Reciprocity in Python:** For any chest-strap electrode pair $(a, b)$ placed on the outer torso skin surface mesh (`36,764` faces / `18,384` nodes), solve the sparse 3D P1-FEM Poisson system $\mathbf{K}\boldsymbol{\Psi}_k = \mathbf{e}_k$ once (`pyamg` + CG, ~13.6 s/electrode at `rtol=1e-10`) to extract exact 3D lead vectors $\mathbf{L}_{ab}(e)$ across all `1,703,047` `HeartWall` tetrahedra.
4. **Compute Regional Attribution & TMP Waves *(Step 2)*:** Partition the real 3D heart wall into anatomical territories (RV, RVOT, Septum, Anterior, Lateral, Inferior, Posterior, Apex + added atrial dipole center for P-waves), run the Eikonal/TMP wave engine, and layer MIT-BIH `nstdb` noise cleanly.

- **Pros:** Uses **real anatomical torso–lung–blood–heart geometry** that fits comfortably inside 15.8 GB RAM (unlike the 24.95M-tet KIT `.vtu`), avoids C++/MPI/fiber setup headaches, and integrates directly with PyVista and PyTorch/ML transfer matrices.
- **Cons:** Uses an Eikonal/TMP regional activation model rather than full reaction-diffusion cellular ion-channel PDEs (deferred to final Tier 3 cross-check with `openCARP` in WSL2).

#### Deep Dive on Option B: Role of `carputils`, Pipeline Flowchart & P1-FEM Equations

- **Does Option B use `openCARP`'s `carputils`?** **No**—not for the PDE solver itself. In the `openCARP` ecosystem, `carputils` is a Python orchestration wrapper that generates `.par` parameter files, invokes the compiled C++/MPI/PETSc `openCARP` binary on Linux, and parses `.igb`/`.pts`/`.elem` outputs. Because the Lead-Field problem is a **static linear 3D Poisson equation**, Option B assembles and solves the **exact same P1 Finite Element equations** directly in Python (`meshio` + `scipy.sparse` + `pyamg`) on the `Torso with organs.msh` adult mesh, without requiring C++/MPI installation or file conversion.

```mermaid
flowchart TD
    A["1. Load BodyParts3D Adult Torso Mesh (Torso with organs.msh)\n1.18M Nodes + 6.82M Tetrahedra + 22 Organ Tags"] --> B["2. Assign Gabriel (1996) Conductivities sigma_e\n(Blood 0.65, HeartWall 0.25, Lungs 0.07, Body 0.20 S/m)"]
    B --> C["3. Assemble 3D P1-FEM Stiffness Matrix K (N_nodes x N_nodes)\nK_pq = Integral sigma_e (grad N_p . grad N_q) dV"]
    C --> D["4. Solve Reciprocal Current Injection K Psi_k = e_k (Psi_g = 0)\nfor each candidate skin electrode k (scipy.sparse / PyAMG)"]
    D --> E["5. Extract 3D Lead Vectors inside Heart Tetrahedra\nL_ab(e) = +grad(Psi_a - Psi_b) for any electrode pair (a,b)"]
    E --> F["6. Instant ECG & Regional Heart Attribution\nV_ab(t) = Sum_regions Sum_e L_ab(e) . p_e(t)"]
```

**Mathematical Formulation (P1 Tetrahedral FEM & Helmholtz Reciprocity):**

1. **Governing Reciprocal PDE & Natural Neumann Skin Boundary:**
   For unit current injection on the torso domain $\Omega_{\text{torso}}$ with insulating air outside $\partial\Omega_{\text{skin}}$:

   $$-\nabla \cdot \big(\sigma(\mathbf{r}) \nabla \Psi(\mathbf{r})\big) = I_{\text{electrode}}(\mathbf{r}) \quad \text{in } \Omega_{\text{torso}}, \qquad \hat{\mathbf{n}} \cdot \nabla \Psi = 0 \quad \text{on } \partial\Omega_{\text{skin}}$$

2. **P1 Tetrahedral Basis Gradients (Constant Inside Each Tetrahedron $e$):**
   For a linear tetrahedron $e$ with vertices $(x_1,y_1,z_1) \dots (x_4,y_4,z_4)$ and volume $V_e$:

   $$\begin{bmatrix} 1 & x_1 & y_1 & z_1 \\ 1 & x_2 & y_2 & z_2 \\ 1 & x_3 & y_3 & z_3 \\ 1 & x_4 & y_4 & z_4 \end{bmatrix}^{-1} = \begin{bmatrix} c_1 & c_2 & c_3 & c_4 \\ \nabla N_1 & \nabla N_2 & \nabla N_3 & \nabla N_4 \end{bmatrix}$$

3. **Local $4 \times 4$ Element Conductance Matrix:**
   Summing $K^{(e)}$ over all tetrahedra with Gabriel (1996) organ conductivities $\sigma_e$ yields the global sparse symmetric positive-definite matrix $\mathbf{K}$:

   $$K^{(e)}_{pq} = \sigma_e \, V_e \, \big(\nabla N_p^{(e)} \cdot \nabla N_q^{(e)}\big), \qquad p, q \in \{1, 2, 3, 4\}$$

4. **Single-Electrode Reciprocal Solve & Linear Superposition:**
   Fixing one reference ground node $g$ ($\Psi_g = 0$) and solving once per candidate skin electrode $k$ via Algebraic Multigrid (`pyamg` / `scipy.sparse.linalg`) allows instant linear combination for any bipolar pair $(a, b)$:

   $$\mathbf{K} \, \boldsymbol{\Psi}_k = \mathbf{e}_k, \qquad \boldsymbol{\Psi}_{ab} = \boldsymbol{\Psi}_a - \boldsymbol{\Psi}_b$$

5. **3D Lead Vector Extraction Inside Each Heart Tetrahedron $e$:**
   In the positive weak form ($\mathbf{K}\boldsymbol{\Phi} = \mathbf{f}$ with $f_{n_p} = +\nabla N_p^{(e)} \cdot \mathbf{p}_e$ and $\mathbf{K}\boldsymbol{\Psi}_k = +\mathbf{e}_k$), $\nabla(\Psi_a - \Psi_b)$ points from negative electrode $b$ toward positive electrode $a$:

   $$\mathbf{L}_{ab}(e) = +\sum_{p=1}^{4} \big(\Psi_a(n_p) - \Psi_b(n_p)\big) \, \nabla N_p^{(e)}$$

6. **Regional Heart Attribution & Transmembrane Potential Source Superposition:**
   With local myocardial dipole $\mathbf{p}_e(t)$ generated by Eikonal/TMP action potential waves $U_e(t)$ (plus an atrial dipole source for P-waves), the signal received by channel $(a,b)$ from anatomical region $m$ is:

   $$\mathbf{p}_e(t) = -V_e \, \sigma_i \, \nabla U_e(t), \qquad V_{ab}^{(m)}(t) = \sum_{e \in \text{Region } m} \mathbf{L}_{ab}(e) \cdot \mathbf{p}_e(t)$$

---

### Option C: Hybrid ("Best of Both Worlds" — Deferred Tier 3)
1. **Steps 1–4 in Option B:** Run the entire Python P1-FEM Lead-Field + Eikonal/TMP + Regional Attribution + PyVista Desktop App on the real `zenodo.11047831` torso–heart–lung mesh in `.conda_env`.
2. **Final Deferred Tier 3 Double-Check (`openCARP` in WSL2):** Once Steps 1–4 are complete and verified, install `openCARP` inside WSL2 Ubuntu and cross-check 1–2 reference beats on the same anatomical mesh.

---

## 4. Step 1 Verification Status (Completed)

- Created dedicated Python 3.12 Conda environment at `.conda_env` with `numpy`, `scipy`, `pyamg`, `meshio`, `pyvista`, `pyvistaqt`, `PyQt5`, `matplotlib`, and `pytest`.
- Audited KIT `Torso.vtu` (`zenodo.8285403`) via HTTP range header (`4,252,911` nodes / `24,954,345` tets, `2.36 GB`), confirmed it risks OOM on 15.8 GB RAM, and adopted **BodyParts3D `Torso with organs.msh` (`zenodo.11047831`, `1,177,711` nodes / `6,815,244` tets)**.
- Implemented `mesh_loader.py` and `fem_leadfield.py` and passed all 4 Tier 1 tests in `test_tier1_validation.py` (see `04_simulation/logs/step1_benchmark_report.txt`).
