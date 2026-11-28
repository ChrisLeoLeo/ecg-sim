> [!NOTE]
> **Archived Design Document:** This early planning note records initial physics trade-offs and pre-build design ideas. For the current implemented architecture and verified validation results, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md) and [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

# Biophysical Simulation Plan & Accuracy Analysis

**Goal:** Design a physically grounded 3D thorax volume-conductor and multi-region cardiac simulator (`04_simulation/`) to evaluate **multi-electrode chest strap** geometries (horizontal 1-line ring vs. edge-staggered vs. tilted strap), predict exact regional heart-wall reception at each electrode, and quantify the limits of electromagnetic realism.

---

## 1. Bioelectromagnetic Field Spreading: Roles of $\mu$, $\varepsilon$, and $\sigma$

At ECG frequencies ($f \in [0.05, 250]\text{ Hz}$, characteristic wavelength $\lambda \gg 10^6\text{ m} \gg \text{torso dimensions}$), Maxwell's equations reduce cleanly under the **electro-quasistatic (EQS)** approximation:

### 1.1 Magnetic Permeability ($\mu$)
- Biological tissues and skin are **non-magnetic** ($\mu_r \approx 1.0000$, $\mu \approx \mu_0 = 4\pi \times 10^{-7}\text{ H/m}$).
- Inductive magnetic coupling ($\partial \mathbf{B}/\partial t$) at $\le 250\text{ Hz}$ is negligible ($\sim 10^{-9}$ relative to resistive conduction), so the electric field inside the body is conservative ($\mathbf{E} = -\nabla \Phi$). **Varying $\mu$ across organs or skin has virtually zero effect on surface ECG potentials.**

### 1.2 Internal Thorax Tissues: Conductivity ($\sigma$) Governs 3D Field Spreading
In the frequency domain ($\omega = 2\pi f$), current continuity gives the generalized EQS Poisson equation:

$$\nabla \cdot \Big( \big(\sigma(\mathbf{r}, \omega) + j\omega \varepsilon_0 \varepsilon_r(\mathbf{r}, \omega)\big) \nabla \Phi(\mathbf{r}, \omega) \Big) = -\nabla \cdot \mathbf{J}_{\text{source}}(\mathbf{r}, \omega)$$

In internal hydrated tissues at $10\text{–}100\text{ Hz}$ (per **Gabriel et al., 1996 / 2009**), displacement currents $j\omega\varepsilon_0\varepsilon_r$ remain small compared to ohmic conduction currents $\sigma$, meaning **3D spatial potential spreading from the heart to the dermis is dominated (>95%) by tissue conductivity ratios $\sigma(\mathbf{r})$ and organ geometry**:

| Tissue Compartment | Typical Conductivity $\sigma$ ($10\text{–}100\text{ Hz}$, Gabriel et al.) | Physical Effect on Field Spreading |
| :--- | :--- | :--- |
| **Intracardiac Blood** | $\approx 0.60\text{–}0.70\text{ S/m}$ | High-conductivity core inside the ventricles; creates the **Brody Effect** (enhances radial wall dipoles and attenuates tangential dipoles). |
| **Myocardium (Heart Muscle)** | $\approx 0.20\text{–}0.40\text{ S/m}$ (anisotropic along fiber sheets) | Active bioelectric source tissue; fiber anisotropy shapes transmural current flow. |
| **Skeletal Muscle (Pectoral / Intercostal)** | $\approx 0.20\text{–}0.40\text{ S/m}$ (longitudinal) / $\sim 0.05\text{ S/m}$ (transverse) | Anisotropic outer thoracic shell that smears potentials slightly parallel to muscle fibers. |
| **Inflated Lungs** | $\approx 0.05\text{–}0.10\text{ S/m}$ | Low-conductivity air-filled cavities flanking the heart; channels electrical current forward through the anterior mediastinum toward $V_1\text{–}V_4$. |
| **Subcutaneous Fat (Adipose)** | $\approx 0.02\text{–}0.04\text{ S/m}$ | Resistive insulating layer under the skin that acts as a **spatial low-pass filter**, dampening peak amplitude and blurring sharp focal epicardial gradients. |

### 1.3 Skin Surface & Dry Electrode Interface: Both $\varepsilon_{\text{skin}}$ and $\sigma_{\text{skin}}$ Are Critical
While $\sigma$ dominates *inside* the torso, the **stratum corneum (SC)**—the $10\text{–}40\,\mu\text{m}$ outermost dead lipid/corneocyte skin layer—behaves completely differently:
- **Outer Boundary:** Outside the body in air ($\sigma_{\text{air}} = 0$), current cannot leave the skin, giving the Neumann condition $\hat{\mathbf{n}} \cdot \nabla \Phi = 0$.
- **Dry Electrode High Impedance:** Dry stratum corneum has very low static conductivity and low relative permittivity ($\varepsilon_r \approx 10\text{–}15$ when dry, rising substantially with sweat hydration). Together with microscopic air gaps under dry textile chest-strap pads, skin-electrode contact impedance reaches **$100\,\text{k}\Omega\text{ to }>1\,\text{M}\Omega$** at low ECG frequencies (vs. a few $\text{k}\Omega$ for wet $\text{Ag/AgCl}$ gel).
- **Cole–Cole Dispersion & Equivalent Circuit:** Frequency-dependent skin dispersion is modeled by the Cole–Cole equation:

$$\varepsilon^*(\omega) = \varepsilon_\infty + \sum_n \frac{\Delta \varepsilon_n}{1 + (j\omega\tau_n)^{(1-\alpha_n)}} + \frac{\sigma_s}{j\omega\varepsilon_0}$$

In circuit form at each chest-strap electrode $k$, this maps to a parallel stratum corneum resistance $R_{\text{SC}, k}$ and non-ideal Constant Phase Element capacitance $\text{CPE}_{\text{SC}, k}$ (capturing $\varepsilon_{\text{SC}}, \alpha$) in series with dermis resistance $R_{\text{dermis}}$ and the Analog Front-End (AFE) input impedance $Z_{\text{in}}$:

$$V_{\text{measured}, k}(\omega) = V_{\text{dermis}, k}(\omega) \cdot \frac{Z_{\text{in}}(\omega)}{Z_{\text{in}}(\omega) + Z_{\text{skin}, k}(\omega)}$$

**Why modeling skin $\varepsilon$ and $\sigma$ matters:**
1. **Low-Frequency Phase & ST Distortion:** If $Z_{\text{skin}}(\omega)$ approaches $Z_{\text{in}}(\omega)$ near $0.05\text{–}0.5\text{ Hz}$, it introduces phase shift and amplitude droop that distort ST-segment elevation/depression.
2. **Sweat / Hydration Adaptation:** Modeling rising $\sigma_{\text{SC}}$ and $\varepsilon_{\text{SC}}$ over the first 5–15 minutes of strap wear captures the real-world warm-up curve of dry textile electrodes.
3. **Motion Artifact Synthesis:** Strap tension shifts modulate microscopic contact area and air-gap capacitance $C_{\text{SC}}(t)$ plus half-cell potential $E_{\text{hc}}(t)$, generating realistic dry-electrode motion spikes.

---

## 2. Body Topology & Heart Position: Modeling Accuracy Tiers

Surface potential gradients depend heavily on **anatomical asymmetry**: the heart is *not* centered in the thorax—it sits anteriorly ($3.5\text{–}5\text{ cm}$ behind the left parasternal wall near $V_2\text{–}V_4$ vs. $10\text{–}14\text{ cm}$ from the posterior back), shifted leftward, and tilted $\sim 40^\circ\text{–}45^\circ$ inferior-anterior-leftward.

| Tier | Geometry & Volume Conductor Method | Estimated Relative Accuracy (vs. Clinical BSPM)* | Compute Speed | Pros & Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Analytical Eccentric Elliptical Cylinder** | Homogeneous torso with image reflections + eccentric tilted heart coordinates | Moderate (~70–80% spatial amplitude correlation) | Sub-millisecond | Fast and captures $10\times\text{–}25\times$ front-vs-back proximity asymmetry, **but ignores lung current channeling and subcutaneous fat blurring**. |
| **Tier 2: 3D Heterogeneous Finite-Difference / BEM Thorax Solver** *(Recommended)* | 3D anatomical voxel/mesh thorax with **blood cavities, lungs, muscle, fat, skin**, plus eccentric tilted heart & **Cole–Cole electrode filter** | High (~85–93% waveform & regional morphology fidelity) | ~1–3 s setup per electrode; $<10\text{ ms}$ per heartbeat | Captures Brody effect, anterior lung window, fat thickness sensitivity (BMI sweep!), and arbitrary 3D strap layouts. Uses **Helmholtz Reciprocity** so the 3D PDE is solved only once per electrode. |
| **Tier 3: Patient-Specific MRI/CT Bidomain FEM** | Segmented CT/MRI individual organs + detailed Purkinje fiber mesh | Very High (>95% individual-specific match) | Minutes to hours per run | Gold standard for clinical personalization, but unnecessary and too slow for optimizing strap topologies across body types. |

*\*Estimated relative fidelity ranges reflect modeling expectations from standard volume-conductor literature (homogenous vs. inhomogeneous torso BEM/FDM benchmarks such as ECGSIM) rather than a single universal error figure.*

### The Helmholtz Lead-Field Reciprocity Trick (Fast & Exact for Tier 2)
Instead of solving the 3D Poisson PDE at every millisecond of the cardiac cycle, reciprocity gives the **exact** 3D sensitivity field $\mathbf{L}_{ab}(\mathbf{r})$ for any electrode pair $(a, b)$ from a single static solve:
1. Inject unit current $+1\text{ A}$ at electrode $a$ and $-1\text{ A}$ at electrode $b$ on the 3D heterogeneous skin surface.
2. Solve the sparse 3D linear system $\nabla \cdot (\sigma(\mathbf{r}) \nabla \psi_{ab}(\mathbf{r})) = 0$ once (`scipy.sparse.linalg`).
3. Compute the **3D Lead Vector Field** inside the heart voxels: $\mathbf{L}_{ab}(\mathbf{r}) = -\nabla \psi_{ab}(\mathbf{r})$.
4. Once $\mathbf{L}_{ab}(\mathbf{r})$ is precomputed, simulating *any* arrhythmia, ischemia, or heartbeat at $500\text{ Hz}$ is an instant dot product!

---

## 3. Regional Heart Signal Attribution ("Which Area Reaches Which Electrode?")

To answer *exactly* which area of the heart reaches which strap electrode—and whether regional localization is achievable—we subdivide the 3D myocardium into **$M$ discrete anatomical segments** (following clinical coronary/AHA ventricular territories + atria):

- **Atrial Segments (2–3):** Right Atrium / SA region ($m_1$), Left Atrium ($m_2$).
- **Ventricular Segments (9–10):** RV Outflow Tract (RVOT), RV Free Wall, Anteroseptal, Inferoseptal, Anterior (LAD), Anterolateral (LCx/Diag), Inferolateral/Posterior (LCx/RCA), Inferior/Diaphragmatic (RCA), and LV Apex.

Because superposition holds in linear volume conductors, the potential measured on strap channel $(a, b)$ decomposes **explicitly by heart region**:

$$V_{ab}(t) = \sum_{m=1}^{M} V_{ab}^{(m)}(t) = \sum_{m=1}^{M} \mathbf{L}_{ab}(\mathbf{r}_m) \cdot \mathbf{p}_m(t)$$

From this decomposition, the simulator directly computes three critical metrics:
1. **Regional Reception Matrix $S_{(a,b), m} = \|\mathbf{L}_{ab}(\mathbf{r}_m)\|$ ($\mu\text{V} / (\text{mA}\cdot\text{cm})$):** Shows how strongly each heart wall couples to each strap channel (quantifying the near-field proximity advantage of $V_1\text{–}V_6$ pads over anterior vs. lateral vs. posterior walls).
2. **Fractional Signal Attribution:** What percentage of Channel $k$'s QRS or ST deflection stems from the Anterior wall vs. Septum vs. Lateral wall vs. Inferior wall.
3. **Regional Invertibility / Separability Score:** Testing whether a linear or ML inverse estimator $\hat{\mathbf{p}}_{\text{region}}(t) = f(\mathbf{V}_{\text{strap}}(t))$ can reliably separate **Anterior vs. Lateral vs. Inferior vs. Septal** abnormalities without cross-talk confusion.

---

## 4. Accurate Calculation of Cardiac Waves (P, QRS, ST-T) & Skeletal EMG Waves

To ensure realistic morphology rather than hand-drawn synthetic pulses, we model **cellular electrophysiology waves** (following van Oosterom's **Equivalent Double Layer / Transmembrane Potential (TMP)** approach used in **ECGSIM**) alongside **thoracic skeletal EMG interference**:

### 4.1 Cardiac Myocardial Waves (Transmembrane Action Potential Engine)
Each myocardial region $m$ is assigned a continuous physiological Transmembrane Action Potential waveform $U_m(t)$ controlled by 4 biophysical parameters:
- **Activation Time ($\tau_{\text{dep}, m}$):** Driven by fast His–Purkinje conduction ($\sim 2\text{–}4\text{ m/s}$) in healthy ventricles vs. slow cell-to-cell propagation ($\sim 0.4\text{–}0.8\text{ m/s}$) during bundle branch blocks or ectopic PVCs.
- **Resting & Plateau Potentials ($U_{\text{rest}, m}, U_{\text{plat}, m}$):** Healthy cardiomyocytes rest near $-85\text{ mV}$ and plateau near $+15\text{ mV}$ ($\Delta U \approx 100\text{ mV}$). Ischemic tissue exhibits depolarized resting potential and depressed/shortened plateau.
- **Repolarization Time & Gradient ($\tau_{\text{rep}, m}$):** Modeling physiological endocardial-to-epicardial and apico-basal $\text{APD}$ gradients naturally produces **concordant upright T-waves** in normal leads (solving the classic flaw of simplistic models that invert the T-wave).

Each region's instantaneous equivalent dipole $\mathbf{p}_m(t)$ combines local wavefront depolarization ($dU_m/dt$) and spatial repolarization/injury gradients:

$$\mathbf{p}_m(t) = w_{\text{dep}, m}\,\hat{\mathbf{n}}_m\,\frac{dU_m(t)}{dt} + w_{\text{rep}, m}\,\hat{\mathbf{n}}_m\,\big(U_m(t) - \bar{U}_{\text{neighbors}}(t)\big)$$

**Result:** Pathologies emerge organically from cellular physics rather than manual curve-drawing:
- **P-Wave:** Sequential Right Atrium $\to$ Left Atrium $U_m(t)$ activation wave (disorganized multi-wavelet baseline in **AFib**).
- **QRS Complex & Conduction Blocks:** Delaying $\tau_{\text{dep}}$ by $+50\text{–}70\text{ ms}$ in RV regions produces **RBBB** ($rSR'$ in anterior-right strap electrodes); delaying LV septum/free-wall produces **LBBB** (broad notched $R$ in lateral electrodes).
- **Regional ST-Elevation / Depression (STEMI/Ischemia):** Depressing $U_{\text{plat}, m}$ and raising $U_{\text{rest}, m}$ in *one* coronary territory (e.g., Anterior LAD vs. Inferior RCA vs. Lateral LCx) creates a true systolic + diastolic **injury current vector** $\to$ authentic ST elevation over the ischemic wall and reciprocal ST depression opposite it!
- **PVC Origin & Long QT:** Triggering $\tau_{\text{dep}}$ at a single ectopic region $m_0$ generates authentic regional PVC polarity, while prolonging $\tau_{\text{rep}, m}$ shifts QT/QTc.

### 4.2 Thoracic Skeletal Muscle EMG & Motion Waves
Because chest straps sit directly over **pectoralis major, intercostal, and serratus anterior** muscles, true "heart vs. skeletal EMG" separation is a major ML challenge:
- **Skeletal EMG Model:** Distributed stochastic dipole bursts placed inside the outer thoracic muscle shell ($20\text{–}250\text{ Hz}$ Shaded-band filtered firing trains synchronized with respiration or arm movement) projected through the fat/skin layers onto each electrode.
- **Impact:** Naturally captures how anterior electrodes over pectoralis major pick up strong arm-swing EMG while lateral/intercostal electrodes pick up respiratory muscle activity—directly testing multi-channel DL denoising!

---

## 5. Modular Implementation Plan for `04_simulation/`

If you approve this design, we will build the simulator in `04_simulation/` across 4 clean Python modules:

1. **`torso_volume_conductor.py`**
   - Constructs a parameterized 3D thorax grid (adjustable chest width/depth, subcutaneous fat thickness, lung air volume, eccentric tilted heart position) with Gabriel conductivity tensors $\sigma(\mathbf{r})$.
   - Implements the sparse 3D Helmholtz Lead-Field solver + Cole–Cole dry-skin/AFE impedance filter ($\varepsilon_{\text{SC}}, \sigma_{\text{SC}}, Z_{\text{in}}$).
2. **`cardiac_source_model.py`**
   - Implements the 12-region anatomical heart model (Atria + AHA Ventricular Walls + RV) with TMP action-potential wave synthesis for **Normal Sinus, AFib, RBBB, LBBB, Anterior/Lateral/Inferior/Posterior Ischemia, Regional PVCs, and Long QT**, plus thoracic **skeletal EMG & strap motion artifacts**.
3. **`strap_electrode_optimizer.py`**
   - Evaluates user-defined chest-strap layouts:
     - *Layout A:* 1-line horizontal ring ($N = 2\text{ to }8$ pads, e.g., Frontier X2 2-pad baseline vs. 4–6 pad array),
     - *Layout B:* Top/bottom edge-staggered strap ($\Delta y = 4\text{–}5\text{ cm}$ zig-zag on one strap),
     - *Layout C:* Tilted diagonal strap ($10^\circ\text{–}20^\circ$).
   - Outputs per-channel waveforms, **SVD rank / spatial orthogonality**, **Regional Heart Reception Heatmap**, and **Area Localization Accuracy** across layouts.
4. **`run_simulation_report.py` (Visual Figures & Interactive HTML Report)**
   - Generates visual 3D/2D thorax + heart cross-sections with strap pad placements, simulated multi-channel ECG traces, regional attribution bar/heatmaps, and horizontal vs. staggered strap comparisons.

---

### Accuracy & Calibration Strategy
To ensure our simulator doesn't stay purely theoretical:
- **Sanity Check 1 (12-Lead Calibration):** Place virtual standard electrodes ($I, II, III, V_1\text{–}V_6$) on the torso model and verify realistic R-wave progression ($V_1 \to V_5$), upright $P/QRS/T$ in Lead II, inverted $aVR$, and authentic $1\text{–}3\text{ mV}$ amplitudes.
- **Sanity Check 2 (ECGSIM / PTB-XL Cross-Check):** Compare simulated regional ischemia ST shifts and LBBB/RBBB morphologies against known clinical patterns in PTB-XL before using the forward operator $\mathbf{H}$ to synthesize multi-channel strap data for ML training.
