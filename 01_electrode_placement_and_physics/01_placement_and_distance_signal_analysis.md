# Biophysical Analysis: Electrode Placement & Inter-Electrode Distance

## 1. Biophysical Principles of Wearable Bipolar ECG

### 1.1 Lead Vector & Cardiac Dipole Model
At any instant $t$, the myocardium's electrical activity can be approximated to first order as an equivalent cardiac dipole vector $\mathbf{p}(t)$ located in the thorax. A bipolar pair of surface electrodes at positions $\mathbf{r}_1$ and $\mathbf{r}_2$ measures the potential difference:

$$\Delta \Phi(t) = \mathbf{L}(\mathbf{r}_1, \mathbf{r}_2) \cdot \mathbf{p}(t) = |\mathbf{L}| \, |\mathbf{p}(t)| \cos\theta(t)$$

where $\mathbf{L}(\mathbf{r}_1, \mathbf{r}_2)$ is the **lead vector** governed by the torso volume conductor geometry, and $\theta(t)$ is the angle between the lead axis and the cardiac dipole vector.

For a **compact single-site wearable** whose inter-electrode distance $d = \|\mathbf{r}_1 - \mathbf{r}_2\|$ is much smaller than its distance $r$ to the heart ($d \ll r$):
1. **Linear Scaling with Spacing ($d$):** Because the electrodes sample a local spatial potential gradient $\nabla \Phi \cdot \Delta \mathbf{r}$, signal amplitude scales **approximately linearly with inter-electrode distance $d$**. Halving electrode spacing roughly halves the raw differential cardiac voltage ($\mu\text{V}$).
2. **Rapid Radial Attenuation with Distance ($r$):** Across the thorax and toward peripheral sites, the electric field gradient of a dipole decays steeply with distance from the heart ($\propto 1/r^2$ for potential, $\propto 1/r^3$ for the spatial potential gradient between two nearby electrodes).
3. **Orientation Sensitivity ($\cos\theta$):** At short distances ($2\text{–}5\text{ cm}$), even a $30^\circ\text{–}45^\circ$ angular misalignment relative to the heart's electrical axis causes steep amplitude drops—or completely nulls either the P-wave or QRS vector depending on atrial vs. ventricular axis differences.

### 1.2 Why Limbs Are Near-Equipotential (The Single-Wrist Problem)
Unlike the thorax, the upper and lower limbs contain no cardiac current sources and act largely as resistive, cylindrical **volume conductor conduits** extending from the shoulder/hip attachment planes:
- **Cross-Body Wrist-to-Finger (Lead I):** Touching the opposite hand's finger to a watch bezel measures $\Phi_{\text{Left Shoulder}} - \Phi_{\text{Right Shoulder}}$. The arms simply act as biological extension wires spanning the entire torso dipole, yielding **$100\text{–}1,000\,\mu\text{V}$** signals.
- **Same-Wrist Passive Differential:** Placing both electrodes a few centimeters apart on the *same* wrist puts both contacts far down an almost equipotential conduit ($V_1 \approx V_2$). The residual potential gradient across a single wrist shrinks by orders of magnitude, leaving cardiac waveforms buried beneath skeletal muscle EMG, skin-electrode half-cell drift, and 50/60 Hz interference.

---

## 2. Quantitative Comparison Across Body Placements

The table below synthesizes reported signal amplitudes, dominant noise mechanisms, and diagnostic viability from wearable ECG literature (Puurtinen et al., Nedios et al., Klum et al., Escalona/WASTCArD, and ear/wrist-ECG studies):

| Body Site / Configuration | Typical Spacing $d$ | Peak-to-Peak QRS ($\mu\text{V}$) | P-Wave ($\mu\text{V}$) | Typical Raw SNR | Dominant Noise / Artifacts | Wave Visibility (R, P, QRS, ST-T) | 24/7 Passive Comfort |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard Holter / Precordial Reference** (e.g., MLII / optimal precordial) | $10\text{–}15\text{ cm}$ (or cross-chest) | $700\text{–}3,000\,\mu\text{V}$ ($0.7\text{–}3\text{ mV}$) | $70\text{–}180\,\mu\text{V}$ | High ($>15\text{–}25\text{ dB}$) | Baseline wander, pectoral EMG during heavy arm motion | **R:** Excellent<br>**P:** Good<br>**QRS/ST-T:** Good (1 axis) | Low–Moderate (bulky wires/patch span) |
| **Chest / Clavicle Mini-Patch** (diagonal over V2–V4 or upper-left chest) | $5.0\text{–}8.0\text{ cm}$ | $\sim 300\text{–}1,500\,\mu\text{V}$ | $\sim 30\text{–}100\,\mu\text{V}$ | Moderate–High ($10\text{–}20\text{ dB}$) | Pectoral EMG, skin stretch, sweat/adhesive degradation | **R:** Excellent<br>**P:** Fair–Good (axis-dependent)<br>**QRS/ST-T:** Fair–Good | High (compact adhesive/strap footprint) |
| **Ultra-Compact Chest Micro-Patch** | $2.0\text{–}3.0\text{ cm}$ | $\sim 100\text{–}400\,\mu\text{V}$ (highly placement-sensitive) | $\sim 10\text{–}40\,\mu\text{V}$ | Low–Moderate ($3\text{–}12\text{ dB}$) | AFE thermal/1/f noise, dry-contact impedance, EMG | **R:** Good<br>**P:** Marginal (often near $15\text{–}60\,\mu\text{V}$ noise floor)<br>**ST-T:** Fragile | Very High (coin/sensor-pod scale) |
| **Left Upper-Arm Band** (MUAC, co-planar $-30^\circ$ to $+30^\circ$ axis) | $4.0\text{–}8.0\text{ cm}$ (circumferential/axial) | $\sim 50\text{–}150\,\mu\text{V}$ (typical $\sim 70\,\mu\text{V}_{p-p}$) | Single-digit to low-tens $\mu\text{V}$ (sub-$15\,\mu\text{V}$) | Very Low–Low ($\le 0\text{ to }6\text{ dB}$ raw) | **Severe biceps/deltoid/triceps EMG**, armband slippage, dry-electrode contact noise | **R:** Good w/ DSP (>93% Se, >99% PPV at rest/mild motion)<br>**P/ST-T:** **Very difficult** without SAECG or AI enhancement | High (no torso adhesive; sleeve-compatible) |
| **Ear-ECG / Neck-ECG** (in-ear or cEEGrid peri-auricular) | $1.5\text{–}5.0\text{ cm}$ | $\sim 20\text{–}150\,\mu\text{V}$ ($10\text{–}50\times$ attenuation) | $\sim 1\text{–}10\,\mu\text{V}$ | Very Low ($\le 0\text{ dB}$ raw; $\sim 6\text{–}10\text{ dB}$ post-ICA/EKF) | Jaw/facial/neck EMG (chewing, talking), EEG brain activity, canal motion | **R:** Fair (rest) / Poor (jaw motion)<br>**P/ST-T:** Invisible per-beat | High (earbud form factor), poor for 24/7 clinical morphology |
| **Cross-Body Wrist-to-Finger** (Smartwatch Lead I benchmark) | Across torso | $100\text{–}1,000\,\mu\text{V}$ | $\sim 20\text{–}100\,\mu\text{V}$ | Moderate–High (while still) | Finger dry-skin impedance, hand tremor EMG | **R:** Excellent<br>**P:** Fair–Good (at rest)<br>**ST-T:** Limited to lateral Lead I | **Not passive** (requires 30 s two-hand hold) |
| **Single-Wrist Passive Differential** (both electrodes on same wrist) | $2.0\text{–}5.0\text{ cm}$ (same wrist) | $\le 2\text{–}20\,\mu\text{V}$ (up to $\sim 20\text{–}50\,\mu\text{V}$ on distal forearm in best cases) | $< 1\text{–}3\,\mu\text{V}$ (below thermal/EMG noise) | Negative ($\ll 0\text{ dB}$) | Forearm/wrist tendon & muscle EMG, motion artifacts, 50/60 Hz interference | **R:** Unreliable / Infeasible<br>**P/QRS/ST-T:** Absent | Maximum comfort, **physically infeasible** |

---

## 3. Quantitative Impact of Inter-Electrode Distance ($d$) and Axis Orientation ($\theta$)

1. **The Precordial Distance Curve (Puurtinen et al., 2009; Nedios et al.; Klum et al., 2020):**
   - Body Surface Potential Mapping (BSPM) evaluations across 120 leads demonstrate a strong positive correlation between bipolar spacing and QRS amplitude ($r \approx 0.78$), with optimal ~8 cm precordial pairs capturing $700\text{–}2,300\,\mu\text{V}$ QRS and $70\text{–}180\,\mu\text{V}$ P-waves.
   - **The $\sim 5\text{ cm}$ Engineering Sweet Spot:** Both Puurtinen et al. (5 cm BSPM optimization) and Klum et al. (55 mm wearable cardiorespiratory patch) converge on **5.0–5.5 cm** as the practical threshold where a compact single-patch still retains clean QRS detection and usable P/T features.
   - **Below $2\text{–}3\text{ cm}$:** QRS detection can still succeed with low-noise AFEs, **but P-wave amplitudes routinely drop into or below the $15\text{–}60\,\mu\text{V}$ typical surface noise floor**, rendering AV blocks and P-wave confirmation unreliable without heavy ensemble averaging or deep denoising.
   - **Above $10\text{ cm}$:** Amplitude gains begin to saturate relative to comfort loss; wider patches flex more over the ribcage during breathing and twisting, increasing baseline wander and motion-induced skin-stretch artifacts.

2. **Upper-Arm Angular Sensitivity (Escalona, Lynn, Villegas / WASTCArD):**
   - Along the left mid-upper arm circumference (MUAC), moving toward the elbow attenuates QRS amplitude from the $10^{-5}\text{ V}$ range ($\sim 70\,\mu\text{V}_{p-p}$) down into the $10^{-6}\text{ V}$ range.
   - Rotating the electrode pair around the arm reveals a sharp directional sweet spot: bipolar axes oriented between **$-30^\circ$ and $+30^\circ$** co-planar with the chest/axilla plane maximize the Lead-I projection, achieving $>93\%$ QRS sensitivity, $>99\%$ PPV, and $R^2 \approx 0.95\text{–}0.99$ HRV correlation against chest ECG under controlled conditions. However, per-beat P-waves remain at the few-microvolt level and usually require Signal-Averaged ECG (SAECG) or temporal multi-beat neural reconstruction to recover.

3. **Dry vs. Wet Electrodes & Electronic Noise Floor:**
   - Dry/textile wearable electrodes exhibit skin-electrode contact impedances 1–2 orders of magnitude higher ($100\text{ k}\Omega\text{–}10\text{ M}\Omega$) than wet $\text{Ag/AgCl}$ gel ($1\text{–}10\text{ k}\Omega$), amplifying common-mode-to-differential conversion of 50/60 Hz mains and triboelectric cable/motion artifacts.
   - Therefore, shrinking $d$ or moving off the chest requires **active buffering** or ultra-high input impedance, low-noise AFEs (input-referred noise $\le 1\text{–}3\,\mu\text{V}_{\text{rms}}$) plus Edge AI/DSP denoising.

---

## 4. Physical Feasibility Verdict for This Project

Given the locked project requirement of **continuous 24/7 passive monitoring** targeting **broad arrhythmias AND P-wave/QRS/ST-T morphology**:

| Candidate Placement | Feasibility Verdict | Reasoning & Role in Project |
| :--- | :--- | :--- |
| **Single-Wrist Passive Differential** | **Eliminated (Physically Infeasible)** | Equipotential limb physics attenuates cardiac signals to single-digit/low-tens $\mu\text{V}$, destroying P-waves, ST-T morphology, and even reliable R-peaks during normal wrist movement. |
| **Cross-Body Wrist-to-Finger** | **Reference / Benchmark Only** | Produces solid Lead-I morphology ($\sim 0.1\text{–}1\text{ mV}$) for spot checks, but fails the **passive 24/7 hands-free** constraint. |
| **Left Upper-Arm Band ($4\text{–}8\text{ cm}$)** | **Conditional / High-Risk for Morphology** | High comfort and strong passive R-peak/HRV/AFib feasibility ($\sim 70\,\mu\text{V}$ QRS), **but extreme Edge-AI challenge** for per-beat P-waves, AV blocks, and ST/QT morphology due to biceps/deltoid EMG and sub-15 µV P-waves. |
| **Chest / Upper-Torso Mini-Patch ($3.5\text{–}6\text{ cm}$, diagonal axis)** | **Highest Feasibility (Recommended Anchor)** | Hits the biophysical sweet spot: retains $\sim 300\text{–}1,000+\,\mu\text{V}$ QRS and recoverable P/T waves while staying discreet ($<6\text{ cm}$), allowing microcontroller Edge AI to genuinely target **broad arrhythmias + conduction/morphology features** without violating physics. |

### Strategic Recommendation for the University Chair Project
- **Primary Feasibility Path:** Anchor hardware/ML validation on a **compact chest/sub-clavicular mini-patch ($4\text{–}6\text{ cm}$ spacing)** where morphological targets (AFib, PAC/PVC, AV block, QRS width, and T-wave trends) are physically grounded.
- **Secondary Research / Stress-Test Path:** Treat the **Left Upper-Arm Band** (or $2\text{–}3\text{ cm}$ ultra-mini chest patch) as a challenging low-SNR frontier—quantifying via our **dipole simulator** and **Edge AI denoising experiments** exactly *where* P-wave and ST/T diagnosability breaks down as distance $r$ increases and spacing $d$ shrinks.
