# Simulation Metrics Guide & Strap Design Reference

This reference explains every physical, geometric, and clinical transfer metric reported in [desktop_app.py](src/desktop_app.py), [clinical_transfer.py](src/clinical_transfer.py), and exported metadata JSON files (`clean_transfer_base_metadata.json` and `slip_transfer_variants_metadata.json`), along with practical design targets for building a compact wearable chest strap.

---

## 1. Anatomical Coordinate Convention (Verified BodyParts3D LPS)

Every vector, coordinate, and orthogonality readout in this repository uses the verified medical **LPS** coordinate system (not swapped VCG axes):

| Axis Label | Anatomical Meaning | Sign Convention | Clinical 12-Lead Analogue |
| :--- | :--- | :--- | :--- |
| **`X (Left-Right)`** | Lateral torso axis | `+X = Left`, `-X = Right` | Lead `I`, `V5–V6` |
| **`Y (Anterior-Posterior)`** | Chest-to-back depth axis | `-Y = Front/Sternum`, `+Y = Back/Spine` | `V1–V2` (anterior-posterior separation) |
| **`Z (Superior-Inferior)`** | Vertical cranial-caudal axis | `+Z = Head`, `-Z = Feet` | Lead `II`, `aVF` (strong P-waves, inferior wall) |

---

## 2. 3D Orthogonality & Lead Conditioning Metrics

Computed from the mass-weighted ventricular lead-field matrix $\mathbf{L}_{\text{vent}} \in \mathbb{R}^{K \times 3}$ (in $\text{m}^{-1}$) across $K$ active strap channels via compact SVD ($\sigma_1 \ge \sigma_2 \ge \sigma_3 \ge 0$):

### $\kappa_{3D}$ — 3D Condition Number (`kappa_3d`)
$$\kappa_{3D} = \frac{\sigma_1}{\max(\sigma_3, 10^{-12})}$$
- **What it means:** Measures how well your $K$ hardware channels span all three independent dimensions of the cardiac electrical vector.
- **Design targets:**
  - **`< 6.0` (Green):** Well-conditioned 3D spatial coverage. Every axis carries clean non-redundant information, so small MCU classifiers do not need large amplification of weak noisy directions.
  - **`6.0 – 15.0` (Amber):** Mildly anisotropic; usually one vertical/depth direction is weaker. Consider widening vertical pad stagger (`ΔZ`).
  - **`> 15.0` (Red):** Nearly planar or collinear (e.g., a flat 1-line horizontal sub-sternal belt gave $\kappa_{3D} = 83.13$ because all pads share nearly the same `Z`). Strongly avoid for 3D pathology transfer.

### $\kappa_{2D}$ — Planar Condition Number (`kappa_2d`)
$$\kappa_{2D} = \frac{\sigma_1}{\max(\sigma_2, 10^{-12})}$$
- **What it means:** Ratio between the strongest and second-strongest orthogonal directions. Ideal compact straps keep $\kappa_{2D} \lesssim 3.0$.

### Effective Rank (`effective_rank` $\in [1.0, 3.0]$)
Let $p_i = \sigma_i^2 / \sum_{j=1}^{3} \sigma_j^2$:
$$r_{\text{eff}} = \exp\left(-\sum_{i: p_i > 0} p_i \ln p_i\right)$$
- **Interpretation:** `1.0` = 1D line (single effective lead), `2.0` = flat 2D plane, `3.0` = perfectly isotropic 3D VCG triad. Raising a sub-sternal strap's effective rank above `~1.85–2.35` with moderate `Z` stagger + lateral rib curvature noticeably boosts full 12-lead reconstruction.

### Per-Axis Energy Shares (`axis_energy_share`)
$$\text{Share}_a = \frac{\|\mathbf{L}_{\text{vent}}[:, a]\|_2^2}{\sum_{b \in \{X, Y, Z\}} \|\mathbf{L}_{\text{vent}}[:, b]\|_2^2} \times 100\%$$
- **Practical takeaway:** On an anterior-to-left-lateral chest belt, **`X (Left-Right)`** naturally captures large lateral QRS voltage (`~35–75%`), while circumferential wrapping around the left ribcage provides **`Y (Anterior-Posterior)`** (`~15–60%`). Deliberately staggering electrodes across the `~7 cm` vertical belt height gives **`Z (Superior-Inferior)`** `~5–15%+` sensitivity instead of `< 1%` on a flat 1-line strap.

---

## 3. Clinical Bridge & Transfer Quality Metrics

### $R^2$ — Coefficient of Determination (`T_fem_8`, `Probe-FEM R²`, `Dipole R²`, `Strap -> 8`)
$$R^2 = 1 - \frac{\sum_{k,t} (Y_{k,t} - \hat{Y}_{k,t})^2}{\sum_{k,t} (Y_{k,t} - \bar{Y}_k)^2}$$
- **Forward `T_fem_8` (`8/12 clinical leads -> strap`):** How accurately your multi-region Ridge FEM matrix maps real 12-lead datasets (`PTB-XL`, `Chapman`) into your chest strap's virtual channels. Aim for held-out $R^2 \ge 0.90$ across unseen arrhythmias and ischemic locations.
- **`Probe-FEM R²` (Live UI Scorecard):** Evaluates a transfer matrix fitted *purely* on the **30 geometric regional unit dipole probes** (`10 regions × 3 axes`, zero waveform leakage!) against the live displayed beat. Shows out-of-sample near-field spatial alignment immediately while dragging pads.
- **`Dipole R²` (`T_dipole_8`):** Pure far-field single-dipole transfer matrix. On chest straps close to the sternum/apex, near-field proximity creates higher local spatial weighting than limb leads see—so **`T_fem_8` / `Probe-FEM R²` outperforming `Dipole R²`** proves the volumetric FEM captures genuine near-field precordial geometry.
- **Inverse `Strap -> 8` (`T_strap_to_8`):** How faithfully your compact wearable channels alone can reconstruct all 8 independent clinical leads (`I, II, V1–V6`). Unlike forward $R^2$ (which can still look high on a 2-channel planar strap because 12-lead has more information), **inverse $R^2$ directly exposes missing spatial axes** (e.g., increasing from `0.815` on flat Layout A to `0.894` on staggered Layout B).

### $\text{NRMSE}$ — Normalized Root-Mean-Square Error
$$\text{NRMSE} = \frac{\|\mathbf{Y}_{\text{true}} - \hat{\mathbf{Y}}\|_F}{\|\mathbf{Y}_{\text{true}}\|_F}$$
- **Target:** `< 0.20` on held-out forward projection `T_fem_8` indicates tight waveform morphology matching (`ST`, `P`, `QRS`, and `T` wave shapes).

### Clinical Lead Correlations (`clinical_lead_corr`)
- Pearson $r \in [-1, +1]$ between each strap channel and each standard 12-lead waveform (`I..V6`). Helps verify intuitively which anatomical view each strap channel behaves like (e.g., `r = +0.92` vs `aVF` or `r = +0.99` vs `V5/V6`).

---

## 4. Regional Cardiac Localization Heatmaps (`10 HeartWall Regions`)

Across the 10 partitioned cardiac compartments (`RA`, `LA`, `Septum`, `RVOT`, `RV_FreeWall`, `LV_Apex`, `LV_Anterior`, `LV_Lateral`, `LV_Inferior`, `LV_Posterior`):

- **Geometric Proximity Sensitivity ($S_{\text{geo}}$ %):**
  Computed directly from mass-weighted RMS lead-field magnitude inside each compartment:
  $$L_{k, m}^{\text{rms}} = \sqrt{\frac{\sum_{e \in m} V_e \sigma_i s_m \|\mathbf{L}_k(e)\|_2^2}{\sum_{e \in m} V_e \sigma_i s_m}}, \qquad S_{\text{geo}}(k, m) = \frac{L_{k, m}^{\text{rms}}}{\sum_j L_{k, j}^{\text{rms}}} \times 100\%$$
  Measures *where the channel looks anatomically* (closer cardiac walls light up regardless of beat rhythm).
- **Dynamic Beat Energy Attribution ($A_{\text{energy}}$ %):**
  Computed from actual simulated beat RMS contributions $V_{k, m}(t) = (\mathbf{W}_{k, m} \mathbf{U}(t))$:
  $$A_{\text{energy}}(k, m) = \frac{\text{RMS}_t(V_{k, m})}{\sum_j \text{RMS}_t(V_{k, j})} \times 100\%$$
  Combines proximity with regional myocardial mass (`0.35x` RV wall calibration) and pathology activity (highlighting e.g. ventricular regions during QRS/PVCs or atrial regions during P-waves).

---

## 5. Robustness, Noise & Calibration Controls

- **Slip Stability (`corr_vs_clean`, `nrmse_vs_clean`, `matrix_rel_diff`):** Evaluates small $\pm 0.5\text{–}1.0\text{ cm}$ belt shifts onto neighboring outer skin nodes (no 3D remeshing) exported **strictly separately** (`slip_transfer_variants.*`) from the clean transfer base (`clean_transfer_base.*`). Keeping `corr_vs_clean > 0.98` and `heldout_R2 > 0.90` indicates mechanical robustness against normal belt sliding during breathing/motion.
- **`ischemia_severity` Scalar (`0.00 – 1.50`):** Default `1.00` yields maximal acute STEMI ST deviations (`~0.8–1.0 mV`); dialing to `0.25` produces subtle clinical `~0.2 mV` NSTEMI / early ST shifts for threshold stress-testing.
- **MIT-BIH `nstdb` SNR (dB):** Re-sampled and zero-mean blended `bw` (baseline wander), `ma` (muscle artifact), and `em` (electrode motion) tracks calibrated via exact root-mean-square SNR:
  $$\text{Noise RMS} = \frac{\text{Signal RMS}}{10^{\text{SNR}_{\text{dB}} / 20}}$$
  Set **Clean Mode (Noise OFF)** to inspect exact clean volume-conduction waveforms before exporting `clean_transfer_base.*` for Edge-AI training.
