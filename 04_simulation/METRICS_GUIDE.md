# Simulation Metrics Guide & Strap Design Reference

This guide defines every geometric, regional, and transfer metric shown in [desktop_app.py](src/desktop_app.py), [clinical_transfer.py](src/clinical_transfer.py), and exported metadata JSON files (`clean_transfer_base_metadata.json`, `slip_transfer_variants_metadata.json`). For how the underlying P1-FEM volume conductor and transfer matrices are constructed, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md). For external real-human benchmarks, see [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

---

## 1. Anatomical Coordinate Convention (Verified BodyParts3D LPS)

Every vector, coordinate, and orthogonality metric uses the verified medical **LPS** (Left–Posterior–Superior) coordinate frame of `Torso with organs.msh`, not swapped vectorcardiogram (`VCG`) axes:

| Axis Label | Anatomical Meaning | Sign Convention | Closest Clinical 12-Lead View |
| :--- | :--- | :--- | :--- |
| **`X (Left-Right)`** | Lateral torso axis | `+X = Left`, `-X = Right` | Lead `I`, `V5–V6` |
| **`Y (Anterior-Posterior)`** | Chest-to-back depth axis | `-Y = Front/Sternum`, `+Y = Back/Spine` | `V1–V2` (front-to-back separation) |
| **`Z (Superior-Inferior)`** | Vertical head-to-foot axis | `+Z = Head`, `-Z = Feet` | Lead `II`, `aVF` (P-waves, inferior wall) |

---

## 2. 3D Orthogonality & Lead Conditioning Metrics

Each strap channel $k$ has a mass-weighted mean ventricular lead vector $\mathbf{L}_{\text{vent}}[k] \in \mathbb{R}^3$ (in $\text{m}^{-1}$). Stacking all $K$ active channels gives $\mathbf{L}_{\text{vent}} \in \mathbb{R}^{K \times 3}$ with singular values $\sigma_1 \ge \sigma_2 \ge \sigma_3 \ge 0$. These metrics quantify whether the strap observes all three cardiac axes cleanly without amplifying noise along a weak direction.

### $\kappa_{3D}$ — 3D Condition Number (`kappa_3d`)
$$\kappa_{3D} = \frac{\sigma_1}{\max(\sigma_3, 10^{-12})}$$
- **Intuition:** Ratio between the strap's strongest electrical axis and its weakest 3D axis.
- **Design targets:**
  - **`< 6.0` (Green):** Balanced 3D spatial coverage; small MCU classifiers do not need large gains to recover weak directions.
  - **`6.0 – 15.0` (Amber):** Moderately anisotropic; typically the vertical (`Z`) or depth (`Y`) axis is weak. Increasing vertical pad stagger (`ΔZ`) usually lowers $\kappa_{3D}$.
  - **`> 15.0` (Red):** Nearly planar or collinear (for example, a flat horizontal belt gave $\kappa_{3D} = 83.13$ and a 6 cm 3-pad strip gave `4.91e+13`). Poor for 3D pathology reconstruction.

### $\kappa_{2D}$ — Planar Condition Number (`kappa_2d`)
$$\kappa_{2D} = \frac{\sigma_1}{\max(\sigma_2, 10^{-12})}$$
- **Intuition:** Ratio between the first and second orthogonal directions. Compact multi-channel straps generally target $\kappa_{2D} \lesssim 3.0$.

### Effective Rank (`effective_rank` $\in [1.0, 3.0]$)
Using normalized singular-value energy shares $p_i = \sigma_i^2 / \sum_{j=1}^{3} \sigma_j^2$:
$$r_{\text{eff}} = \exp\left(-\sum_{i: p_i > 0} p_i \ln p_i\right)$$
- **Intuition:** Continuous count of independent cardiac axes captured (`1.0` = 1D line, `2.0` = flat 2D plane, `3.0` = isotropic 3D triad). Combining vertical `Z` stagger with lateral ribcage wrap pushes $r_{\text{eff}}$ into `~1.85–2.15`, which correlates strongly with real-human 12-lead reconstruction (`VALIDATION_REPORT.md`, Test 4.4).

### Per-Axis Energy Shares (`axis_energy_share`)
$$\text{Share}_a = \frac{\|\mathbf{L}_{\text{vent}}[:, a]\|_2^2}{\sum_{b \in \{X, Y, Z\}} \|\mathbf{L}_{\text{vent}}[:, b]\|_2^2} \times 100\%$$
- **Intuition:** Shows which anatomical directions dominate total lead sensitivity. Anterior-to-left-lateral straps naturally get most energy from **`X`** (`~35–75%`) and ribcage-wrap **`Y`** (`~15–60%`). Vertical electrode stagger across a `~7 cm` belt height raises **`Z`** from `< 1%` on a flat horizontal line to `~5–15%+`.

---

## 3. Clinical Bridge & Transfer Quality Metrics

All $R^2$ and `NRMSE` metrics compare true simulated (or measured) strap channels $\mathbf{Y}_{\text{true}}$ against linearly predicted channels $\hat{\mathbf{Y}} = \mathbf{T}\mathbf{X}$:

$$R^2 = 1 - \frac{\sum_{k,t} (Y_{k,t} - \hat{Y}_{k,t})^2}{\sum_{k,t} (Y_{k,t} - \bar{Y}_k)^2}, \qquad \text{NRMSE} = \frac{\|\mathbf{Y}_{\text{true}} - \hat{\mathbf{Y}}\|_F}{\|\mathbf{Y}_{\text{true}}\|_F}$$

### Crucial Distinction: Live UI `Probe-FEM R²` vs. Export Held-Out `T_FEM,8` $R^2$

These two numbers measure different matrices on different test sets and should not be conflated:

| Metric | Matrix Evaluated | How It Is Fitted on BodyParts3D | Evaluation Set | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`Probe-FEM R²`** *(Live Desktop UI & Export)* | **`T_probes,8`** (`T_probes_ui_8` in `desktop_session.py` & `clinical_transfer.py`) | Zero-intercept Ridge fitted **purely on the 30 geometric regional unit dipole probes** (`10 regions × 3 LPS axes`, fixed $\alpha = 10^{-2}$, **zero synthetic waveforms**; `T_probes_loro_8` also exported). | Evaluated live on the displayed beat and on the 5 held-out pathologies at export (`heldout_probes_ui_r2`), and packaged in `clean_transfer_base.*` / `slip_transfer_variants.*`. | Fast interactive gauge while dragging electrodes + primary bias-free transfer matrix for Phase 2 `PTB-XL` ML validation. |
| **Held-Out `T_FEM,8` $R^2$** *(Step 3 / Export)* | **`T_FEM,8`** (`clinical_transfer.py`) | Zero-intercept Ridge fitted jointly on **30 regional unit dipole probes + 8 synthetic training beats** (`LOO-CV` selects $\alpha$). | Evaluated on **5 strictly held-out synthetic pathologies** (`ischemia_posterior`, `pvc_lv_inferior`, `long_qt`, `afib`, `ischemia_anterior@0.25`). | Export-time within-anatomy generalization check (target $R^2 \ge 0.90$, `NRMSE < 0.20`). |

*External transfer note:* As shown in the ablation in [HOW_IT_WORKS.md](HOW_IT_WORKS.md) and [VALIDATION_REPORT.md](VALIDATION_REPORT.md), geometry-only `T_probes,8` ($\alpha = 10^{-2}$) generalizes slightly better to unseen real human patients (Bratislava) than `T_FEM,8` because it avoids synthetic-beat source-covariance bias.

### Other Transfer Metrics
- **`Dipole R²` (`T_dipole,8`):** Far-field single-dipole transfer matrix ($\mathbf{L}_{\text{strap,vent}}\mathbf{L}_{8,\text{vent}}^{+}$). `Probe-FEM R²` or `T_FEM,8` outperforming `Dipole R²` indicates that the volumetric FEM captures genuine near-field precordial geometry beyond a single equivalent heart dipole.
- **Inverse `Strap -> 8` $R^2$ (`T_strap->8`):** How accurately the $K$ strap channels alone reconstruct all 8 independent clinical leads (`I, II, V1–V6`). Forward $R^2$ can still look high on a collinear 2-channel strap because the 8 clinical leads contain more information than the strap; **inverse $R^2$ exposes missing 3D axes directly** (e.g., rising from `0.815` on flat `Layout A` to `0.894` on staggered `Layout B`, and from `0.057` to `0.851` across the 8-layout real-human sweep).
- **External Validation Variants (`VALIDATION_REPORT.md`):** On external real patients, we additionally distinguish **pooled $r$** vs. **unweighted per-channel $r$** (so low-amplitude channel misses cannot hide behind high-variance channels) and **$R^2_{\text{raw}}$** (uncalibrated mV) vs. **$R^2_{\text{gain}}$** (one shared positive scalar $g_p > 0$ per patient separating geometry accuracy from inter-individual chest-wall attenuation).

### Best Clinical Lead Matches (`top_clinical_leads` / `clinical_lead_corr`)
- Computes post-hoc Pearson correlation $r \in [-1, +1]$ between each strap channel and each standard 12-lead waveform (`I..V6`) on the active beat (or training bank).
- **Diagnostic readability only:** This readout tells you intuitively which familiar clinical lead a custom strap channel most resembles (e.g., `E4 - E1` resembles `V5/V6`). **It is never used as a fitting constraint, optimization target, or regularization input for `T_FEM,8` or `T_probes,8`.**

---

## 4. Regional Cardiac Localization Heatmaps (`10 HeartWall Regions`)

Across the 10 partitioned cardiac compartments (`RA`, `LA`, `Septum`, `RVOT`, `RV_FreeWall`, `LV_Apex`, `LV_Anterior`, `LV_Lateral`, `LV_Inferior`, `LV_Posterior`), the studio reports two complementary heatmaps that answer different questions:

### Geometric Proximity Sensitivity ($S_{\text{geo}}$ %) — *"Where does the channel look?"*
Computed purely from the mass-weighted RMS lead-field magnitude inside each cardiac wall $m$ (independent of heart rhythm, action-potential amplitude, or pathology):

$$L_{k, m}^{\text{rms}} = \sqrt{\frac{\sum_{e \in m} V_e \sigma_i s_m \|\mathbf{L}_k(e)\|_2^2}{\sum_{e \in m} V_e \sigma_i s_m}}, \qquad S_{\text{geo}}(k, m) = \frac{L_{k, m}^{\text{rms}}}{\sum_j L_{k, j}^{\text{rms}}} \times 100\%$$

Because the denominator inside $L_{k,m}^{\text{rms}}$ normalizes out regional volume and coupling scale $s_m$, $S_{\text{geo}}$ purely reflects **anatomical proximity and thoracic current focusing**—anterior structures close to the sternum (`RVOT`, `RV_FreeWall`, `LV_Anterior`) naturally appear bright even if their electrical mass is modest.

### Dynamic Beat Energy Attribution ($A_{\text{energy}}$ %) — *"Which wall actually generates this beat's voltage?"*
Computed from the actual RMS waveform contribution $V_{k, m}(t) = (\mathbf{W}_{k, m} \mathbf{U}(t))$ of each compartment during the displayed beat:

$$A_{\text{energy}}(k, m) = \frac{\text{RMS}_t(V_{k, m})}{\sum_j \text{RMS}_t(V_{k, j})} \times 100\%$$

> [!NOTE]
> **Why Normal Atria (`RA`, `LA`) and Right Ventricle (`RVOT`, `RV_FreeWall`) Look Small in $A_{\text{energy}}$:**
> - **Atria (`RA`, `LA`):** In a full 1 s sinus beat, atrial transmembrane depolarization has half the voltage swing of ventricular tissue (`50 mV`, `-85 -> -35 mV` vs. `100 mV`, `-85 -> +15 mV`), smaller myocardial volume, and shorter active duration (the P-wave vs. QRS + T-wave), so normal atrial energy is naturally a small fraction of whole-beat RMS.
> - **Right Ventricle (`RVOT`, `RV_FreeWall`):** BodyParts3D inflates the thin `~3–4 mm` RV wall for tetrahedral mesh stability; the simulator applies a `0.35×` intracellular coupling scale (`s_m = 0.35`) to `RVOT` and `RV_FreeWall` to restore the physiological `~3:1` left-to-right ventricular myocardial mass dominance. Consequently, normal sinus `A_energy` is dominated by LV walls and septum even when anterior pads show high `S_geo` over the RV—while an RV ectopic beat (`pvc_rv`) or `RBBB` shifts `A_energy` noticeably back toward RV compartments.

---

## 5. Robustness, Noise & Calibration Controls

- **Slip Stability (`corr_vs_clean`, `nrmse_vs_clean`, `matrix_rel_diff`):** Evaluates small $\pm 0.5\text{–}1.0\text{ cm}$ belt shifts onto neighboring outer skin nodes (no 3D remeshing), exported **strictly separately** (`slip_transfer_variants.*`) from the clean transfer base (`clean_transfer_base.*`). Keeping `corr_vs_clean > 0.98` and `heldout_R2 > 0.90` indicates mechanical robustness against small belt shifts during normal breathing and movement.
- **`ischemia_severity` Scalar (`0.00 – 1.50`):** Default `1.00` produces maximal acute STEMI ST shifts (`~0.8–1.0 mV`); `0.25` produces subtle `~0.2 mV` clinical ST deviations for threshold stress-testing.
- **MIT-BIH `nstdb` SNR (dB):** Resampled, zero-mean blended `bw` (baseline wander), `ma` (muscle artifact), and `em` (electrode motion) recordings scaled to exact root-mean-square SNR:
  $$\text{Noise RMS} = \frac{\text{Signal RMS}}{10^{\text{SNR}_{\text{dB}} / 20}}$$
  Keep **Clean Mode (Noise OFF)** enabled when inspecting clean volume-conduction waveforms or generating `clean_transfer_base.*` exports.
