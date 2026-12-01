# Optimal Sub-Pectoral Chest-Strap Layout Study (`Z = 114.0 cm`, `W = 6.0 cm`)

*Generated from automated optimization and external validation on GCE (`ecg-sim-vm`, `n2-standard-8`) using the 6.8M-tet `BodyParts3D` P1-FEM volume conductor (`rtol = 1e-9`), `Bratislava 2026` (13 real humans), `KIT-20-PVC` (8 fine-FEM pacing sites + 39 clinical runs), `±1.0 cm` strap-slip perturbations, and MIT-BIH `nstdb` noise.*

Full machine-readable results: [`optimization_results.json`](optimization_results.json)  
Runner script: [`../../scripts/optimize_strap_layout.py`](../../scripts/optimize_strap_layout.py)

---

## 1. Brief Executive Overview (TL;DR)

Before running clinical-to-strap transfer-matrix benchmarks (the Transfer Problem), we needed to find which electrode placements and referencing topologies maximize 3D cardiac observability inside the confirmed ergonomic hardware envelope:
- **Height & width:** `Z = 114.0 ± 3.0 cm` (`[111.0, 117.0] cm`, below the pectoral muscles).
- **Sternum / pectus excavatum clearance:** **`|X| >= 3.5 cm`** (`7.0 cm` central sternal bridge kept free of electrodes).
- **No back pads:** **`Y <= -9.5 cm`** (anterior chest and symmetric right & left flanks up to the mid-axillary line).
- **Minimum pad spacing:** **`>= 3.5 cm`** center-to-center (no sweat/gel bridging).

### Top Takeaways
1. **The old baseline violated sternum clearance and left ~10–25% of performance on the table.** In the previous 4-pad preset (`baseline_subpec4_*`), `E2` sat at `X = -1.28 cm` inside the sternal valley, yielding $\kappa_{3D} = 6.91$, weakest-wall `S_geo = 6.0%`, `Bratislava LOPO Inv R² = 0.673`, and `KIT LOSO Inv R² = 0.589`.
2. **Going from 4 pads to 5 pads yields the biggest jump—going to 6 pads gives smaller diminishing returns.** Adding a 5th pad boosts `BodyParts3D` held-out `Inv R²` from `0.905 -> 0.956`, `KIT` 8-site LOSO `Inv R²` from `0.750 -> 0.822` (up to `0.885` for `5pad_shared_ref_max_inv_r2`), and uncalibrated `±1 cm` slip `Inv R²` from `0.866 -> 0.938`. Moving to 6 pads nudges `Inv R²` slightly (`0.956 -> 0.963`) and weakest-wall `S_geo` (`8.6% -> 9.2%`), while `6pad_shared_ref` becomes much more sensitive to common-reference contact noise.
3. **Referencing topology matters as much as pad position:**
   - **Full-rank spanning trees (`bipolar_tree`)** and **`shared_ref` / `avg_ref`** consistently capture all 3 cardiac axes ($\kappa_{3D} \approx 1.32–2.79$, well below the `< 6.0` green target).
   - **Disjoint pairs (`bipolar_disjoint`) lose degrees of freedom and underperform:** with 4 pads, 2 disjoint pairs are strictly rank-2 planar ($\kappa_{3D} = 5.65\times 10^{13}$); with 6 pads, 3 disjoint pairs collapse on unseen `KIT` pacing origins (`LOSO Inv R² = -0.105`).
4. **Top Recommended Hardware Candidates (ready for manual 3D inspection in [`desktop_app.py`](../../src/desktop_app.py)):**
   - **Best Overall Winner (Recommended #1): `5pad_bipolar_tree_balanced` (5 pads, 4 differential channels)**  
     `Sim Inv R² = 0.9559` | $\kappa_{3D} = 1.46$ | `Z-share = 24.0%` | `S_geo min = 8.6%` (`LV_Posterior`) | **`Bratislava LOPO = 0.7982` (`Q25 lead r = 0.911`)** | **`KIT LOSO = 0.8223`** | **Uncalibrated `±1 cm` slip `Inv R² = 0.9379`** | **`12 dB` per-pad noise `Inv R² = 0.8592`** (best real-world resilience overall).
   - **Best Front-Compact 5-Pad Option: `5pad_bipolar_tree_compact_anterior` (pads stay inside `Y <= -15.19 cm`)**  
     Avoids the furthest mid-axillary flanks while achieving the **highest Bratislava 13-patient `LOPO Inv R² = 0.8196` (`Q25 lead r = 0.909`)**, `Sim Inv R² = 0.9409`, $\kappa_{3D} = 1.62$, `KIT LOSO = 0.7954`, at the cost of a slightly lower posterior `S_geo` floor (`7.0%`).
   - **Best Minimum-Hardware 4-Pad Option: `4pad_bipolar_tree_balanced` (or `4pad_shared_ref_balanced` for single-chip `E_ref` wiring)**  
     Both stay well in the green ($\kappa_{3D} = 2.40$ / $1.59$), lift `Sim Inv R²` to `0.905` / `0.904`, `Bratislava LOPO` to `0.781` / `0.769`, and `12 dB` channel noise to `0.852` / `0.842`.
   - **Best Maximum-Coverage 6-Pad Option: `6pad_bipolar_tree_balanced` (5 differential channels)**  
     Highest `Sim Inv R² = 0.9627`, highest worst ventricular wall `S_geo = 9.2%`, highest `pvc_rv` RV sensitivity (`23.7%`), and highest `12 dB` per-channel noise `Inv R² = 0.9040`.

---

## 2. How Each Test Works & What the Results Mean

### 2.1 Allowed-Zone Belt Cache & Candidate Grid
To optimize without approximation bias, [`precache_belt.py`](../../scripts/precache_belt.py) first filtered all outer skin nodes of the 6.8M-tet `BodyParts3D` mesh inside `Z ∈ [111.0, 117.0] cm`, `Y <= -9.5 cm` (back excluded), and `|X| >= 3.5 cm` (pectus excavatum sternum clearance) at `1.5 cm` minimum node spacing. That produced **87 evenly distributed skin nodes** (`43` right-chest/flank, `44` left-chest/flank), all pre-solved via Helmholtz reciprocity at `rtol = 1e-9` on GCE (alongside `106` `±1 cm` slip-shifted skin nodes, expanding `skin_electrode_cache.npz` to `280` high-accuracy nodes locally).

### 2.2 Combinatorial Optimization Across 11 `(Pad Count × Referencing)` Cells
For pad counts **4, 5, and 6**, we tested four hardware wiring / referencing topologies:
- **`shared_ref` ($K = p - 1$ channels):** Like an ADS1294/ADS1298 front end sharing one common reference electrode $E_{\text{ref}}$. The optimizer checks **every** choice of which pad acts as $E_{\text{ref}}$.
- **`bipolar_tree` ($K = p - 1$ channels):** Independent differential pairs forming a spanning tree (every pad connected once, no redundant loops—e.g. all 16 Cayley trees for 4 pads, all 125 for 5 pads, and 28 seeded + edge-swapped trees for 6 pads). Mathematically spans the same potential subspace as `shared_ref`, **without** all channels inheriting common-mode noise from a single noisy $E_{\text{ref}}$ pad!
- **`bipolar_disjoint` ($K = \lfloor p/2 \rfloor$ channels):** Non-overlapping isolated pairs (`2` pairs on 4 pads, `3` pairs on 6 pads). Easy conceptually, *bad mathematically* because it discards $p - 1 - \lfloor p/2 \rfloor$ cross-pair voltage differences (making 4 pads strictly rank-2 planar!).
- **`avg_ref` ($K = p$ channels, rank $p - 1$):** Wilson-style common-average reference (`V_i - mean(V)`).

Each `(p, ref_mode)` cell started from `2,000` valid seeds (`>= 3.5 cm` spacing), refined the top `40` diverse seeds via single-pad coordinate exchange + 2-pad escape kicks using **exact Gram-matrix linear & bilinear operators** (checked against full `HeartLeadOperator` with max error `1.982e-10 m^-1`) across 5 objective profiles (`balanced`, `max_inv_r2`, `min_kappa_3d`, `max_regional_sgeo`, `compact_anterior`).

### 2.3 Key Metrics Explained Simply
- **Inverse 8-Lead $R^2$ (`Inv R²` via $T_{\text{strap}\to 8}$):** How accurately the strap channels alone reconstruct all 8 independent standard clinical leads (`{I, II, V1–V6}`). Crucially paired with **`min_lead_r`** (the worst reconstructed clinical lead) so Lead `I` or `V1` cannot fail silently behind a high overall average.
- **$\kappa_{3D}$, `effective_rank`, & `Z-share`:** Measures whether the strap actually sees all three cardiac axes (`X` Left–Right, `Y` Anterior–Posterior, `Z` Superior–Inferior). Because a `6.0 cm` belt is vertically narrow, placing pads near both `Z = 111 cm` and `Z = 117 cm` along opposite chest curvature raises `Z-share` from `~7–10%` (old baseline) to **`16–26%`**, pushing `effective_rank` from `1.43` up to `2.37–2.93` and keeping $\kappa_{3D}$ well inside `< 6.0` (green target).
- **`S_geo` (%) — Geometric Proximity Sensitivity:** Answers *"where does each channel physically look?"* across 10 cardiac walls (`RA, LA, Septum, RVOT, RV_FreeWall, LV_Apex, LV_Anterior, LV_Lateral, LV_Inferior, LV_Posterior`). We score both the **worst ventricular wall peak coverage (`S_geo min`)** (to guarantee no posterior/inferior blind spot after removing back pads and sternal pads) and **inter-channel `S_geo` diversity** (different channels seeing distinct walls).
- **`A_energy` (%) — Dynamic Beat Energy Attribution:** Answers *"which wall generates what % of a beat's signal voltage?"* Checked across normal sinus, the isolated **P-wave window** (`75–190 ms`, alongside absolute **P-wave peak-to-peak mV**), **`pvc_rv`** (RV sensitivity), **`ischemia_inferior`**, and **`ischemia_posterior`**.
- **External Real-Human & Fine-FEM Cross-Checks:**
  - **`Bratislava 2026` (13 real humans):** Patient-disjoint Leave-One-Patient-Out (`LOPO`) 8-lead reconstruction (`mean R²` + `Q25` per-lead $r$) and zero-shot `BodyParts3D` forward transfer. Tests cross-patient torso/heart variability.
  - **`KIT-20-PVC` Simulation (8 inhomogeneous fine-FEM pacing sites, 163 torso electrodes):** Leave-One-Site-Out (`LOSO`) 8-lead reconstruction (`mean` and `min_site R²`). Harsh test of focal ectopic generalization.
  - **`KIT-20-PVC` Clinical Subject 20 (39 pacing/PVC runs, 63-electrode anterior chest patch):** Note that lateral flank pads near `Y ≈ -10 cm` lie `90–136 mm` away from the anterior-only 63-electrode clinical patch; we report `max_pad_patch_dist_mm` transparently wherever patch extrapolation occurs.
- **`±1.0 cm` Strap-Slip & MIT-BIH `nstdb` Noise Tests:** Quantifies how badly clean `T_strap->8` degrades when the wearer puts the belt on `1 cm` too high/low/rotated (uncalibrated slipped `Inv R²`) or when real baseline wander, EMG, and electrode-motion noise (`bw + ma + em` at `24, 18, 12, 6 dB`) hit **either** output channels **or** individual skin pads *before* hardware referencing (`per_pad_snr`, exposing `E_ref` shared-noise amplification!).

---

## 3. Visual Summaries

![Allowed Zone and Winning Layouts](fig1_allowed_zone_and_top_layouts.png)
*Figure 1: Sub-pectoral placement envelope (`Z = 114 ± 3 cm`, red `|X| < 3.5 cm` pectus clearance, gray `Y > -9.5 cm` back exclusion) across the 87 allowed grid nodes and the full-rank 4-, 5-, and 6-pad `bipolar_tree` winners. The old sub-pectoral baseline (`E2` inside the red sternum strip) is shown as hollow red diamonds.*

![Pad Count and Referencing Pareto Trade-offs](fig2_pareto_padcount_and_referencing.png)
*Figure 2: All 11 `(pad count × referencing)` balanced winners vs. the two old baselines on 8-lead `Inv R²` (BodyParts3D & Bratislava LOPO), $\kappa_{3D}$ conditioning (showing `4P bipolar_disjoint` clipped as `2D only rank 2`), regional `S_geo` coverage, and the Pareto frontier.*

![Regional HeartWall S_geo and A_energy Heatmaps](fig3_sgeo_aenergy_heatmaps.png)
*Figure 3: Top row: Geometric `S_geo` (%) sensitivity across the 10 cardiac walls—worst ventricular wall rises from `6.0%` (old baseline) to `8.4%` (4P), `8.6%` (5P), and `9.2%` (6P). Bottom row: Normal beat `A_energy` (%) showing how differential trees specialize channels (`E4-E3` / `E5-E4` targeting LV Inferior/Posterior walls while `E2-E1` captures `RV_FreeWall` & stronger `0.090 mV` P-waves).*

![Per-Lead Reconstruction, Slip Stability, and Noise Curves](fig4_per_lead_and_robustness.png)
*Figure 4: Left: Per-lead median $r$ across the 13 Bratislava patients (`5P bipolar_tree` lifts Lead `I` from `0.758` to `0.866` and `V1–V4` into `0.92–0.99`). Center: Uncalibrated `±1 cm` slip `Inv R²` jumps from `0.795` (old baseline) to `0.938–0.940` on 5–6 pads. Right: `MIT-BIH nstdb` noise immunity (`0.895–0.904` at `12 dB` vs. `0.708` on old baseline).*

---

## 4. Detailed Technical Report

### 4.1 Master Comparison: All 11 Balanced Cell Winners vs. Key Specialists & Baselines

| Layout ID | Pads / Ch | Sim `Inv R²` | $\kappa_{3D}$ | Eff. Rank | `Z` Share | Min Ch RMS (mV) | `S_geo` Vent Min (Wall) | `S_geo` Atrial Max | `S_geo` Cos Dist | Brat LOPO `Inv R²` (`Q25 r`) | `KIT` Sim LOSO `R²` (`min_site`) | Slip `corr` / `uncal R²` | `nstdb 12dB` Ch / Pad `Inv R²` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5pad_bipolar_tree_balanced`** ⭐ | **5 / 4** | **0.9559** | **1.46** | **2.82** | **24.0%** | **0.102** | **8.6%** (`LV_Post`) | **23.2%** | **0.101** | **0.7982 (`0.911`)** | **0.8223** (`0.615`) | **0.996 / 0.938** | **0.895 / 0.859** |
| **`5pad_bipolar_tree_compact_anterior`** | 5 / 4 | 0.9409 | 1.62 | — | 21.3% | 0.107 | 7.0% (`LV_Post`) | — | — | **0.8196 (`0.909`)** | 0.7954 (`0.524`) | *(spec.)* | 0.873 / 0.761 |
| **`5pad_shared_ref_balanced`** | 5 / 4 | 0.9237 | 1.39 | 2.89 | 25.8% | 0.149 | 9.0% (`LV_Post`) | 16.6% | 0.050 | 0.7538 (`0.904`) | 0.8176 (`0.531`) | 0.997 / 0.910 | 0.857 / 0.842 |
| **`5pad_shared_ref_max_inv_r2`** | 5 / 4 | 0.9551 | 1.86 | — | 31.1% | 0.153 | 7.9% (`LV_Post`) | — | — | 0.7895 (`0.832`) | **0.8853** (`0.746`) | *(spec.)* | 0.866 / **0.864** |
| **`5pad_avg_ref_balanced`** | 5 / 5(4) | 0.9254 | 2.32 | 2.54 | 15.5% | 0.078 | 8.4% (`LV_Post`) | 17.8% | 0.041 | 0.7720 (`0.867`) | 0.8066 (`0.455`) | 0.996 / 0.911 | 0.856 / 0.857 |
| **`6pad_bipolar_tree_balanced`** ⭐ | **6 / 5** | **0.9627** | **1.68** | **2.77** | **19.6%** | 0.080 | **9.2%** (`LV_Post`) | **23.2%** | **0.102** | 0.7651 (`0.885`) | 0.7877 (`0.539`) | **0.994 / 0.940** | **0.904** / 0.774 |
| **`6pad_shared_ref_balanced`** | 6 / 5 | 0.9495 | 1.32 | 2.93 | 26.3% | 0.103 | 9.0% (`LV_Post`) | 16.6% | 0.043 | 0.7457 (`0.904`) | **0.8658** (`0.659`) | 0.997 / 0.906 | 0.508 / **0.071** ⚠️ |
| **`6pad_shared_ref_max_regional_sgeo`** | 6 / 5 | 0.9570 | 5.50 | — | 8.2% | 0.025 | 8.8% (`LV_Post`) | — | — | **0.8024** (`0.893`) | 0.8036 (`0.588`) | *(spec.)* | 0.814 / 0.715 |
| **`6pad_avg_ref_balanced`** | 6 / 6(5) | 0.9613 | 2.65 | 2.42 | 12.7% | 0.081 | 8.8% (`LV_Post`) | 18.4% | 0.031 | 0.7811 (`0.910`) | 0.8255 (`0.637`) | 0.995 / 0.935 | 0.858 / 0.830 |
| **`6pad_bipolar_disjoint_balanced`** | 6 / 3 | 0.8896 | 1.24 | 2.95 | 32.0% | 0.079 | 8.8% (`LV_Post`) | 23.0% | 0.146 | 0.7486 (`0.802`) | **-0.1048** (`-1.237`) ❌ | 0.990 / 0.822 | 0.834 / 0.564 |
| **`4pad_bipolar_tree_balanced`** ⭐ | **4 / 3** | **0.9048** | 2.40 | 2.37 | 16.1% | 0.131 | 8.4% (`LV_Post`) | **22.0%** | **0.145** | **0.7812** (`0.860`) | **0.7495** (`0.556`) | 0.996 / 0.866 | 0.852 / 0.806 |
| **`4pad_shared_ref_balanced`** | 4 / 3 | 0.9037 | **1.59** | **2.81** | **24.4%** | **0.155** | **8.5%** (`LV_Ant`) | 16.3% | 0.055 | 0.7691 (`0.865`) | 0.7049 (`0.277`) | **0.997 / 0.885** | 0.842 / **0.847** |
| **`4pad_avg_ref_balanced`** | 4 / 4(3) | 0.9066 | 2.79 | 2.42 | 12.6% | 0.080 | 8.4% (`LV_Post`) | 17.4% | 0.051 | 0.7688 (`0.886`) | 0.7065 (`0.268`) | 0.997 / 0.887 | 0.853 / 0.840 |
| **`4pad_bipolar_disjoint_balanced`** | 4 / 2 | 0.7829 | 5.6e13 ❌ | 1.53 | 12.0% | 0.114 | 8.1% (`LV_Post`) | 20.2% | 0.149 | 0.7343 (`0.809`) | 0.7045 (`0.194`) | 0.997 / 0.748 | 0.723 / 0.661 |
| `baseline_subpec4_shared_ref` *(legacy, ❌ sternum)* | 4 / 3 | 0.8267 | 6.91 | 1.43 | 10.3% | 0.091 | 6.0% (`LV_Post`) | 15.6% | 0.021 | 0.6727 (`0.809`) | 0.5887 (`-0.212`) | 0.991 / 0.795 | 0.708 / 0.719 |
| `baseline_subpec4_bipolar` *(legacy, ❌ sternum)* | 4 / 3 | 0.8215 | 3.10 | 2.34 | 7.2% | 0.091 | 5.9% (`LV_Post`) | 15.6% | 0.025 | 0.6748 (`0.783`) | 0.5864 (`-0.211`) | 0.988 / 0.794 | 0.776 / 0.710 |

> **Why `6pad_shared_ref_balanced` failed pre-ref `12 dB` pad noise (`0.071`) despite high clean `Sim` & `KIT` scores:** With 5 channels all referencing the single `E4` pad, all 5 channels share common-mode `E4` noise (`+0.5` cross-channel correlation) while the clean LOO-CV Ridge fit selects smaller regularization because 5 clean channels over-fit slightly. By contrast, **`5pad_bipolar_tree_balanced` (`0.8592`)** and **`5pad_shared_ref_max_inv_r2` (`0.8635`)** stay > `0.85` at `12 dB` pad noise.

---

### 4.2 Regional Cardiac Sensitivity (`S_geo` & Pathology `A_energy`) Breakdown

Maximum single-channel peak geometric sensitivity `S_geo (%)` per ventricular compartment, plus dynamic pathology-targeted `A_energy (%)`:

| Layout ID | Septum | RVOT | RV FreeWall | LV Apex | LV Anterior | LV Lateral | LV Inferior | LV Posterior | P-wave ptp (mV) | `pvc_rv` RV % | `isch_inf` LV_Inf % | `isch_post` LV_Post % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_subpec4_shared_ref` | 12.5 | 12.5 | 19.9 | 17.3 | 8.1 | 9.7 | 10.2 | **6.0** | 0.0888 | 11.7% | 19.1% | 11.8% |
| `4pad_shared_ref_balanced` | 14.2 | 8.6 | 21.7 | 16.7 | 8.5 | 15.0 | 11.1 | 8.6 | 0.0624 | 11.8% | 16.6% | 19.0% |
| `4pad_bipolar_tree_balanced` | 11.5 | 13.4 | 21.7 | 22.7 | 9.8 | 12.6 | 11.9 | 8.4 | 0.0752 | 20.5% | 23.1% | 23.0% |
| **`5pad_bipolar_tree_balanced`** | 12.4 | 13.7 | 20.3 | 22.3 | 9.5 | 15.0 | 11.1 | 8.6 | **0.0904** | 19.7% | **28.9%** | 23.5% |
| `5pad_shared_ref_balanced` | 14.2 | 9.1 | 21.7 | 23.0 | 9.9 | 14.3 | 11.1 | 9.0 | 0.0631 | 11.8% | 24.9% | 23.0% |
| **`6pad_bipolar_tree_balanced`** | 12.3 | 13.7 | 21.5 | 22.5 | 9.4 | 14.0 | 10.9 | **9.2** | 0.0616 | **23.7%** | 28.5% | **26.0%** |
| `6pad_avg_ref_balanced` | 13.3 | 10.3 | 18.5 | 19.9 | 9.2 | 14.3 | 13.4 | 8.8 | 0.0794 | 16.7% | 20.3% | 23.9% |

*Notice the clear specialization gain from `bipolar_tree` over `shared_ref`: on 5 pads, spanning-tree pairs nearly double right-ventricular ectopy capture (`pvc_rv` `19.7%` vs `11.8%`) and deliver stronger P-waves (`0.0904 mV` vs `0.0631 mV`) without sacrificing posterior/inferior sensitivity.*

---

### 4.3 Per-Lead Clinical Reconstruction (`I, II, V1–V6`) & External Dataset Details

Per-lead Pearson correlation $r$ across the 13 `Bratislava 2026` patients (median across patients, LOPO) and `BodyParts3D` held-out test beats:

| Layout ID | Cohort | `I` | `II` | `V1` | `V2` | `V3` | `V4` | `V5` | `V6` | Global Forward `ProbesUI` / `FEM` $r$ | `KIT` Clin Patch `d_max` (`V1–6 R²`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_subpec4_shared_ref` | Brat LOPO (med) | 0.758 | 0.978 | 0.914 | 0.920 | 0.976 | 0.907 | 0.967 | 0.980 | 0.940 / 0.927 | 77.5 mm (0.455) |
| **`4pad_bipolar_tree_balanced`** | Brat LOPO (med) | 0.700 | 0.982 | 0.970 | 0.929 | 0.924 | 0.946 | **0.992** | **0.992** | **0.966** / **0.956** | 123.9 mm (0.896) |
| `4pad_shared_ref_balanced` | Brat LOPO (med) | 0.828 | 0.983 | 0.950 | 0.918 | 0.955 | 0.980 | 0.984 | 0.989 | 0.944 / 0.941 | 135.6 mm (0.410) |
| **`5pad_bipolar_tree_balanced`** | **Brat LOPO (med)** | **0.866** | **0.986** | **0.964** | 0.920 | 0.965 | **0.988** | 0.976 | **0.990** | 0.947 / 0.944 | 123.9 mm (0.969) |
| **`5pad_bipolar_tree_compact_anterior`** | **Brat LOPO (med)** | 0.792 | 0.983 | **0.974** | **0.948** | **0.968** | 0.976 | 0.973 | 0.983 | — / — | **90.3 mm (`0.974`)** |
| **`6pad_bipolar_tree_balanced`** | Brat LOPO (med) | **0.883** | 0.978 | 0.958 | 0.938 | **0.985** | 0.980 | 0.973 | 0.986 | 0.924 / 0.925 | 123.9 mm (`0.978`) |
| `5pad_bipolar_tree_balanced` | Sim Held-Out | 0.971 | 0.982 | 0.970 | 0.967 | 0.986 | 0.994 | 0.993 | 0.991 | — | — |
| `6pad_bipolar_tree_balanced` | Sim Held-Out | 0.979 | 0.998 | 0.984 | 0.967 | 0.986 | 0.995 | 0.990 | 0.989 | — | — |

*Note on `KIT` Clinical Subject 20:* Its clinical chest patch spans 63 anterior electrodes, so flanking strap pads (`|X| ~ 16 cm, Y ~ -10.5 cm`) lie `90–136 mm` outside the physical patch edge; we rely on `Bratislava 2026` (full 128-lead jacket, `d_med` on torso vest) and `KIT Simulation` (full 163-electrode circumferential vest) as our true distortion-free external benchmarks.

---

### 4.4 Exact Coordinates & Wiring for Top 4 Recommended Candidates (Stage 4 Manual 3D Review)

All coordinates are verified `BodyParts3D` LPS meters `(X, Y, Z)` (`+X = Left`, `-Y = Front`, `+Z = Up`), already snapped onto outer skin nodes (`Z ∈ [111.0, 117.0] cm`, `|X| >= 3.5 cm`, `Y <= -9.5 cm`):

#### Candidate 1 (Primary Overall Winner): `5pad_bipolar_tree_balanced`
- **Channels:** `['E2-E1', 'E4-E2', 'E4-E3', 'E5-E4']` | **Skin Node IDs:** `[56, 6734, 9721, 12042, 2713]` | `min_interpad = 6.54 cm`
  ```python
  ("E1", (-0.1638, -0.1049, 1.1624)),  # Right lateral upper   (-16.38, -10.49, 116.24 cm)
  ("E2", (-0.0693, -0.2183, 1.1664)),  # Right parasternal up  (-6.93, -21.83, 116.64 cm)
  ("E3", (0.1070, -0.2078, 1.1688)),   # Left anterior upper   (10.70, -20.78, 116.88 cm)
  ("E4", (0.1258, -0.1849, 1.1105)),   # Left antero-lat lower (12.58, -18.49, 111.05 cm)
  ("E5", (0.1626, -0.1131, 1.1691)),   # Left mid-axillary up  (16.26, -11.31, 116.91 cm)
  ```

#### Candidate 2 (Front-Compact 5-Pad Alternative): `5pad_bipolar_tree_compact_anterior`
- **Channels:** `['E2-E1', 'E3-E2', 'E5-E3', 'E5-E4']` | **Skin Node IDs:** `[1702, 8970, 5118, 10550, 11884]` | `min_interpad = 6.32 cm`
  ```python
  ("E1", (-0.1473, -0.1519, 1.1678)),  # Right antero-lat up   (-14.73, -15.19, 116.78 cm)
  ("E2", (-0.0488, -0.2203, 1.1690)),  # Right parasternal up  (-4.88, -22.03, 116.90 cm)
  ("E3", (0.0364, -0.2202, 1.1145)),   # Left parasternal low  (3.64, -22.02, 111.45 cm)
  ("E4", (0.1229, -0.1935, 1.1699)),   # Left anterior upper   (12.29, -19.35, 116.99 cm)
  ("E5", (0.1362, -0.1699, 1.1128)),   # Left antero-lat low   (13.62, -16.99, 111.28 cm)
  ```

#### Candidate 3 (Minimal 4-Pad Differential Option): `4pad_bipolar_tree_balanced` *(or `4pad_shared_ref_balanced` for shared ref)*
- **4P Bipolar Tree Channels:** `['E2-E1', 'E4-E1', 'E4-E3']` | **Skin Node IDs:** `[56, 8970, 3576, 2479]` | `min_interpad = 7.50 cm`
  ```python
  ("E1", (-0.1638, -0.1049, 1.1624)),  # Right lateral upper   (-16.38, -10.49, 116.24 cm)
  ("E2", (-0.0488, -0.2203, 1.1690)),  # Right parasternal up  (-4.88, -22.03, 116.90 cm)
  ("E3", (0.1409, -0.1613, 1.1662)),   # Left lateral upper    (14.09, -16.13, 116.62 cm)
  ("E4", (0.1545, -0.1111, 1.1122)),   # Left mid-axillary low (15.45, -11.11, 111.22 cm)
  ```
- **4P Shared-Ref Channels:** `['E1-E3', 'E2-E3', 'E4-E3']` | **Skin Node IDs:** `[1424, 10590, 12042, 2713]` | `min_interpad = 9.65 cm`
  ```python
  ("E1", (-0.1595, -0.1079, 1.1410)),  # Right lateral mid     (-15.95, -10.79, 114.10 cm)
  ("E2", (0.0566, -0.2199, 1.1680)),   # Left parasternal up   (5.66, -21.99, 116.80 cm)
  ("E3", (0.1258, -0.1849, 1.1105)),   # Left antero-lat low (Ref) (12.58, -18.49, 111.05 cm)
  ("E4", (0.1626, -0.1131, 1.1691)),   # Left mid-axillary up  (16.26, -11.31, 116.91 cm)
  ```

#### Candidate 4 (6-Pad Maximum Regional Coverage Option): `6pad_bipolar_tree_balanced`
- **Channels:** `['E3-E1', 'E3-E2', 'E5-E2', 'E5-E4', 'E6-E5']` | **Skin Node IDs:** `[56, 4613, 6734, 9721, 11882, 3266]` | `min_interpad = 5.81 cm`
  ```python
  ("E1", (-0.1638, -0.1049, 1.1624)),  # Right lateral upper   (-16.38, -10.49, 116.24 cm)
  ("E2", (-0.1231, -0.1898, 1.1103)),  # Right antero-lat low  (-12.31, -18.98, 111.03 cm)
  ("E3", (-0.0693, -0.2183, 1.1664)),  # Right parasternal up  (-6.93, -21.83, 116.64 cm)
  ("E4", (0.1070, -0.2078, 1.1688)),   # Left anterior upper   (10.70, -20.78, 116.88 cm)
  ("E5", (0.1310, -0.1790, 1.1244)),   # Left antero-lat mid   (13.10, -17.90, 112.44 cm)
  ("E6", (0.1647, -0.0982, 1.1635)),   # Left mid-axillary up  (16.47, -9.82, 116.35 cm)
  ```

---

### 4.5 Implications for Next Step (Clinical -> Strap Transfer Problem & Stage 4 Manual 3D Check)
1. **Manual 3D review first (`Stage 4`):** Inspect Candidates 1–4 inside [`desktop_app.py`](../../src/desktop_app.py) using the newly updated local `skin_electrode_cache.npz` (`280` cached nodes, zero wait time on your laptop). Notice that on Candidates 1, 3, and 4, `E1` sits near `X ≈ -16.4 cm, Y ≈ -10.5 cm` (right mid-axillary line); if `5pad_bipolar_tree_compact_anterior` (`Y <= -15.2 cm`) feels more ergonomic when wearing a shirt/sleeping, its real-human Bratislava `LOPO Inv R²` (`0.8196`) is actually slightly higher!
2. **Transfer Problem baseline ready:** Notice that even our best *static* linear FEM inverse on Bratislava reaches `LOPO Inv R² ~ 0.80–0.82` with Lead `I` trailing (`r ~ 0.70–0.88`). That leaves clear headroom for the BSPM-trained, hybrid Bayesian-shrinkage, and patient-calibrated Transfer Problem models next!
