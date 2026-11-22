# Single-Channel & Wearable-Relevant ECG Databases & Pathology Coverage

## 1. Executive Summary

No single public dataset simultaneously provides **ultra-short-baseline peripheral wearables (e.g., upper-arm or <3 cm dry-electrode patches)** AND **comprehensive 12-lead-verified morphological pathologies (LBBB/RBBB, AV blocks, ST-T ischemia, Long QT)**. Instead, wearable Edge-AI research combines three complementary dataset tiers:

1. **Native Single-Lead Patch & Wearable Datasets:** Large-scale continuous single-channel rhythms (AFib, AFL, PAC, PVC) and real-world motion/quality labels.
2. **Benchmark 2-Channel Ambulatory Holter & Stress-Noise Databases:** Beat-by-beat arrhythmia standards plus calibrated electrode-motion and muscle-noise tracks (`bw`, `ma`, `em`).
3. **12-Lead Clinical Diagnostic & Delineation Datasets:** Essential for extracting single leads (e.g., Lead I, Lead II, V1–V6) or synthesizing bipolar precordial differentials for conduction blocks, ST/T changes, and wave-boundary (P-QRS-T) training.

---

## 2. Dataset Catalog

### A. Native Single-Lead, Wearable & Signal-Quality Datasets

| Dataset | Lead / Placement | Subjects / Records | Duration | Fs (Hz) | Pathologies & Labels Included | Noise / Motion Realism | Access |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Icentia11k** | 1-lead chest patch (CardioSTAT, modified Lead I) | 11,000 patients (~2 billion beats) | ~1 week typical (up to 2 weeks) | 250 | **Beat:** Normal, PAC, PVC<br>**Rhythm:** Normal sinus, AFib, Atrial Flutter (AFL) | High (continuous free-living ambulatory wear) | PhysioNet (open credentialed/public) |
| **PhysioNet / CinC 2017** | 1-lead handheld (AliveCor Kardia, Lead I wrist/finger) | 12,186 records (8,528 public train / 3,658 test) | ~9 s to >60 s | 300 | **4 classes:** Normal (`N`), AFib (`A`), Other Rhythm (`O`), Too Noisy (`~`) | Moderate–High (dry finger contact, baseline drift, 0.5–40 Hz bandpass) | PhysioNet (public) |
| **CPSC 2021** | 2-lead dynamic Holter (Lead I & Lead II) | 1,436 variable-length records (730 in stage 1 train) | Variable (long-term excerpts) | 200 | **AFib focus:** Paroxysmal AFib episode onsets/offsets (≥5 beats), persistent AFib, non-AF rhythms | High (dynamic Holter recordings) | PhysioNet (public) |
| **IRIDIA-AF** | 2-lead long-term Holter | 152 patients, 167 records | 19–95 hours/record (~24M sec total) | 200 | **AFib focus:** Expert-annotated Paroxysmal AFib episodes | High (outpatient ambulatory monitoring) | Zenodo (open access) |
| **BUT QDB** (Brno Univ. of Tech.) | 1-lead chest ECG + 3-axis ACC (100 Hz) | 15 subjects, 18 long-term recordings | >86 hours total | 1,000 | **Signal quality only:** Sample-by-sample expert consensus quality classes (clean vs. motion/artifact degraded) | Very High (free-living activities with synchronized 3-axis ACC) | PhysioNet (public) |
| **wECGdb** | Wrist single-touch ECG + synchronized 12-lead Euroholter | 92 participants (healthy, AMI, other CVD) | Short clinical recordings | 500 | Healthy, Acute Myocardial Infarction (AMI), other CVD; designed for **12-lead synthesis** from wrist ECG | Controlled (simultaneous wrist + 12-lead reference) | Zenodo (open access) |
| **PPG-DaLiA / WESAD** | Chest ECG (RespiBAN) + wrist PPG/ACC | 15 subjects each | Hours (activity / stress protocols) | 700 | Healthy subjects only (R-peak/HRV ground truth during daily motion & stress; **no cardiac pathology**) | High (daily physical activity protocols) | UCI / Public |

> **Important Gap — Arm / Single-Wrist Databases:** Dedicated upper-arm multi-angle datasets such as the Horizon 2020 **WASTCArD arm-ECG database** (left mid-upper arm circumference mapping) remain consortium-managed/non-public as raw waveform archives. Thus, training ML models for upper-arm or micro-patch ECGs typically relies on physical attenuation + noise-injection augmentation of public chest/12-lead datasets, supplemented by custom hardware data collection.

---

### B. Benchmark 2-Channel Ambulatory Holter & Noise-Stress Databases

| Dataset | Lead / Placement | Records / Subjects | Duration | Fs (Hz) | Pathologies & Labels Included | Utility for Wearable Edge AI |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MIT-BIH Arrhythmia (`mitdb`)** | 2-channel Holter (MLII in most + V1 in ~40 records, or V2/V4/V5) | 48 records, 47 subjects (~110,000 beats) | 30 min each | 360 | AAMI 5 classes (`N`, `S`, `V`, `F`, `Q`) plus detailed beat/rhythm tags: **LBBB, RBBB, PAC, PVC, nodal/escape, paced, AFib, AFL, VT** | Classic beat-level ML benchmark; **note small subject count** requires inter-patient splitting to avoid overfitting. |
| **MIT-BIH Atrial Fibrillation (`afdb`)** | 2-channel Holter | 25 records | 10 hours each | 250 | Paroxysmal AFib, AFL, AV junctional rhythm, normal sinus | Long-duration AFib episode boundary detection. |
| **MIT-BIH Supraventricular (`svdb`)** | 2-channel Holter | 78 records | 30 min each | 128 | Rich in **supraventricular ectopic beats (`S` / PACs)** and ventricular beats | Supplements scarce `S`-class beats in `mitdb`. |
| **MIT-BIH Long-Term (`ltdb`)** | 2-channel Holter | 7 records | 14–22 hours each | 128 | Manually reviewed beat-by-beat arrhythmia annotations | Long-term drift & circadian rhythm testing. |
| **MIT-BIH Noise Stress Test (`nstdb`)** | Calibrated noise + noisy `mitdb` records (`118`, `119`) | 12 ECG records + 3 calibrated noise records | 30 min each | 360 | Real-world **`bw`** (baseline wander), **`ma`** (muscle/EMG artifact), **`em`** (electrode motion artifact) | **Critical tool:** Enables injecting calibrated SNR levels (e.g., $-6\text{ to }+12\text{ dB}$) onto clean single-lead datasets to simulate dry wearable noise. |

---

### C. Multi-Lead Clinical Datasets Used to Extract / Synthesize Single-Channel Views

| Dataset | Lead Configuration | Records / Subjects | Duration | Fs (Hz) | Pathologies & Labels Included | Why Needed for This Project |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PTB-XL** | Standard 12-lead (I, II, III, aVR, aVL, aVF, V1–V6) | 21,837 records, 18,885 patients | 10 s | 500 & 100 | **71 SCP-ECG codes** in 5 superclasses: `NORM`, `CD` (Conduction Disturbance: AVB, LBBB, RBBB, fascicular), `HYP`, `MI`, `STTC` (ST/T morphology) + rhythm & form labels | **Primary training source** for conduction blocks (`CD`), ischemia/ST-T (`STTC`, `MI`), and QT/morphology when using Lead I/II or precordial leads (`V2`–`V5`). |
| **Chapman-Shaoxing & Ningbo** | Standard 12-lead | 10,247 (Shaoxing) / 45,152 total w/ Ningbo (34,905+ patients) | 10 s | 500 | SNOMED-CT multi-label rhythms & morphological abnormalities | Massive clinical diversity for single-lead extraction & pretraining. |
| **PhysioNet / CinC 2020 & 2021** | 12-lead + reduced-lead eval (12, 6, 4, 3, 2 leads) | **2020:** 43,101 public (66k total)<br>**2021:** 88,253 public (131k total across 9–10 DBs) | ~10 s typical | Various (mostly 500) | Multi-label **SNOMED-CT** pathologies (AFib, PAC, PVC, AVB, LBBB, RBBB, ST changes, Long QT, etc.) | Largest unified clinical benchmark; explicitly tests **reduced-lead diagnostic degradation** ("Will Two Do?"). |
| **LUDB** (Lobachevsky Univ.) | Standard 12-lead | 200 records | 10 s | 500 | **Beat-by-beat manual delineation** of P, QRS, and T wave onsets, peaks, and offsets | Essential ground truth for training lightweight **wave-delineation** models (PR interval, QRS width, QT interval). |

---

## 3. Heart Disorder vs. Single-Channel Detectability Matrix

Because a passive wearable measures **only one spatial projection** ($\Delta \Phi = \mathbf{L} \cdot \mathbf{p}$), diagnostic feasibility depends directly on which ECG waveform features are physically required and whether they survive at reduced amplitude/SNR.

| Heart Disorder | Required ECG Features | Best Training Datasets | Single-Channel Feasibility | Physical Bottlenecks on a Wearable |
| :--- | :--- | :--- | :--- | :--- |
| **Atrial Fibrillation (AFib) / Flutter (AFL)** | Irregularly irregular R-R intervals; absent P-waves (or fibrillatory f-waves / sawtooth flutter) | Icentia11k, CPSC 2021, IRIDIA-AF, CinC 2017, `afdb` | **High** (R-R based); **Moderate–High** with P-wave check | R-R irregularity survives down to low SNR; confirming P-wave absence vs. sinus arrhythmia requires clean baseline & sufficient P-wave SNR. |
| **Premature Beats (PAC / PVC)** | Premature beat timing; **PVC:** wide/bizarre QRS + discordant T; **PAC:** premature P-wave + narrow QRS | Icentia11k, `mitdb`, `svdb` | **High** for PVC; **Moderate** for PAC | PVCs have large, wide QRS shifts easily detected on 1 lead; PACs depend on timing + distinguishing aberrant conduction from noise. |
| **AV Blocks (1st, 2nd Mobitz I/II, 3rd Degree)** | **P-wave detection**, PR interval prolongation, dropped QRS after P-wave, or P-QRS dissociation | PTB-XL (`CD`), CinC 2021, `mitdb` | **Moderate (Chest/Arm)**; **Low (High-noise sites)** | **Entirely dependent on P-wave visibility.** If P-waves fall below the noise floor (e.g., <10–15 µV on wrist or tiny <2 cm patch), AV blocks become invisible. |
| **Bundle Branch Blocks (LBBB / RBBB)** | QRS duration $\ge 120\text{ ms}$ + characteristic QRS morphology/notching in specific leads | PTB-XL (`CD`), CinC 2021, `mitdb` | **Low–Moderate** (can flag wide QRS; **cannot reliably separate LBBB vs. RBBB** on Lead I alone) | Distinguishing RBBB from LBBB clinically relies on right precordial (`V1`–`V3`) vs. lateral (`I`, `aVL`, `V5`–`V6`) views; 1-lead ML shows reduced specificity compared to 12-lead. |
| **ST-Segment Changes (Ischemia / STEMI)** | ST elevation/depression relative to TP/PR baseline; low-frequency fidelity ($0.05\text{–}0.5\text{ Hz}$ phase response) | PTB-XL (`STTC`, `MI`), CinC 2021, `wECGdb` | **Very Low** for regional screening; **Moderate** only for the specific wall aligned with the lead | **Two fatal constraints:** (1) A single lead is spatially blind to opposing myocardial walls (e.g., Lead I misses inferior/posterior MI); (2) Wearable AC-coupled high-pass filters ($\ge 0.5\text{ Hz}$) distort ST elevation/depression. |
| **QT / QTc Prolongation (Long QT)** | Precise **QRS onset and T-wave offset** across varying heart rates | LUDB (delineation), PTB-XL, CinC 2021 | **Moderate–Low** (screening trends only) | Literature comparing single-lead devices to 12-lead ECGs reports clinically significant discrepancies (mean differences >30 ms) due to flat/inverted T-waves and baseline wander blurring the T-wave tail. |

---

## 4. Key Takeaways for ML & Hardware Planning

1. **P-Wave & Low-Frequency Preservation Is the Gatekeeper:** Detecting AV blocks and confirming AFib/PACs requires preserving P-waves, while ST/QT tracking requires preserving T-wave tails and low-frequency ($0.05\text{ Hz}$ or linear-phase $0.5\text{ Hz}$) baseline integrity.
2. **Domain Gap Strategy:** Because public single-lead arrhythmia datasets (like Icentia11k and `mitdb`) were recorded with well-spaced clinical/patch electrodes on the chest, our ML training pipeline must bridge the physical domain gap using:
   - Amplitude scaling + axis rotation/lead synthesis from **PTB-XL** / **CinC 2021**,
   - Realistic motion/EMG corruption using **`nstdb`** (`bw`, `ma`, `em`) and **`BUT QDB`** quality profiles, and
   - Small-scale validation recordings from our actual microcontroller + AFE hardware prototype.
