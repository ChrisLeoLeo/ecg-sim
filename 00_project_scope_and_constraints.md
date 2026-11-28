# Project Scope & Engineering Constraints

**Context:** End-to-end research project at a university chair combining **Machine Learning / Edge AI software** with **microcontroller hardware prototyping** for a practical, real-world wearable ECG system.

---

## 1. Operational Constraints (Locked In)

| Dimension | Project Requirement | Design Implication |
| :--- | :--- | :--- |
| **Acquisition Mode** | **Continuous passive monitoring (24/7, hands-free)** | Electrodes must sit on a **single wearable site** (differential bipolar pair on one patch/band). Cross-body touch (e.g., smartwatch wrist-to-finger) is only a reference benchmark, not the primary operating mode. |
| **Evaluated & Selected Form Factor** | **Primary Target:** Multi-electrode **chest strap** (Frontier X2-inspired elastic thoracic band, evaluating 1-line ring vs. edge-staggered layouts).<br>*(Phase 1 benchmarks also compared chest mini-patch, upper arm, single-wrist, and wrist-to-finger.)* | Elastic strap keeps dry/textile contact stable for 24/7 monitoring at high chest SNR ($\sim 1\text{–}3\text{ mV}$) while enabling multiple channels along the thorax circumference with virtually no extra bulk. |
| **Target Diagnostic Scope** | **Broad arrhythmias + waveform morphology**: AFib, ectopic beats (PAC/PVC), conduction blocks (AV blocks, LBBB/RBBB), QT/ST changes, and regional localization feasibility | Cannot rely solely on R-peak timestamps (RR intervals). Multi-channel strap vectors aim to resolve **P-waves, LBBB vs. RBBB, ST vectors, and myocardial region sensitivity**. |
| **Compute & Hardware Target** | **Microcontroller-class Edge AI** (deployed prototype) + **Local/Cloud R&D Compute** | **Deployed inference** (neural nets and DSP pipelines) must fit tight MCU SRAM/Flash budgets (tens to hundreds of KB) and ultra-low-power wearable envelopes. **Offline simulation & training** are *not* constrained to MCU or laptop limits: the interactive 3D studio runs smoothly on a ~16 GB laptop (`BodyParts3D`), while larger meshes, automated sweeps, and ML/BSPM transfer training can scale on Google Compute Engine VMs. |

---

## 2. Research Sequencing

1. **Phase 1 — Physical Feasibility, Multi-Channel Theory & Data Foundations *(Complete)*:**
   - Catalog public single-channel and multi-lead ECG databases covering the target pathologies and realistic wearable noise.
   - Quantify how cardiac wave amplitudes (P, QRS, T) and SNR degrade across body sites and inter-electrode distances ($d$).
   - Select the **multi-electrode chest strap** form factor and evaluate collinear vs. thoracic-ring localization physics.
2. **Phase 2 — Placement Simulation & Hardware Envelope *(Next)*:**
   - Build a 3D cardiac dipole / lead-field simulator (`04_simulation/`) to test electrode count, horizontal ring vs. staggered/tilted chest-strap geometries, and heart-wall sensitivity/localization limits.
   - Quantify multi-channel AFE + MCU power/size budgets (`03_edge_ai_and_hardware/`) for continuous edge inference.
3. **Phase 3 — Edge AI Model Design & Hardware Prototyping:**
   - Train and compress single-channel denoising/classification models (incorporating realistic attenuation & noise augmentation).
   - Deploy and benchmark on target microcontroller hardware.
