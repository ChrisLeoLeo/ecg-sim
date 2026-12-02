# `05_ml_pipeline` — Phase 2 ML Validation of `5pad_bipolar_tree_balanced` & `T_probes,8`

This directory implements **Phase 2 (ML Validation)** of the wearable Edge-AI ECG pipeline: benchmarking the **`5pad_bipolar_tree_balanced`** chest strap (`5` pads, `4` differential channels) and the geometry-only **`T_probes,8` ($\alpha = 10^{-2}$)** clinical-to-strap transfer matrix on real `PTB-XL` 12-lead ECGs **before** iterating further on the Transfer Problem or compressing models for a microcontroller (`03_edge_ai_and_hardware/`).

> **Need the mathematical & physiological deep dive?** Read [ARCHITECTURE_AND_PROTOCOL.md](ARCHITECTURE_AND_PROTOCOL.md) alongside this operator runbook.  
> **Looking for the recorded empirical benchmarks & plots?** Read [VALIDATION_RESULTS.md](VALIDATION_RESULTS.md) (Section 1: `head2head_1seed_100hz` Fold 10 AUROC/AUPRC/Sens@95%Spec/F1/calibration & Stage 3 stress audit).

---

## 1. Pipeline Stages at a Glance

| Stage | Status | Script / Config | What & Why |
| :--- | :--- | :--- | :--- |
| **Stage 0** | **Done** | [src/export_transfer_bundle.py](src/export_transfer_bundle.py) → `transfer_bundles/v1_subpec_z114/` | **Freezes** (`~350 KB`, SHA-256 checksummed) clean, slip, and external `KIT`/`Bratislava` transfer matrices so the GPU VM never needs the `6.8M`-tet FEM mesh and results stay comparable to future `v2` bundles. |
| **CPU Smoke** | **Done (8/8)** | [tests/test_ml_pipeline.py](tests/test_ml_pipeline.py), [configs/smoke_cpu.yaml](configs/smoke_cpu.yaml) | Verifies bundle integrity, `nstdb` SNR math, patient-disjoint splits, model shapes, and a 2-epoch synthetic run locally on CPU. |
| **Head-to-Head Pilot** | **Done (1 seed)** | [configs/head2head_1seed_100hz.yaml](configs/head2head_1seed_100hz.yaml) → [VALIDATION_RESULTS.md](VALIDATION_RESULTS.md) | `arm_a_clinical_8lead` (`0.9059` AUROC / `0.7873` AUPRC) vs. `arm_b_5pad_bipolar_probes_ui` (`0.9035` AUROC / `0.7806` AUPRC, `ΔAUROC=-0.0025`) + full Stage 3 stress readout (`~2 min/arm` with native V100 `FP16`). |
| **Stage 1** | Ready | [configs/stage1_clinical_100hz.yaml](configs/stage1_clinical_100hz.yaml) (`9` runs) | Establishes clinical `8`-lead, `12`-lead sanity, and single-lead (`Lead I`) reference bounds (`100 Hz`, 3 seeds). |
| **Stage 2** | Ready | [configs/stage2_strap_clean_100hz.yaml](configs/stage2_strap_clean_100hz.yaml) (`33` runs; `30` w/o optional `arm_c2`) | Benchmarks clean `T_probes,8` vs. `T_fem,8`, `E4-E2` single strap channel, `recording_shared_rms` norm, `Inception1d`, and 4 comparator layouts (`5pad_compact`, `4pad`, `6pad`, `legacy_subpec4`), then auto-runs Stage 3. |
| **Stage 3** | Auto-run / CLI | [src/eval_suite.py](src/eval_suite.py), [configs/stage3_stress_eval.yaml](configs/stage3_stress_eval.yaml) | **Test-time only (no training):** stresses trained fold-10 checkpoints against `T_fem_8`/`T_dipole_8`, `KIT Fine-FEM`, `Bratislava` pooled + 13 LOPO folds, 6 strap slips, `±12°` $SO(3)$ heart tilt, `0.7×/1.4×` gain, and `24/18/12/6 dB` per-pad `nstdb` noise. |
| **Stage 4** | Ready | [configs/stage4_strap_augmented_100hz.yaml](configs/stage4_strap_augmented_100hz.yaml) (`9` runs) | Retrains strap CNN with on-the-fly slips + $SO(3)$ tilt + gain + per-pad `nstdb` noise and re-runs Stage 3 on both clean and augmented models side-by-side. |
| **`500 Hz` Confirm** | Optional final check | [configs/confirm_500hz.yaml](configs/confirm_500hz.yaml) (`9` runs) | Confirms `subdiagnostic` (`23` classes: `CLBBB/CRBBB/AVB/AMI/IMI/PMI`) at native `500 Hz` (`k = 15`). |

> **Note on Inverse Matrices (`T_probes_strap_to_8` / `T_strap_to_8`):** The primary pipeline trains a **native 4-channel CNN (`Arm B`)** directly on `Y_strap = T_probes_ui_8 @ X_8` and **never requires inverse reconstruction**. Inverse matrices are only used by the optional comparison baseline `arm_c2_reconstructed_8_retrained` in `stage2` (which you can omit to save 3 training runs) and the two optional `arm_c1_zeroshot__*` rows in Stage 3.

---

## 2. Directory & File Map

| Path | Role |
| :--- | :--- |
| [ARCHITECTURE_AND_PROTOCOL.md](ARCHITECTURE_AND_PROTOCOL.md) | Full technical reference: arms, `XResNet1d-18`/`Inception1d`, normalization physics, datasets, Stages 0–4, and decision gates. |
| [requirements-ml.txt](requirements-ml.txt) | ML dependencies (`torch`, `wfdb`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`, `tqdm`, `pyyaml`, `pytest`). Keep separate from `.conda_env/`. |
| `transfer_bundles/v1_subpec_z114/` | Frozen Stage 0 matrices (`48` files, tracked in Git): `*_clean.npz`/`.csv`, `*_slips.npz`, `external_cross_anatomy_stress.npz`, and [bundle_manifest.json](transfer_bundles/v1_subpec_z114/bundle_manifest.json). |
| [src/export_transfer_bundle.py](src/export_transfer_bundle.py) | Stage 0 exporter (runs locally or on CPU VM with `04_simulation/meshes/`). |
| [src/transfer_ops.py](src/transfer_ops.py) | Dependency-light bundle loader, forward/inverse projections, $SO(3)$ heart tilt, and `NSTDBPadNoiseInjector` (`bw/ma/em` at pad level). |
| [src/datasets/download_ptbxl.py](src/datasets/download_ptbxl.py) | Downloads PhysioNet `PTB-XL` v1.0.3 and builds contiguous float32 `.npy` caches (`X_8`, `X_12`, `meta`). |
| [src/datasets/ptbxl.py](src/datasets/ptbxl.py) | Label aggregator (`superdiagnostic`, `subdiagnostic`, `rhythm`, `all`), strict patient-disjoint fold verifier (`1–8 / 9 / 10`), and normalizers. |
| [src/models/xresnet1d.py](src/models/xresnet1d.py), [src/models/inception1d.py](src/models/inception1d.py), [src/models/factory.py](src/models/factory.py) | `XResNet1d-18` (primary) and `Inception1d` (cross-check) backbones with `C_in`-only stem adaptation. |
| [src/train.py](src/train.py), [src/metrics.py](src/metrics.py), [src/eval_suite.py](src/eval_suite.py), [src/run_experiment_matrix.py](src/run_experiment_matrix.py) | Single/multi-seed AMP trainer, AUROC/AUPRC/Sens@95%Spec/F1/ECE metrics, Stage 3 stress evaluator, paired bootstrap 95% CIs, and Markdown/PNG report generator. |
| `configs/` | Reproducible YAML suites (`smoke_cpu`, `stage1`, `stage2`, `stage3`, `stage4`, `confirm_500hz`). |
| [tests/test_ml_pipeline.py](tests/test_ml_pipeline.py) | CPU verification suite (`pytest`). |

---

## 3. Step-by-Step Runbook

### Step A — Local CPU Smoke Test (Windows / Linux)

Use an isolated virtual environment (do **not** modify `.conda_env/` used by the 3D desktop studio):

```bash
python -m venv 05_ml_pipeline/.venv_ml
# Windows: 05_ml_pipeline\.venv_ml\Scripts\python.exe -m pip install -r 05_ml_pipeline/requirements-ml.txt
# Linux:   source 05_ml_pipeline/.venv_ml/bin/activate && pip install -r 05_ml_pipeline/requirements-ml.txt

pytest -s -v 05_ml_pipeline/tests/test_ml_pipeline.py
```

### Step B — One-Time GPU VM Setup, `nstdb` Sync & `PTB-XL` Caching (via SSH)

1. Push your latest repository changes locally and clone/pull on the GPU VM (`v1_subpec_z114/` is tracked in Git, so the `6.8M`-tet mesh is **not** needed). Also sync `04_simulation/meshes/nstdb/` from your local machine for Stages 3–4 per-pad noise injection:
   ```powershell
   # From Windows PowerShell before SSHing:
   ssh <gpu_ssh_alias> "mkdir -p ~/ecg-sim/04_simulation/meshes/nstdb"
   scp -r "c:\Users\Lenovo\Documents\ECG\04_simulation\meshes\nstdb\*" <gpu_ssh_alias>:~/ecg-sim/04_simulation/meshes/nstdb/
   ```
2. On the GPU VM, create `.venv_ml` and install CUDA PyTorch + requirements:
   ```bash
   cd ~/ecg-sim
   python3 -m venv .venv_ml && source .venv_ml/bin/activate
   pip install --upgrade pip
   # Use cu124 (or cu126) torch==2.6.0 on V100 (Volta sm_70); newer cu128 wheels drop sm_70:
   pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
   pip install -r 05_ml_pipeline/requirements-ml.txt
   python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
3. Download and pre-cache `PTB-XL` v1.0.3 (`100 Hz` first; add `--include-500hz` later when running `confirm_500hz.yaml`):
   ```bash
   python 05_ml_pipeline/src/datasets/download_ptbxl.py --data-dir 05_ml_pipeline/data/ptbxl --fs 100
   ```

### Step C — Run the First `PTB-XL` Pilot (2 Models × 1 Seed, ~5–8 min on V100)

Run this small 2-arm test **before** launching the multi-seed sweeps so you verify `PTB-XL` clinical parity (`arm_a_clinical_8lead` `~0.92–0.93` Macro-AUROC) and get your first real `T_probes,8` (`5pad_bipolar_tree_balanced`) comparison + Stage 3 stress table immediately:

```bash
cd ~/ecg-sim && source .venv_ml/bin/activate

cat <<'EOF' > /tmp/pilot_2arm_100hz.yaml
defaults:
  fs: 100
  task: superdiagnostic
  arch: xresnet1d18
  layout_id: 5pad_bipolar_tree_balanced
  matrix_key: T_probes_ui_8
  normalization: train_channel_zscore
  epochs: 40
  batch_size: 128
  lr: 0.001
  weight_decay: 0.01
  dropout: 0.5
  seeds: [42]
  num_workers: 4
  augment:
    enabled: false

reference_experiment: arm_a_clinical_8lead
stress_eval_experiments:
  - arm_b_5pad_bipolar_probes_ui

experiments:
  - name: arm_a_clinical_8lead
    arm: clinical_8
  - name: arm_b_5pad_bipolar_probes_ui
    arm: strap
EOF

python 05_ml_pipeline/src/run_experiment_matrix.py \
  --config /tmp/pilot_2arm_100hz.yaml \
  --output-dir 05_ml_pipeline/results/runs/pilot_2arm_100hz
```

Inspect `05_ml_pipeline/results/runs/pilot_2arm_100hz/summary_report.md` when it finishes.

### Step D — Running the Full 3-Seed Matrices Inside `tmux`

Start a persistent `tmux` session so long GPU runs survive SSH disconnects (`Ctrl+B`, then `D` to detach; `tmux attach -t ecg_ml` to resume). Recommended high-signal order:

```bash
tmux new -s ecg_ml
cd ~/ecg-sim && source .venv_ml/bin/activate

# 1. Stage 4 (best GPU-time ROI: trains clinical_8 + clean strap + physics-augmented strap, 3 seeds, + Stage 3 stress plots)
python 05_ml_pipeline/src/run_experiment_matrix.py --config 05_ml_pipeline/configs/stage4_strap_augmented_100hz.yaml

# 2. Stage 2 (clean T_probes,8 vs T_fem,8, E4-E2, shared-RMS, Inception1d, 4 comparator layouts + Stage 3)
#    Tip: remove arm_c2_reconstructed_8_retrained from configs/stage2_strap_clean_100hz.yaml first if skipping inverse baselines.
python 05_ml_pipeline/src/run_experiment_matrix.py --config 05_ml_pipeline/configs/stage2_strap_clean_100hz.yaml

# 3. Stage 1 (clinical 8-lead vs 12-lead sanity check vs Lead-I lower bound)
python 05_ml_pipeline/src/run_experiment_matrix.py --config 05_ml_pipeline/configs/stage1_clinical_100hz.yaml

# 4. Native 500 Hz subdiagnostic confirmation (CLBBB/CRBBB/AVB/regional MIs; cache 500 Hz first)
python 05_ml_pipeline/src/datasets/download_ptbxl.py --data-dir 05_ml_pipeline/data/ptbxl --fs 500 --include-500hz
python 05_ml_pipeline/src/run_experiment_matrix.py --config 05_ml_pipeline/configs/confirm_500hz.yaml
```

To re-run Stage 3 stress tests standalone on any already-trained checkpoint directory:

```bash
python 05_ml_pipeline/src/eval_suite.py \
  --run-dir 05_ml_pipeline/results/runs/stage4_strap_augmented_100hz/arm_b_physics_augmented/seed_42 \
  --clinical-c1-dir 05_ml_pipeline/results/runs/stage4_strap_augmented_100hz/arm_a_clinical_8lead/seed_42
```

### Step E — Output Artifacts & Regenerating Stage 0 Bundle

- **Matrix results** live under `05_ml_pipeline/results/runs/<run_name>/` (`summary_report.md`, `summary_report.json`, `auroc_arms_comparison.png`, `stress_noise_and_cross_anatomy.png`, plus per-seed `best_model.pt`, `history.jsonl`, `test_metrics.json`, and `stress_eval_results.json`). Sync results back to Windows via `scp -r <gpu_ssh_alias>:~/ecg-sim/05_ml_pipeline/results/ ...`.
- **Regenerating Stage 0** is only required if strap pad geometries, referencing trees, or FEM transfer settings change (run locally or on the CPU VM with `04_simulation/meshes/`):
  ```bash
  python 05_ml_pipeline/src/export_transfer_bundle.py --output-dir 05_ml_pipeline/transfer_bundles/v1_subpec_z114
  ```

---

## 4. GCE VM Security, Cost & Lifecycle Hygiene

- **Keep ports locked down:** Never open Jupyter, TensorBoard, or other web-UI firewall ports to the public internet; always bind services to `127.0.0.1` on the VM and tunnel via `ssh -L <local_port>:127.0.0.1:<remote_port> <ssh_alias>`.
- **Stop when idle:** GPU VMs incur high hourly compute rates while running (and persistent disks continue billing while stopped; see [Compute Engine pricing](https://cloud.google.com/compute/all-pricing)). Stop the VM as soon as training finishes:
  ```bash
  gcloud compute instances stop {vm_name} --zone={zone} --project={project_id}
  ```
- **Safe teardown when done:** Omit `--quiet` on manual deletions and include `--delete-disks=all` so persistent disks are not orphaned:
  ```bash
  gcloud compute instances delete {vm_name} --zone={zone} --project={project_id} --delete-disks=all
  ```
