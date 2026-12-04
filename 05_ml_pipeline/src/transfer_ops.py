"""Transfer bundle loading, linear/inverse projections, and physics-grounded augmentations.

This module intentionally depends only on numpy/scipy (no PyVista/PyQt/pyamg) so it runs
cleanly both on local CPU environments and on headless GPU training VMs.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np
from scipy.signal import resample_poly


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_DIR = REPO_ROOT / "05_ml_pipeline" / "transfer_bundles" / "v1_subpec_z114"
DEFAULT_NSTDB_DIR = REPO_ROOT / "04_simulation" / "meshes" / "nstdb"
NSTDB_BASE_URL = "https://physionet.org/files/nstdb/1.0.0"
DEFAULT_HTTP_USER_AGENT = "ecg-sim/1.0 (https://github.com/ChrisLeoLeo/ecg-sim)"
NSTDB_NATIVE_FS = 360
NSTDB_RECORDS = ("bw", "ma", "em")


@dataclass
class LayoutTransferData:
    """Clean and slip transfer matrices + geometry metadata for one strap layout."""

    layout_id: str
    channel_names: Tuple[str, ...]
    electrode_names: Tuple[str, ...]
    referencing_mode: str
    R_ref: np.ndarray                     # (K, N_pads)
    L_strap_vent: np.ndarray              # (K, 3)
    L_8_vent: np.ndarray                  # (8, 3)
    T_probes_ui_8: np.ndarray             # (K, 8) alpha=1e-2
    T_probes_loro_8: np.ndarray           # (K, 8)
    T_fem_8: np.ndarray                   # (K, 8)
    T_dipole_8: np.ndarray                # (K, 8)
    T_probes_strap_to_8: np.ndarray       # (8, K)
    T_strap_to_8: np.ndarray              # (8, K)
    slips: Dict[str, Dict[str, np.ndarray]]
    clean_meta: Dict[str, Any]
    slips_meta: Dict[str, Any]

    @property
    def n_channels(self) -> int:
        return int(self.R_ref.shape[0])

    @property
    def n_pads(self) -> int:
        return int(self.R_ref.shape[1])

    def get_matrix(self, matrix_key: str = "T_probes_ui_8") -> np.ndarray:
        mapping = {
            "T_probes_ui_8": self.T_probes_ui_8,
            "T_probes_loro_8": self.T_probes_loro_8,
            "T_fem_8": self.T_fem_8,
            "T_dipole_8": self.T_dipole_8,
        }
        if matrix_key not in mapping:
            raise KeyError(f"Unknown forward transfer key {matrix_key!r}; expected {list(mapping)}")
        return mapping[matrix_key]

    def get_inverse_matrix(self, matrix_key: str = "T_probes_strap_to_8") -> np.ndarray:
        mapping = {
            "T_probes_strap_to_8": self.T_probes_strap_to_8,
            "T_strap_to_8": self.T_strap_to_8,
        }
        if matrix_key not in mapping:
            raise KeyError(f"Unknown inverse transfer key {matrix_key!r}; expected {list(mapping)}")
        return mapping[matrix_key]


@dataclass
class ExternalStressMatrices:
    """Empirical Kx8 transfer matrices fitted on external BSPM cohorts for Stage 3 tests."""

    layout_id: str
    kit_sim_T_emp_8: Optional[np.ndarray]          # (K, 8)
    bratislava_T_emp_pooled_8: Optional[np.ndarray]  # (K, 8)
    bratislava_T_emp_lopo_8: Optional[np.ndarray]    # (13, K, 8)
    metadata: Dict[str, Any]


class TransferBundle:
    """Loader for a frozen Stage 0 transfer bundle directory."""

    def __init__(self, bundle_dir: Path | str = DEFAULT_BUNDLE_DIR) -> None:
        self.bundle_dir = Path(bundle_dir)
        manifest_path = self.bundle_dir / "bundle_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Transfer bundle manifest not found at {manifest_path}. "
                "Run 05_ml_pipeline/src/export_transfer_bundle.py first."
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    @property
    def layout_ids(self) -> List[str]:
        return list(self.manifest["layouts"].keys())

    def load_layout(self, layout_id: str) -> LayoutTransferData:
        if layout_id not in self.manifest["layouts"]:
            raise KeyError(f"Layout {layout_id!r} not in bundle layouts {self.layout_ids}")
        info = self.manifest["layouts"][layout_id]
        clean_npz = np.load(self.bundle_dir / info["clean_npz"], allow_pickle=False)
        clean_meta = json.loads((self.bundle_dir / info["clean_meta"]).read_text(encoding="utf-8"))
        slips_npz = np.load(self.bundle_dir / info["slips_npz"], allow_pickle=False)
        slips_meta = json.loads((self.bundle_dir / info["slips_meta"]).read_text(encoding="utf-8"))

        slips: Dict[str, Dict[str, np.ndarray]] = {}
        for sc in info["slip_scenarios"]:
            slips[sc] = {
                "T_probes_ui_8": np.array(slips_npz[f"{sc}__T_probes_ui_8"], dtype=np.float32),
                "T_probes_loro_8": np.array(slips_npz[f"{sc}__T_probes_loro_8"], dtype=np.float32),
                "T_fem_8": np.array(slips_npz[f"{sc}__T_fem_8"], dtype=np.float32),
                "T_dipole_8": np.array(slips_npz[f"{sc}__T_dipole_8"], dtype=np.float32),
                "T_probes_strap_to_8": np.array(slips_npz[f"{sc}__T_probes_strap_to_8"], dtype=np.float32),
                "T_strap_to_8": np.array(slips_npz[f"{sc}__T_strap_to_8"], dtype=np.float32),
            }

        return LayoutTransferData(
            layout_id=layout_id,
            channel_names=tuple(str(c) for c in clean_npz["channel_names"]),
            electrode_names=tuple(str(e) for e in clean_npz["electrode_names"]),
            referencing_mode=str(clean_meta["referencing_mode"]),
            R_ref=np.array(clean_npz["referencing_matrix"], dtype=np.float32),
            L_strap_vent=np.array(clean_npz["L_strap_vent"], dtype=np.float32),
            L_8_vent=np.array(clean_npz["L_8_vent"], dtype=np.float32),
            T_probes_ui_8=np.array(clean_npz["T_probes_ui_8"], dtype=np.float32),
            T_probes_loro_8=np.array(clean_npz["T_probes_loro_8"], dtype=np.float32),
            T_fem_8=np.array(clean_npz["T_fem_8"], dtype=np.float32),
            T_dipole_8=np.array(clean_npz["T_dipole_8"], dtype=np.float32),
            T_probes_strap_to_8=np.array(clean_npz["T_probes_strap_to_8"], dtype=np.float32),
            T_strap_to_8=np.array(clean_npz["T_strap_to_8"], dtype=np.float32),
            slips=slips,
            clean_meta=clean_meta,
            slips_meta=slips_meta,
        )

    def load_external_stress(self, layout_id: str) -> ExternalStressMatrices:
        stress_npz_name = self.manifest.get("external_stress_npz")
        stress_meta_name = self.manifest.get("external_stress_meta")
        if not stress_npz_name or not (self.bundle_dir / stress_npz_name).exists():
            return ExternalStressMatrices(layout_id, None, None, None, {"available": False})
        s_npz = np.load(self.bundle_dir / stress_npz_name, allow_pickle=False)
        s_meta = json.loads((self.bundle_dir / stress_meta_name).read_text(encoding="utf-8"))

        k_key = f"kit_sim__{layout_id}__T_emp_8"
        b_pool_key = f"bratislava__{layout_id}__T_emp_pooled_8"
        b_lopo_key = f"bratislava__{layout_id}__T_emp_lopo_8"
        return ExternalStressMatrices(
            layout_id=layout_id,
            kit_sim_T_emp_8=np.array(s_npz[k_key], dtype=np.float32) if k_key in s_npz else None,
            bratislava_T_emp_pooled_8=(
                np.array(s_npz[b_pool_key], dtype=np.float32) if b_pool_key in s_npz else None
            ),
            bratislava_T_emp_lopo_8=(
                np.array(s_npz[b_lopo_key], dtype=np.float32) if b_lopo_key in s_npz else None
            ),
            metadata=s_meta,
        )


def _regularized_pinv_dipole(L_vent: np.ndarray, rcond: float = 1e-3) -> np.ndarray:
    L = np.asarray(L_vent, dtype=np.float64)
    U, s, Vt = np.linalg.svd(L, full_matrices=False)
    damp = (rcond * float(s[0])) ** 2 if len(s) and s[0] > 0 else 1e-12
    s_inv = s / (s ** 2 + damp)
    return (Vt.T * s_inv[None, :]) @ U.T


def compute_tilted_transfer_matrix(
    T_base: np.ndarray,
    L_strap_vent: np.ndarray,
    L_8_vent: np.ndarray,
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
) -> np.ndarray:
    """Apply lightweight SO(3) 3D heart-tilt perturbation around LPS axes onto a transfer matrix."""
    if rx_deg == 0.0 and ry_deg == 0.0 and rz_deg == 0.0:
        return np.asarray(T_base, dtype=np.float32).copy()
    ax, ay, az = np.radians([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(ax), -np.sin(ax)], [0.0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0.0, np.sin(ay)], [0.0, 1.0, 0.0], [-np.sin(ay), 0.0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ Ry @ Rx
    L_pinv = _regularized_pinv_dipole(L_8_vent)
    delta_T = np.asarray(L_strap_vent, dtype=np.float64) @ (R - np.eye(3)) @ L_pinv
    return (np.asarray(T_base, dtype=np.float64) + delta_T).astype(np.float32)


def project_strap(x8: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Project (8, T) or (N, 8, T) clinical leads through (K, 8) transfer matrix T."""
    arr = np.asarray(x8, dtype=np.float32)
    mat = np.asarray(T, dtype=np.float32)
    if arr.ndim == 2:
        return mat @ arr
    if arr.ndim == 3:
        return np.einsum("kj,njt->nkt", mat, arr)
    raise ValueError(f"Expected 2D or 3D array for x8, got shape {arr.shape}")


def project_reconstructed_8(x8: np.ndarray, T_fwd: np.ndarray, T_inv: np.ndarray) -> np.ndarray:
    """Round-trip Arm C: project 8 clinical leads -> K strap channels -> reconstructed 8 leads."""
    T_eff = np.asarray(T_inv, dtype=np.float32) @ np.asarray(T_fwd, dtype=np.float32)
    return project_strap(x8, T_eff)


def select_single_lead(
    x8: np.ndarray,
    mode: str = "lead_I",
    T_fwd: Optional[np.ndarray] = None,
    channel_idx: Optional[int] = None,
) -> np.ndarray:
    """Extract a 1-channel wearable baseline (Arm D): clinical Lead I or strongest strap channel."""
    arr = np.asarray(x8, dtype=np.float32)
    if mode == "lead_I":
        return arr[0:1, :] if arr.ndim == 2 else arr[:, 0:1, :]
    if mode == "best_strap_ch":
        if T_fwd is None:
            raise ValueError("T_fwd is required when mode='best_strap_ch'")
        y = project_strap(arr, T_fwd)
        idx = 1 if channel_idx is None else int(channel_idx)
        return y[idx : idx + 1, :] if y.ndim == 2 else y[:, idx : idx + 1, :]
    raise ValueError(f"Unknown single-lead mode {mode!r}")


def _decode_format_212(dat_bytes: bytes, n_channels: int = 2) -> np.ndarray:
    if n_channels != 2:
        raise ValueError("MIT-BIH nstdb Format-212 decoder expects 2 interleaved channels.")
    arr = np.frombuffer(dat_bytes, dtype=np.uint8)
    n_triplets = len(arr) // 3
    triplets = arr[: n_triplets * 3].reshape(-1, 3).astype(np.int32)
    b0, b1, b2 = triplets[:, 0], triplets[:, 1], triplets[:, 2]
    s0 = b0 | ((b1 & 0x0F) << 8)
    s1 = b2 | ((b1 & 0xF0) << 4)
    s0 = np.where(s0 >= 2048, s0 - 4096, s0)
    s1 = np.where(s1 >= 2048, s1 - 4096, s1)
    return np.column_stack([s0, s1]).astype(np.float64)


def _parse_wfdb_header(hea_text: str) -> Tuple[int, List[int], List[int]]:
    lines = [ln.strip() for ln in hea_text.splitlines() if ln.strip() and not ln.startswith("#")]
    top = lines[0].split()
    fs = int(float(top[2]))
    first_vals = [int(ln.split()[5]) for ln in lines[1:]]
    checksums = [int(ln.split()[6]) for ln in lines[1:]]
    return fs, first_vals, checksums


def ensure_nstdb_files(
    nstdb_dir: Path | str = DEFAULT_NSTDB_DIR,
    auto_download: bool = True,
) -> Path:
    """Ensure MIT-BIH nstdb bw/ma/em (.hea/.dat) exist locally, downloading atomically if missing."""
    data_dir = Path(nstdb_dir)
    missing: List[Tuple[str, Path]] = []
    for rec in NSTDB_RECORDS:
        for ext in ("hea", "dat"):
            dest = data_dir / f"{rec}.{ext}"
            if not (dest.exists() and dest.stat().st_size > 0):
                missing.append((f"{rec}.{ext}", dest))

    if not missing:
        return data_dir

    offline = os.environ.get("ECG_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    if not auto_download or offline:
        missing_str = ", ".join(name for name, _ in missing)
        raise FileNotFoundError(
            f"MIT-BIH nstdb files missing in {data_dir} ({missing_str}). "
            "Run 'python setup_assets.py --sim' with network access to download them."
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    for fname, dest in missing:
        url = f"{NSTDB_BASE_URL}/{fname}"
        tmp_path = dest.with_name(dest.name + ".tmp")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_HTTP_USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
            tmp_path.replace(dest)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return data_dir


class NSTDBPadNoiseInjector:
    """Fast MIT-BIH nstdb injector supporting per-pad pre-referencing and per-channel noise."""

    def __init__(
        self,
        nstdb_dir: Path | str = DEFAULT_NSTDB_DIR,
        auto_download: bool = True,
    ) -> None:
        self.nstdb_dir = ensure_nstdb_files(nstdb_dir, auto_download=auto_download)
        self.tracks_360: Dict[str, np.ndarray] = {}
        self._resampled_cache: Dict[int, Dict[str, np.ndarray]] = {}

        for rec in NSTDB_RECORDS:
            hea_path = self.nstdb_dir / f"{rec}.hea"
            dat_path = self.nstdb_dir / f"{rec}.dat"
            if not hea_path.exists() or not dat_path.exists():
                raise FileNotFoundError(
                    f"MIT-BIH nstdb files missing in {self.nstdb_dir}; expected {rec}.hea/.dat."
                )
            fs, first_vals, checksums = _parse_wfdb_header(hea_path.read_text(encoding="utf-8"))
            if fs != NSTDB_NATIVE_FS:
                raise ValueError(f"Expected 360 Hz nstdb track, got {fs} Hz for {rec}")
            raw = _decode_format_212(dat_path.read_bytes(), n_channels=2)
            assert int(raw[0, 0]) == first_vals[0] and int(raw[0, 1]) == first_vals[1]
            for ch in range(2):
                cs = int(np.int16(np.sum(raw[:, ch].astype(np.int64))))
                assert cs == checksums[ch]
            raw = raw - raw.mean(axis=0, keepdims=True)
            raw = raw / np.maximum(raw.std(axis=0, keepdims=True), 1e-12)
            self.tracks_360[rec] = raw

    def _get_tracks_at_fs(self, fs: int) -> Dict[str, np.ndarray]:
        fs_int = int(round(fs))
        if fs_int in self._resampled_cache:
            return self._resampled_cache[fs_int]
        if fs_int == NSTDB_NATIVE_FS:
            self._resampled_cache[fs_int] = {k: v.astype(np.float32) for k, v in self.tracks_360.items()}
            return self._resampled_cache[fs_int]
        rs: Dict[str, np.ndarray] = {}
        for rec, tr in self.tracks_360.items():
            cols = [resample_poly(tr[:, c], fs_int, NSTDB_NATIVE_FS) for c in range(tr.shape[1])]
            mat = np.column_stack(cols)
            mat = mat - mat.mean(axis=0, keepdims=True)
            mat = mat / np.maximum(mat.std(axis=0, keepdims=True), 1e-12)
            rs[rec] = mat.astype(np.float32)
        self._resampled_cache[fs_int] = rs
        return rs

    def sample_raw_tracks(
        self,
        n_rows: int,
        n_samples: int,
        fs: int,
        weights: Optional[Dict[str, float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Sample (n_rows, n_samples) zero-mean blended (bw, ma, em) noise normalized to unit RMS."""
        if rng is None:
            rng = np.random.default_rng()
        if weights is None:
            weights = {"bw": 1.0, "ma": 1.0, "em": 1.0}
        tracks = self._get_tracks_at_fs(fs)
        out = np.zeros((n_rows, n_samples), dtype=np.float32)
        for rec, w in weights.items():
            if w <= 0.0:
                continue
            tr = tracks[rec]
            max_start = tr.shape[0] - n_samples - 1
            if max_start <= 0:
                raise ValueError(f"Requested {n_samples} samples exceeds nstdb length {tr.shape[0]}")
            for r in range(n_rows):
                col = int(rng.integers(0, tr.shape[1]))
                start = int(rng.integers(0, max_start))
                seg = tr[start : start + n_samples, col]
                out[r] += float(w) * (seg - seg.mean())
        rms = np.maximum(np.sqrt(np.mean(out ** 2, axis=1, keepdims=True)), 1e-8)
        return (out / rms).astype(np.float32)

    def add_per_pad_noise(
        self,
        y_clean: np.ndarray,
        R_ref: np.ndarray,
        fs: int,
        snr_db: float,
        weights: Optional[Dict[str, float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Add physically correlated pre-referencing electrode-pad noise (R_ref @ N_pad).

        Calibrates pad noise RMS so that a 2-pad difference (std factor sqrt(2)) produces
        ``snr_db`` relative to the recording's median channel RMS, preserving shared-pad
        cross-channel correlation and relative amplitude differences across strap channels.
        """
        y = np.asarray(y_clean, dtype=np.float32)
        R = np.asarray(R_ref, dtype=np.float32)
        n_pads = R.shape[1]
        n_samples = y.shape[-1]
        pad_unit = self.sample_raw_tracks(n_pads, n_samples, fs=fs, weights=weights, rng=rng)

        ch_rms = np.sqrt(np.mean(y ** 2, axis=1))
        med_ch_rms = max(float(np.median(ch_rms)), 1e-6)
        row_norm = np.maximum(float(np.median(np.linalg.norm(R, axis=1))), 1.0)
        pad_noise_rms = (med_ch_rms / row_norm) / (10.0 ** (float(snr_db) / 20.0))
        ch_noise = R @ (pad_unit * np.float32(pad_noise_rms))
        return (y + ch_noise).astype(np.float32)

    def add_per_channel_noise(
        self,
        y_clean: np.ndarray,
        fs: int,
        snr_db: float,
        weights: Optional[Dict[str, float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Add independent per-channel nstdb noise calibrated per channel at snr_db."""
        y = np.asarray(y_clean, dtype=np.float32)
        n_ch, n_samples = y.shape
        unit = self.sample_raw_tracks(n_ch, n_samples, fs=fs, weights=weights, rng=rng)
        sig_rms = np.maximum(np.sqrt(np.mean(y ** 2, axis=1, keepdims=True)), 1e-6)
        noise_rms = sig_rms / (10.0 ** (float(snr_db) / 20.0))
        return (y + unit * noise_rms).astype(np.float32)


@dataclass
class PhysicsAugmentConfig:
    """Configuration for Stage 4 physics-grounded training augmentation."""

    enabled: bool = False
    slip_prob: float = 0.7
    tilt_prob: float = 0.7
    max_tilt_deg: float = 12.0
    gain_prob: float = 0.8
    gain_range: Tuple[float, float] = (0.65, 1.45)
    noise_prob: float = 0.75
    snr_db_range: Tuple[float, float] = (6.0, 24.0)
    noise_mode: str = "per_pad"  # "per_pad" or "per_channel"


class PhysicsAugmentor:
    """Applies slip, SO(3) heart-tilt, global gain jitter, and nstdb noise on the fly."""

    def __init__(
        self,
        layout_data: Optional[LayoutTransferData],
        base_matrix_key: str,
        cfg: PhysicsAugmentConfig,
        noise_injector: Optional[NSTDBPadNoiseInjector] = None,
        fs: int = 100,
    ) -> None:
        self.layout_data = layout_data
        self.base_matrix_key = base_matrix_key
        self.cfg = cfg
        self.noise_injector = noise_injector
        self.fs = int(fs)
        self._slip_names = list(layout_data.slips.keys()) if layout_data is not None else []
        if self.noise_injector is not None:
            # Pre-warm resampled tracks once before DataLoader workers fork
            self.noise_injector._get_tracks_at_fs(self.fs)

    def transform_sample(
        self,
        x8: np.ndarray,
        rng: np.random.Generator,
        arm: str = "strap",
    ) -> np.ndarray:
        """Transform one (8, T) clinical recording into an augmented strap/clinical sample."""
        if arm == "clinical_8":
            y = np.asarray(x8, dtype=np.float32).copy()
        elif arm == "clinical_lead_I":
            y = select_single_lead(x8, mode="lead_I").copy()
        else:
            assert self.layout_data is not None
            T_base = self.layout_data.get_matrix(self.base_matrix_key)
            T_eff = T_base
            if self.cfg.enabled and self._slip_names and rng.random() < self.cfg.slip_prob:
                sc = self._slip_names[int(rng.integers(0, len(self._slip_names)))]
                T_slip = self.layout_data.slips[sc].get(self.base_matrix_key, T_base)
                u = float(rng.uniform(0.0, 1.0))
                T_eff = ((1.0 - u) * T_base + u * T_slip).astype(np.float32)

            if self.cfg.enabled and rng.random() < self.cfg.tilt_prob:
                lim = float(self.cfg.max_tilt_deg)
                rx, ry, rz = rng.uniform(-lim, lim, size=3)
                T_eff = compute_tilted_transfer_matrix(
                    T_eff,
                    self.layout_data.L_strap_vent,
                    self.layout_data.L_8_vent,
                    rx_deg=float(rx),
                    ry_deg=float(ry),
                    rz_deg=float(rz),
                )

            if arm == "strap":
                y = project_strap(x8, T_eff)
            elif arm == "reconstructed_8":
                T_inv = self.layout_data.get_inverse_matrix("T_probes_strap_to_8")
                y = project_reconstructed_8(x8, T_eff, T_inv)
            elif arm == "best_strap_ch":
                y = select_single_lead(x8, mode="best_strap_ch", T_fwd=T_eff)
            else:
                raise ValueError(f"Unsupported arm {arm!r}")

        if not self.cfg.enabled:
            return y

        if rng.random() < self.cfg.gain_prob:
            g = float(rng.uniform(self.cfg.gain_range[0], self.cfg.gain_range[1]))
            y = y * np.float32(g)

        if self.noise_injector is not None and rng.random() < self.cfg.noise_prob:
            snr_db = float(rng.uniform(self.cfg.snr_db_range[0], self.cfg.snr_db_range[1]))
            if self.cfg.noise_mode == "per_pad" and arm == "strap" and self.layout_data is not None:
                y = self.noise_injector.add_per_pad_noise(
                    y, self.layout_data.R_ref, fs=self.fs, snr_db=snr_db, rng=rng
                )
            else:
                y = self.noise_injector.add_per_channel_noise(
                    y, fs=self.fs, snr_db=snr_db, rng=rng
                )
        return y.astype(np.float32)
