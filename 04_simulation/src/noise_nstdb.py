"""MIT-BIH Noise Stress Test Database (nstdb) downloader, Format-212 decoder, and SNR mixer."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple
import urllib.request

import numpy as np
from scipy.signal import resample_poly


NSTDB_BASE_URL = "https://physionet.org/files/nstdb/1.0.0"
NSTDB_NATIVE_FS = 360
NSTDB_DEFAULT_RECORDS: Tuple[str, ...] = ("bw", "ma", "em")


def decode_format_212(dat_bytes: bytes, n_channels: int = 2) -> np.ndarray:
    """Decode WFDB Format-212 packed 12-bit signed integer pairs into shape (N_samples, n_channels)."""
    if n_channels != 2:
        raise ValueError("MIT-BIH nstdb Format-212 decoder expects 2 interleaved channels.")
    arr = np.frombuffer(dat_bytes, dtype=np.uint8)
    n_triplets = len(arr) // 3
    triplets = arr[: n_triplets * 3].reshape(-1, 3).astype(np.int32)

    b0 = triplets[:, 0]
    b1 = triplets[:, 1]
    b2 = triplets[:, 2]

    s0 = b0 | ((b1 & 0x0F) << 8)
    s1 = b2 | ((b1 & 0xF0) << 4)
    s0 = np.where(s0 >= 2048, s0 - 4096, s0)
    s1 = np.where(s1 >= 2048, s1 - 4096, s1)
    return np.column_stack([s0, s1]).astype(np.float64)


def parse_wfdb_header_first_samples(hea_text: str) -> Tuple[int, list[int], list[int]]:
    """Return (sampling_freq_hz, first_sample_values, checksums_16bit) from a .hea text."""
    lines = [ln.strip() for ln in hea_text.splitlines() if ln.strip() and not ln.startswith("#")]
    top = lines[0].split()
    fs = int(float(top[2]))
    first_vals = [int(ln.split()[5]) for ln in lines[1:]]
    checksums = [int(ln.split()[6]) for ln in lines[1:]]
    return fs, first_vals, checksums


def ensure_nstdb_files(data_dir: str | Path) -> Path:
    """Download bw, ma, em (.hea and .dat) from PhysioNet nstdb v1.0.0 if not cached locally."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for rec in NSTDB_DEFAULT_RECORDS:
        for ext in ("hea", "dat"):
            dest = data_dir / f"{rec}.{ext}"
            if dest.exists() and dest.stat().st_size > 0:
                continue
            url = f"{NSTDB_BASE_URL}/{rec}.{ext}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
    return data_dir


class NSTDBNoiseGenerator:
    """Applies calibrated real MIT-BIH nstdb noise (bw, ma, em) with strict clean/OFF mode."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = ensure_nstdb_files(data_dir)
        self.tracks: Dict[str, np.ndarray] = {}
        self.fs_native: int = NSTDB_NATIVE_FS
        self.header_first_samples: Dict[str, list[int]] = {}

        for rec in NSTDB_DEFAULT_RECORDS:
            hea_text = (self.data_dir / f"{rec}.hea").read_text(encoding="utf-8")
            fs, first_vals, checksums = parse_wfdb_header_first_samples(hea_text)
            self.fs_native = fs
            self.header_first_samples[rec] = first_vals

            raw = decode_format_212((self.data_dir / f"{rec}.dat").read_bytes(), n_channels=2)
            assert int(raw[0, 0]) == first_vals[0] and int(raw[0, 1]) == first_vals[1], (
                f"First-sample mismatch on {rec}: decoded {raw[0].tolist()} vs {first_vals}"
            )
            for ch in range(2):
                cs = int(np.int16(np.sum(raw[:, ch].astype(np.int64))))
                assert cs == checksums[ch], f"16-bit checksum mismatch on {rec} ch{ch}: {cs} vs {checksums[ch]}"
            # Zero-mean and unit-RMS normalize each track channel for reproducible SNR mixing
            raw = raw - raw.mean(axis=0, keepdims=True)
            raw = raw / np.maximum(raw.std(axis=0, keepdims=True), 1e-12)
            self.tracks[rec] = raw

    def sample_noise_segment(
        self,
        n_channels: int,
        n_samples: int,
        fs: float = 500.0,
        weights: Optional[Dict[str, float]] = None,
        seed: int = 0,
    ) -> np.ndarray:
        """Draw multi-channel blended (bw, ma, em) noise segment resampled to fs."""
        if weights is None:
            weights = {"bw": 1.0, "ma": 1.0, "em": 1.0}

        fs_int = int(round(fs))
        native_needed = int(np.ceil(n_samples * self.fs_native / fs_int)) + 32
        rng = np.random.default_rng(seed)

        blended = np.zeros((n_channels, n_samples), dtype=np.float64)
        for rec, w in weights.items():
            if w <= 0.0:
                continue
            track = self.tracks[rec]
            max_start = track.shape[0] - native_needed - 1
            for ch in range(n_channels):
                col = int(rng.integers(0, track.shape[1]))
                start = int(rng.integers(0, max_start))
                seg_native = track[start : start + native_needed, col]
                if fs_int != self.fs_native:
                    seg_rs = resample_poly(seg_native, fs_int, self.fs_native)[:n_samples]
                else:
                    seg_rs = seg_native[:n_samples]
                seg_rs = seg_rs - seg_rs.mean()
                blended[ch] += float(w) * seg_rs

        return blended

    def apply_noise(
        self,
        ecg: np.ndarray,
        fs: float = 500.0,
        clean: bool = True,
        snr_db: float = 12.0,
        weights: Optional[Dict[str, float]] = None,
        seed: int = 0,
        reference_rms: Optional[float] = None,
    ) -> np.ndarray:
        """Return clean ECG unchanged when clean=True, or add calibrated nstdb noise at snr_db."""
        if clean:
            return ecg.copy()

        ecg = np.asarray(ecg, dtype=np.float64)
        was_1d = ecg.ndim == 1
        sig = ecg[None, :] if was_1d else ecg
        n_channels, n_samples = sig.shape

        noise = self.sample_noise_segment(
            n_channels=n_channels, n_samples=n_samples, fs=fs, weights=weights, seed=seed
        )
        noise_rms = np.maximum(np.sqrt(np.mean(noise ** 2, axis=1, keepdims=True)), 1e-12)

        if reference_rms is not None:
            sig_rms = np.full((n_channels, 1), float(reference_rms), dtype=np.float64)
        else:
            sig_rms = np.maximum(np.sqrt(np.mean(sig ** 2, axis=1, keepdims=True)), 1e-12)

        target_noise_rms = sig_rms / (10.0 ** (float(snr_db) / 20.0))
        scaled_noise = noise * (target_noise_rms / noise_rms)
        noisy = sig + scaled_noise
        return noisy[0] if was_1d else noisy
