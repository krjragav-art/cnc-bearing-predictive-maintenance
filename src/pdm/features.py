"""Time-domain, FFT spectral, and Hilbert envelope feature extraction."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis, skew

from .signals import BearingSpec, bearing_fault_frequencies

FEATURE_NAMES: tuple[str, ...] = (
    "rms",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "shape_factor",
    "impulse_factor",
    "clearance_factor",
    "fft_shaft_1x",
    "fft_shaft_2x",
    "fft_high_band_rms",
    "fft_spectral_centroid_hz",
    "fft_spectral_entropy",
    "env_rms",
    "env_shaft_1x",
    "env_bpfo_1x",
    "env_bpfo_2x",
    "env_bpfi_1x",
    "env_bpfi_2x",
    "env_bsf_1x",
    "env_bsf_2x",
    "env_ftf_1x",
    "env_bpfo_snr",
    "env_bpfi_snr",
    "env_bsf_snr",
)


def compute_fft(
    signal: np.ndarray,
    fs_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hann-windowed single-sided amplitude spectrum (Hz, amplitude)."""
    x = np.asarray(signal, dtype=float)
    n = len(x)
    if n < 8:
        raise ValueError("Signal must contain at least 8 samples for FFT.")

    x_centered = x - np.mean(x)
    window = np.hanning(n)
    coherent_gain = float(np.sum(window)) / 2.0
    spectrum = np.fft.rfft(x_centered * window)
    mags = np.abs(spectrum) / max(coherent_gain, 1e-12)
    mags[0] *= 0.5
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    return freqs, mags


def compute_hilbert_envelope(
    signal: np.ndarray,
    fs_hz: float,
    bandpass_hz: tuple[float, float] = (1500.0, 7500.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bandpass-filter structural resonance and compute Hilbert envelope spectrum.

    Returns (env_freqs_hz, env_magnitudes, envelope_time).
    """
    x = np.asarray(signal, dtype=float)
    x_centered = x - np.mean(x)

    nyquist = 0.5 * fs_hz
    low_hz = max(200.0, min(bandpass_hz[0], 0.30 * nyquist))
    high_hz = min(bandpass_hz[1], 0.90 * nyquist)

    if high_hz > low_hz + 100.0 and len(x_centered) > 32:
        sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=fs_hz, output="sos")
        filtered = sosfiltfilt(sos, x_centered)
    else:
        filtered = x_centered

    analytic = hilbert(filtered)
    envelope_time = np.abs(analytic)
    env_freqs, env_mags = compute_fft(envelope_time, fs_hz)
    return env_freqs, env_mags, envelope_time


def _band_peak(
    freqs: np.ndarray,
    mags: np.ndarray,
    target_hz: float,
    rel_tol: float = 0.04,
    min_tol_hz: float = 3.0,
) -> float:
    """Return peak magnitude within [target - tol, target + tol]."""
    tol = max(min_tol_hz, target_hz * rel_tol)
    mask = (freqs >= max(0.5, target_hz - tol)) & (freqs <= target_hz + tol)
    if not np.any(mask):
        return 0.0
    return float(np.max(mags[mask]))


def extract_features(
    signal: np.ndarray,
    fs_hz: float = 20000.0,
    rpm: float = 1800.0,
    bearing: BearingSpec | str = "skf_6205",
) -> dict[str, float]:
    """Extract time-domain, FFT, and Hilbert envelope features for bearing diagnostics."""
    x = np.asarray(signal, dtype=float)
    abs_x = np.abs(x)
    eps = 1e-12

    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(abs_x))
    peak_to_peak = float(np.max(x) - np.min(x))
    mean_abs = float(np.mean(abs_x)) + eps
    mean_sqrt_abs = float((np.mean(np.sqrt(abs_x))) ** 2) + eps

    crest_factor = peak / (rms + eps)
    kurt = float(kurtosis(x, fisher=False))
    skew_val = float(skew(x))
    shape_factor = rms / mean_abs
    impulse_factor = peak / mean_abs
    clearance_factor = peak / mean_sqrt_abs

    freqs, mags = compute_fft(x, fs_hz)
    bearing_freqs = bearing_fault_frequencies(bearing, rpm)

    fft_shaft_1x = _band_peak(freqs, mags, bearing_freqs.shaft_hz)
    fft_shaft_2x = _band_peak(freqs, mags, 2.0 * bearing_freqs.shaft_hz)

    high_mask = (freqs >= 1500.0) & (freqs <= min(6500.0, 0.48 * fs_hz))
    fft_high_band_rms = (
        float(np.sqrt(np.mean(mags[high_mask] ** 2))) if np.any(high_mask) else 0.0
    )

    mag_sum = float(np.sum(mags)) + eps
    fft_spectral_centroid_hz = float(np.sum(freqs * mags) / mag_sum)
    psd = mags ** 2
    psd_norm = psd / (float(np.sum(psd)) + eps)
    fft_spectral_entropy = float(-np.sum(psd_norm * np.log2(psd_norm + eps)))

    env_freqs, env_mags, env_time = compute_hilbert_envelope(x, fs_hz)
    env_rms = float(np.sqrt(np.mean((env_time - np.mean(env_time)) ** 2)))

    env_shaft_1x = _band_peak(env_freqs, env_mags, bearing_freqs.shaft_hz)
    env_bpfo_1x = _band_peak(env_freqs, env_mags, bearing_freqs.bpfo_hz)
    env_bpfo_2x = _band_peak(env_freqs, env_mags, 2.0 * bearing_freqs.bpfo_hz)
    env_bpfi_1x = _band_peak(env_freqs, env_mags, bearing_freqs.bpfi_hz)
    env_bpfi_2x = _band_peak(env_freqs, env_mags, 2.0 * bearing_freqs.bpfi_hz)
    env_bsf_1x = _band_peak(env_freqs, env_mags, bearing_freqs.bsf_hz)
    env_bsf_2x = _band_peak(env_freqs, env_mags, 2.0 * bearing_freqs.bsf_hz)
    env_ftf_1x = _band_peak(env_freqs, env_mags, bearing_freqs.ftf_hz)

    # Local envelope noise floor (excluding DC below 4 Hz) up to 5 * BPFI
    band_limit = min(0.45 * fs_hz, max(800.0, 4.5 * bearing_freqs.bpfi_hz))
    floor_mask = (env_freqs >= 4.0) & (env_freqs <= band_limit)
    env_noise_floor = float(np.median(env_mags[floor_mask])) + 1e-6 if np.any(floor_mask) else 1e-6

    env_bpfo_snr = env_bpfo_1x / env_noise_floor
    env_bpfi_snr = env_bpfi_1x / env_noise_floor
    env_bsf_snr = max(env_bsf_1x, env_bsf_2x) / env_noise_floor

    return {
        "rms": rms,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
        "kurtosis": kurt,
        "skewness": skew_val,
        "shape_factor": shape_factor,
        "impulse_factor": impulse_factor,
        "clearance_factor": clearance_factor,
        "fft_shaft_1x": fft_shaft_1x,
        "fft_shaft_2x": fft_shaft_2x,
        "fft_high_band_rms": fft_high_band_rms,
        "fft_spectral_centroid_hz": fft_spectral_centroid_hz,
        "fft_spectral_entropy": fft_spectral_entropy,
        "env_rms": env_rms,
        "env_shaft_1x": env_shaft_1x,
        "env_bpfo_1x": env_bpfo_1x,
        "env_bpfo_2x": env_bpfo_2x,
        "env_bpfi_1x": env_bpfi_1x,
        "env_bpfi_2x": env_bpfi_2x,
        "env_bsf_1x": env_bsf_1x,
        "env_bsf_2x": env_bsf_2x,
        "env_ftf_1x": env_ftf_1x,
        "env_bpfo_snr": env_bpfo_snr,
        "env_bpfi_snr": env_bpfi_snr,
        "env_bsf_snr": env_bsf_snr,
    }


def extract_feature_vector(
    signal: np.ndarray,
    fs_hz: float = 20000.0,
    rpm: float = 1800.0,
    bearing: BearingSpec | str = "skf_6205",
) -> np.ndarray:
    """Return ordered 1D feature vector aligned with FEATURE_NAMES."""
    feat_dict = extract_features(signal, fs_hz=fs_hz, rpm=rpm, bearing=bearing)
    return np.array([feat_dict[name] for name in FEATURE_NAMES], dtype=float)
