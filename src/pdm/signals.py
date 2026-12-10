"""Bearing kinematics, physics-based vibration synthesis, and CSV loader."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

FaultType = Literal[
    "healthy",
    "outer_race_fault",
    "inner_race_fault",
    "ball_fault",
]

FAULT_CLASSES: tuple[FaultType, ...] = (
    "healthy",
    "outer_race_fault",
    "inner_race_fault",
    "ball_fault",
)


@dataclass(frozen=True)
class BearingSpec:
    """Rolling-element bearing geometric and structural resonance parameters."""

    key: str
    name: str
    n_balls: int
    ball_diameter_mm: float
    pitch_diameter_mm: float
    contact_angle_deg: float
    resonance_freq_hz: float


BEARING_CATALOG: dict[str, BearingSpec] = {
    "skf_6205": BearingSpec(
        key="skf_6205",
        name="SKF 6205-2RS (Deep-Groove Spindle Bearing)",
        n_balls=9,
        ball_diameter_mm=7.94,
        pitch_diameter_mm=39.04,
        contact_angle_deg=0.0,
        resonance_freq_hz=3400.0,
    ),
    "rexnord_za2115": BearingSpec(
        key="rexnord_za2115",
        name="Rexnord ZA-2115 (NASA IMS Benchmark Geometry)",
        n_balls=16,
        ball_diameter_mm=8.407,
        pitch_diameter_mm=71.501,
        contact_angle_deg=15.17,
        resonance_freq_hz=3800.0,
    ),
    "cnc_7008c": BearingSpec(
        key="cnc_7008c",
        name="7008C Angular-Contact High-Speed CNC Bearing",
        n_balls=18,
        ball_diameter_mm=7.938,
        pitch_diameter_mm=54.0,
        contact_angle_deg=15.0,
        resonance_freq_hz=4200.0,
    ),
}


@dataclass(frozen=True)
class BearingFaultFrequencies:
    """Analytical kinematic fault frequencies (Hz) for a given shaft RPM."""

    shaft_hz: float
    bpfo_hz: float
    bpfi_hz: float
    bsf_hz: float
    ftf_hz: float


def get_bearing(bearing: BearingSpec | str = "skf_6205") -> BearingSpec:
    """Resolve a BearingSpec instance from a catalog key or pass-through."""
    if isinstance(bearing, BearingSpec):
        return bearing
    if bearing not in BEARING_CATALOG:
        valid = ", ".join(sorted(BEARING_CATALOG))
        raise ValueError(f"Unknown bearing '{bearing}'. Valid options: {valid}")
    return BEARING_CATALOG[bearing]


def bearing_fault_frequencies(
    bearing: BearingSpec | str,
    rpm: float,
) -> BearingFaultFrequencies:
    """Compute exact kinematic bearing characteristic frequencies in Hz."""
    if rpm <= 0.0:
        raise ValueError("Spindle RPM must be positive.")
    spec = get_bearing(bearing)
    f_r = rpm / 60.0
    alpha_rad = math.radians(spec.contact_angle_deg)
    ratio = (spec.ball_diameter_mm / spec.pitch_diameter_mm) * math.cos(alpha_rad)

    bpfo = 0.5 * spec.n_balls * f_r * (1.0 - ratio)
    bpfi = 0.5 * spec.n_balls * f_r * (1.0 + ratio)
    bsf = (spec.pitch_diameter_mm / (2.0 * spec.ball_diameter_mm)) * f_r * (
        1.0 - ratio ** 2
    )
    ftf = 0.5 * f_r * (1.0 - ratio)

    return BearingFaultFrequencies(
        shaft_hz=f_r,
        bpfo_hz=bpfo,
        bpfi_hz=bpfi,
        bsf_hz=bsf,
        ftf_hz=ftf,
    )


def generate_vibration_signal(
    fault_type: FaultType = "healthy",
    rpm: float = 1800.0,
    severity: float = 0.65,
    fs_hz: float = 20000.0,
    duration_s: float = 1.0,
    bearing: BearingSpec | str = "skf_6205",
    flutes: int = 4,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a realistic CNC spindle accelerometer signal (time_s, acc_g)."""
    if fault_type not in FAULT_CLASSES:
        raise ValueError(f"Unknown fault_type '{fault_type}'. Expected one of {FAULT_CLASSES}.")
    if fs_hz < 2000.0:
        raise ValueError("Sampling frequency fs_hz must be at least 2000 Hz.")
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive.")

    rng = np.random.default_rng(seed)
    spec = get_bearing(bearing)
    freqs = bearing_fault_frequencies(spec, rpm)

    n_samples = int(round(fs_hz * duration_s))
    t = np.arange(n_samples, dtype=float) / fs_hz

    # Baseline CNC spindle synchronous harmonics + tooth-pass cutting harmonic + broadband noise
    f_r = freqs.shaft_hz
    f_tooth = flutes * f_r
    phase_1 = rng.uniform(0.0, 2.0 * np.pi)
    phase_2 = rng.uniform(0.0, 2.0 * np.pi)
    phase_t = rng.uniform(0.0, 2.0 * np.pi)

    signal = (
        0.045 * np.sin(2.0 * np.pi * f_r * t + phase_1)
        + 0.018 * np.sin(2.0 * np.pi * 2.0 * f_r * t + phase_2)
        + 0.022 * np.sin(2.0 * np.pi * f_tooth * t + phase_t)
        + rng.normal(0.0, 0.032, size=n_samples)
    )

    sev = float(np.clip(severity, 0.0, 1.2))
    if fault_type != "healthy" and sev > 0.02:
        if fault_type == "outer_race_fault":
            impact_freq = freqs.bpfo_hz
            mod_signal = np.ones_like(t)
        elif fault_type == "inner_race_fault":
            impact_freq = freqs.bpfi_hz
            # Rotating inner race moves spall through radial load zone once per revolution
            mod_signal = 1.0 + 0.58 * np.cos(2.0 * np.pi * f_r * t + rng.uniform(0.0, np.pi))
        else:  # ball_fault
            impact_freq = 2.0 * freqs.bsf_hz
            # Ball impacts both races, modulated by cage orbital frequency (FTF)
            mod_signal = 1.0 + 0.45 * np.cos(
                2.0 * np.pi * freqs.ftf_hz * t + rng.uniform(0.0, np.pi)
            )

        period_s = 1.0 / impact_freq
        first_offset = rng.uniform(0.0, period_s)
        impact_times = np.arange(first_offset, duration_s, period_s)
        # Small realistic slip / roller speed jitter (up to ~1.2% of period)
        jitter = rng.normal(0.0, 0.008 * period_s, size=len(impact_times))
        impact_times = np.clip(impact_times + jitter, 0.0, duration_s - 1.0 / fs_hz)
        impact_indices = np.round(impact_times * fs_hz).astype(int)
        impact_indices = impact_indices[(impact_indices >= 0) & (impact_indices < n_samples)]

        impulses = np.zeros(n_samples, dtype=float)
        amp_scale = 0.25 + 2.4 * (sev ** 1.25)
        random_pulse_var = rng.uniform(0.85, 1.15, size=len(impact_indices))
        impulses[impact_indices] += amp_scale * mod_signal[impact_indices] * random_pulse_var

        # Damped structural resonance impulse response (8 ms kernel)
        kernel_len = max(32, int(round(0.008 * fs_hz)))
        tau = np.arange(kernel_len, dtype=float) / fs_hz
        omega_n = 2.0 * np.pi * spec.resonance_freq_hz
        damping_ratio = 0.045
        kernel = np.exp(-damping_ratio * omega_n * tau) * np.sin(omega_n * tau)

        fault_component = np.convolve(impulses, kernel, mode="full")[:n_samples]
        signal += fault_component

    return t, signal


@dataclass(frozen=True)
class DegradationStep:
    """Single lifecycle observation in a run-to-failure trajectory."""

    step_index: int
    elapsed_hours: float
    true_rul_hours: float
    true_fault: FaultType
    severity: float
    bearing_temp_c: float
    time_s: np.ndarray
    acc_g: np.ndarray


def generate_degradation_trajectory(
    target_fault: FaultType = "outer_race_fault",
    total_life_hours: float = 240.0,
    n_steps: int = 80,
    rpm: float = 1800.0,
    fs_hz: float = 20000.0,
    duration_s: float = 0.5,
    bearing: BearingSpec | str = "skf_6205",
    seed: int | None = 42,
) -> list[DegradationStep]:
    """Generate a realistic run-to-failure bearing degradation sequence."""
    if target_fault == "healthy":
        raise ValueError("target_fault for degradation trajectory must be a fault mode.")
    rng = np.random.default_rng(seed)

    # Healthy baseline up to onset_frac, then Weibull-like damage growth to failure
    onset_frac = float(rng.uniform(0.32, 0.48))
    exponent = float(rng.uniform(1.8, 2.6))
    ambient_temp = 26.0

    steps: list[DegradationStep] = []
    for idx in range(n_steps):
        frac = idx / max(1, n_steps - 1)
        elapsed_h = frac * total_life_hours
        rul_h = max(0.0, total_life_hours - elapsed_h)

        if frac < onset_frac:
            sev = 0.0
            step_fault: FaultType = "healthy"
        else:
            progress = (frac - onset_frac) / max(1e-6, 1.0 - onset_frac)
            sev = float(np.clip(0.08 + 0.92 * (progress ** exponent), 0.0, 1.0))
            step_fault = target_fault if sev >= 0.12 else "healthy"

        # Bearing temperature rises smoothly with friction/damage severity
        temp_c = ambient_temp + 12.0 + 28.0 * (sev ** 1.3) + float(rng.normal(0.0, 0.5))
        step_seed = int(rng.integers(0, 2**31 - 1))
        t_s, acc_g = generate_vibration_signal(
            fault_type=step_fault,
            rpm=rpm,
            severity=sev,
            fs_hz=fs_hz,
            duration_s=duration_s,
            bearing=bearing,
            seed=step_seed,
        )
        steps.append(
            DegradationStep(
                step_index=idx,
                elapsed_hours=round(elapsed_h, 2),
                true_rul_hours=round(rul_h, 2),
                true_fault=step_fault,
                severity=round(sev, 4),
                bearing_temp_c=round(temp_c, 2),
                time_s=t_s,
                acc_g=acc_g,
            )
        )

    return steps


def load_vibration_csv(
    csv_path: str | Path,
    default_fs_hz: float = 20000.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Load vibration samples from a CSV file (single-column or time+signal)."""
    path = Path(csv_path)
    df = pd.read_csv(path)

    # Handle headerless numeric CSVs gracefully
    if all(_is_float_string(col) for col in df.columns):
        df = pd.read_csv(path, header=None)
        if df.shape[1] == 1:
            acc = df.iloc[:, 0].to_numpy(dtype=float)
            fs_hz = default_fs_hz
            time_s = np.arange(len(acc), dtype=float) / fs_hz
            return time_s, acc, fs_hz
        time_col = df.iloc[:, 0].to_numpy(dtype=float)
        acc = df.iloc[:, 1].to_numpy(dtype=float)
        dt = float(np.median(np.diff(time_col)))
        fs_hz = 1.0 / dt if dt > 0 else default_fs_hz
        return time_col, acc, fs_hz

    lower_map = {str(c).strip().lower(): c for c in df.columns}
    acc_col = None
    for candidate in ("acc_g", "acc", "vibration", "signal", "ch1", "amplitude"):
        if candidate in lower_map:
            acc_col = lower_map[candidate]
            break
    if acc_col is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            raise ValueError(f"No numeric vibration column found in {path}.")
        acc_col = numeric_cols[-1]

    acc = df[acc_col].to_numpy(dtype=float)
    time_col_name = None
    for candidate in ("time_s", "time", "t"):
        if candidate in lower_map:
            time_col_name = lower_map[candidate]
            break

    if time_col_name is not None and len(df) > 1:
        time_s = df[time_col_name].to_numpy(dtype=float)
        dt = float(np.median(np.diff(time_s)))
        fs_hz = 1.0 / dt if dt > 0 else default_fs_hz
    else:
        fs_hz = default_fs_hz
        time_s = np.arange(len(acc), dtype=float) / fs_hz

    return time_s, acc, fs_hz


def _is_float_string(val: object) -> bool:
    try:
        float(str(val))
        return True
    except ValueError:
        return False
