"""Unit and integration tests for CNC Spindle & Bearing Predictive Maintenance."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pdm.features import FEATURE_NAMES, compute_hilbert_envelope, extract_features
from pdm.model import load_bundle, save_bundle, train_pdm_models
from pdm.signals import (
    BEARING_CATALOG,
    bearing_fault_frequencies,
    generate_degradation_trajectory,
    generate_vibration_signal,
    load_vibration_csv,
)
from pdm.telemetry import generate_telemetry_packet


def test_bearing_kinematic_frequencies_sum_identity() -> None:
    """Verify exact kinematic identity: BPFO + BPFI == N_balls * f_shaft."""
    for key, spec in BEARING_CATALOG.items():
        rpm = 1800.0
        freqs = bearing_fault_frequencies(key, rpm)
        assert math.isclose(freqs.shaft_hz, 30.0, rel_tol=1e-9)
        assert math.isclose(freqs.bpfo_hz + freqs.bpfi_hz, spec.n_balls * freqs.shaft_hz, rel_tol=1e-9)
        assert freqs.ftf_hz < freqs.shaft_hz < freqs.bpfo_hz < freqs.bpfi_hz


def test_hilbert_envelope_exposes_outer_and_inner_race_faults() -> None:
    """Hilbert envelope demodulation must peak at BPFO for outer and BPFI for inner faults."""
    rpm = 1800.0
    fs_hz = 20000.0
    bf = bearing_fault_frequencies("skf_6205", rpm)

    _, sig_outer = generate_vibration_signal(
        "outer_race_fault", rpm=rpm, severity=0.75, fs_hz=fs_hz, duration_s=1.0, seed=10
    )
    feats_outer = extract_features(sig_outer, fs_hz=fs_hz, rpm=rpm, bearing="skf_6205")

    _, sig_inner = generate_vibration_signal(
        "inner_race_fault", rpm=rpm, severity=0.75, fs_hz=fs_hz, duration_s=1.0, seed=11
    )
    feats_inner = extract_features(sig_inner, fs_hz=fs_hz, rpm=rpm, bearing="skf_6205")

    _, sig_healthy = generate_vibration_signal(
        "healthy", rpm=rpm, severity=0.0, fs_hz=fs_hz, duration_s=1.0, seed=12
    )
    feats_healthy = extract_features(sig_healthy, fs_hz=fs_hz, rpm=rpm, bearing="skf_6205")

    assert set(feats_outer.keys()) == set(FEATURE_NAMES)
    assert feats_outer["env_bpfo_1x"] > 2.5 * feats_outer["env_bpfi_1x"]
    assert feats_inner["env_bpfi_1x"] > 2.0 * feats_inner["env_bpfo_1x"]
    assert feats_outer["kurtosis"] > feats_healthy["kurtosis"]
    assert feats_outer["rms"] > feats_healthy["rms"]

    env_f, env_m, _ = compute_hilbert_envelope(sig_outer, fs_hz)
    peak_hz = float(env_f[np.argmax(env_m[env_f > 10.0]) + np.searchsorted(env_f, 10.0, side="right")])
    # Peak should be at 1x or 2x BPFO
    assert min(abs(peak_hz - bf.bpfo_hz), abs(peak_hz - 2.0 * bf.bpfo_hz)) < 6.0


def test_ml_classifier_and_rul_pipeline_accuracy(tmp_path: Path) -> None:
    """Train classifier + RUL model and verify accuracy, serialization, and telemetry."""
    bundle = train_pdm_models(
        bearing_key="skf_6205",
        n_samples_per_class=60,
        n_rul_trajectories=8,
        seed=42,
    )
    assert bundle.metrics.accuracy >= 0.94
    assert bundle.metrics.macro_f1 >= 0.94
    assert bundle.metrics.rul_mae_hours < 45.0

    saved = save_bundle(bundle, tmp_path / "bundle.joblib")
    reloaded = load_bundle(saved)

    _, sig_ball = generate_vibration_signal(
        "ball_fault", rpm=2100.0, severity=0.8, fs_hz=20000.0, duration_s=1.0, seed=99
    )
    pred = reloaded.predict_signal(sig_ball, fs_hz=20000.0, rpm=2100.0)
    assert pred.predicted_fault == "ball_fault"
    assert pred.confidence >= 0.65

    pkt = generate_telemetry_packet(reloaded, sig_ball, rpm=2100.0, bearing_temp_c=66.5)
    parsed = json.loads(pkt.to_json())
    assert parsed["alert_level"] == "CRITICAL"
    assert parsed["predicted_fault"] == "ball_fault"


def test_degradation_trajectory_and_csv_loader(tmp_path: Path) -> None:
    """Verify monotonic degradation lifecycle and CSV loader round-trip."""
    steps = generate_degradation_trajectory(
        target_fault="inner_race_fault", total_life_hours=200.0, n_steps=30, seed=5
    )
    assert len(steps) == 30
    assert steps[0].true_rul_hours == pytest.approx(200.0)
    assert steps[-1].true_rul_hours == pytest.approx(0.0)
    assert steps[-1].severity > steps[0].severity

    csv_file = tmp_path / "sample_vib.csv"
    t_s, acc_g = steps[-1].time_s, steps[-1].acc_g
    np.savetxt(
        csv_file,
        np.column_stack([t_s, acc_g]),
        delimiter=",",
        header="time_s,acc_g",
        comments="",
    )
    t_loaded, acc_loaded, fs_loaded = load_vibration_csv(csv_file)
    assert len(t_loaded) == len(t_s)
    assert np.allclose(acc_loaded, acc_g)
    assert fs_loaded == pytest.approx(20000.0, rel=1e-3)
