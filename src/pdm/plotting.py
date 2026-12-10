"""Publication-quality vibration diagnostics, ML evaluation, and RUL plots."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import compute_fft, compute_hilbert_envelope
from .model import PDMModelBundle, PredictionOutput
from .signals import BearingSpec, bearing_fault_frequencies


def plot_vibration_diagnostics(
    signal: np.ndarray,
    fs_hz: float,
    rpm: float,
    bearing: BearingSpec | str,
    prediction: PredictionOutput,
    title: str | None = None,
) -> plt.Figure:
    """Create a 4-panel bearing vibration diagnostic figure."""
    t_ms = (np.arange(len(signal), dtype=float) / fs_hz) * 1000.0
    freqs, mags = compute_fft(signal, fs_hz)
    env_freqs, env_mags, _ = compute_hilbert_envelope(signal, fs_hz)
    bf = bearing_fault_frequencies(bearing, rpm)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)
    fig.suptitle(
        title
        or (
            f"Spindle Bearing Diagnostics — {prediction.predicted_fault} "
            f"({prediction.confidence * 100:.1f}% conf, Health {prediction.health_index:.1f}%)"
        ),
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Time Waveform (first 150 ms for clarity)
    ax1 = axes[0, 0]
    show_mask = t_ms <= min(150.0, t_ms[-1])
    ax1.plot(t_ms[show_mask], signal[show_mask], color="#1f77b4", lw=0.9)
    ax1.set_title(
        f"Time-Domain Vibration (RMS={prediction.features['rms']:.3f} g, "
        f"Kurtosis={prediction.features['kurtosis']:.2f})"
    )
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Acceleration (g)")
    ax1.grid(True, alpha=0.3)

    # Panel 2: Raw FFT Spectrum
    ax2 = axes[0, 1]
    fft_mask = freqs <= min(5500.0, 0.48 * fs_hz)
    ax2.plot(freqs[fft_mask], mags[fft_mask], color="#ff7f0e", lw=1.0)
    ax2.axvspan(1500, min(5500, 0.48 * fs_hz), color="#ff7f0e", alpha=0.08, label="Resonance Band")
    ax2.set_title("FFT Amplitude Spectrum (Resonance Carrier Band Highlighted)")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Amplitude (g)")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Panel 3: Hilbert Envelope Spectrum with Kinematic Bearing Markers
    ax3 = axes[1, 0]
    env_lim = min(0.45 * fs_hz, max(450.0, 3.2 * bf.bpfi_hz))
    env_mask = (env_freqs >= 2.0) & (env_freqs <= env_lim)
    ax3.plot(env_freqs[env_mask], env_mags[env_mask], color="#2ca02c", lw=1.2)
    markers = [
        ("1x Shaft", bf.shaft_hz, "#7f7f7f"),
        ("BPFO", bf.bpfo_hz, "#d62728"),
        ("BPFI", bf.bpfi_hz, "#9467bd"),
        ("2x BSF", 2.0 * bf.bsf_hz, "#8c564b"),
        ("FTF", bf.ftf_hz, "#17becf"),
    ]
    for label, f_hz, col in markers:
        if f_hz <= env_lim:
            ax3.axvline(f_hz, color=col, ls="--", lw=1.1, alpha=0.85, label=f"{label} ({f_hz:.1f} Hz)")
    ax3.set_title("Hilbert Envelope Demodulation Spectrum")
    ax3.set_xlabel("Fault Modulation Frequency (Hz)")
    ax3.set_ylabel("Envelope Amplitude")
    ax3.legend(loc="upper right", fontsize=8, ncol=2)
    ax3.grid(True, alpha=0.3)

    # Panel 4: Class Probabilities & RUL Summary
    ax4 = axes[1, 1]
    classes = list(prediction.class_probabilities.keys())
    probs = [prediction.class_probabilities[c] * 100.0 for c in classes]
    colors = [
        "#2ca02c" if c == "healthy" else "#d62728" if c == prediction.predicted_fault else "#4c78a8"
        for c in classes
    ]
    bars = ax4.barh(classes, probs, color=colors, alpha=0.9)
    ax4.set_xlim(0, 112)
    ax4.set_xlabel("Classifier Probability (%)")
    ax4.set_title(
        f"ML Diagnosis & RUL Estimate (RUL={prediction.estimated_rul_hours:.1f} h)"
    )
    ax4.grid(True, axis="x", alpha=0.3)
    for bar, p in zip(bars, probs):
        ax4.text(p + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{p:.1f}%", va="center", fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_model_evaluation(bundle: PDMModelBundle) -> plt.Figure:
    """Plot held-out confusion matrix and top-10 feature importances."""
    m = bundle.metrics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=140)
    fig.suptitle(
        f"Predictive Maintenance Model Evaluation — Accuracy {m.accuracy * 100:.2f}%, "
        f"Macro-F1 {m.macro_f1:.3f}, RUL MAE {m.rul_mae_hours:.1f} h",
        fontsize=12,
        fontweight="bold",
    )

    # Confusion Matrix
    cm = m.confusion_matrix
    im = ax1.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    labels = list(m.class_labels)
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    ax1.set_title(f"Held-Out Confusion Matrix (n={m.n_test_samples})")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    # Top 10 Feature Importances
    top_feats = m.feature_importances[:10][::-1]
    names = [item[0] for item in top_feats]
    vals = [item[1] for item in top_feats]
    ax2.barh(names, vals, color="#2a7b9b")
    ax2.set_xlabel("Random Forest Gini Importance")
    ax2.set_title("Top 10 Diagnostic Features")
    ax2.grid(True, axis="x", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_degradation_trajectory(
    traj_df: pd.DataFrame,
    title: str = "Run-to-Failure Spindle Bearing Degradation & RUL Trajectory",
) -> plt.Figure:
    """Plot lifecycle RMS/Kurtosis, Health Index, and True vs. Predicted RUL."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True, dpi=140)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    hours = traj_df["elapsed_hours"]

    # Panel 1: RMS & Kurtosis
    ax1 = axes[0]
    ax1.plot(hours, traj_df["rms_g"], color="#1f77b4", lw=1.6, label="Vibration RMS (g)")
    ax1.set_ylabel("RMS (g)", color="#1f77b4")
    ax1.grid(True, alpha=0.3)
    ax1_r = ax1.twinx()
    ax1_r.plot(hours, traj_df["kurtosis"], color="#ff7f0e", ls="--", lw=1.3, label="Kurtosis")
    ax1_r.set_ylabel("Kurtosis", color="#ff7f0e")
    ax1.set_title("Vibration Amplitude & Impulsiveness Growth")

    # Panel 2: Health Index & Temperature
    ax2 = axes[1]
    ax2.plot(hours, traj_df["health_index"], color="#2ca02c", lw=1.8, label="Health Index (%)")
    ax2.axhline(75.0, color="#d4a017", ls="--", lw=1.0, label="Warning Threshold (75%)")
    ax2.axhline(45.0, color="#d62728", ls="--", lw=1.0, label="Critical Threshold (45%)")
    ax2.set_ylabel("Health Index (%)")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("Condition Health Index & Alert Zones")

    # Panel 3: RUL Prediction
    ax3 = axes[2]
    ax3.plot(hours, traj_df["true_rul_hours"], color="#111111", lw=1.8, label="True RUL (h)")
    ax3.plot(hours, traj_df["predicted_rul_hours"], color="#9467bd", lw=1.6, ls="-.", label="Predicted RUL (h)")
    ax3.set_xlabel("Operating Time (hours)")
    ax3.set_ylabel("Remaining Useful Life (h)")
    ax3.legend(loc="upper right", fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_title("Remaining Useful Life (RUL) Estimation")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig
