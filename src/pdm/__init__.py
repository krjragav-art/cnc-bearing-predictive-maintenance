"""CNC Spindle & Rolling-Element Bearing Predictive Maintenance Pipeline."""

from .features import extract_features, extract_feature_vector, compute_fft, compute_hilbert_envelope
from .model import PDMModelBundle, evaluate_models, load_bundle, save_bundle, train_pdm_models
from .signals import (
    BEARING_CATALOG,
    FAULT_CLASSES,
    BearingSpec,
    bearing_fault_frequencies,
    generate_degradation_trajectory,
    generate_vibration_signal,
    load_vibration_csv,
)
from .telemetry import TelemetryPacket, evaluate_alert_level, generate_telemetry_packet

__all__ = [
    "BEARING_CATALOG",
    "FAULT_CLASSES",
    "BearingSpec",
    "PDMModelBundle",
    "TelemetryPacket",
    "bearing_fault_frequencies",
    "compute_fft",
    "compute_hilbert_envelope",
    "evaluate_alert_level",
    "evaluate_models",
    "extract_feature_vector",
    "extract_features",
    "generate_degradation_trajectory",
    "generate_telemetry_packet",
    "generate_vibration_signal",
    "load_bundle",
    "load_vibration_csv",
    "save_bundle",
    "train_pdm_models",
]
