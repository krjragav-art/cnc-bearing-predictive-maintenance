"""Simulated IoT sensor packet generator and maintenance alert engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal

import numpy as np

from .model import PDMModelBundle, PredictionOutput

AlertLevel = Literal["NORMAL", "WARNING", "CRITICAL"]


@dataclass(frozen=True)
class TelemetryPacket:
    """JSON-serializable IoT spindle condition-monitoring packet."""

    timestamp_utc: str
    machine_id: str
    bearing_key: str
    spindle_rpm: float
    bearing_temp_c: float
    rms_g: float
    kurtosis: float
    crest_factor: float
    env_bpfo_1x: float
    env_bpfi_1x: float
    env_bsf_1x: float
    predicted_fault: str
    confidence: float
    health_index: float
    estimated_rul_hours: float
    alert_level: AlertLevel
    recommended_action: str

    def to_json(self) -> str:
        """Serialize packet as compact JSON string (MQTT-ready payload)."""
        return json.dumps(asdict(self))


def evaluate_alert_level(
    prediction: PredictionOutput,
    bearing_temp_c: float,
) -> tuple[AlertLevel, str]:
    """Determine ISO-inspired maintenance alert tier and actionable message."""
    fault = prediction.predicted_fault
    hi = prediction.health_index
    rul = prediction.estimated_rul_hours
    rms = prediction.features["rms"]

    if (
        (fault != "healthy" and (hi < 45.0 or rul < 40.0 or rms > 0.35))
        or bearing_temp_c >= 65.0
    ):
        return (
            "CRITICAL",
            f"Immediate spindle inspection required: {fault} detected "
            f"(Health {hi:.1f}%, RUL {rul:.1f} h, Temp {bearing_temp_c:.1f} C).",
        )

    if (
        (fault != "healthy" and prediction.confidence >= 0.55)
        or hi < 75.0
        or bearing_temp_c >= 52.0
    ):
        return (
            "WARNING",
            f"Schedule preventive bearing replacement: early {fault} signature "
            f"(Health {hi:.1f}%, RUL {rul:.1f} h).",
        )

    return (
        "NORMAL",
        "Spindle operating within nominal ISO vibration and thermal envelope.",
    )


def generate_telemetry_packet(
    bundle: PDMModelBundle,
    signal: np.ndarray,
    rpm: float = 1800.0,
    bearing_temp_c: float = 38.0,
    machine_id: str = "CNC-VMC-01",
    fs_hz: float | None = None,
    timestamp_utc: str | None = None,
) -> TelemetryPacket:
    """Run inference on a vibration window and emit an IoT telemetry packet."""
    pred = bundle.predict_signal(signal, fs_hz=fs_hz, rpm=rpm)
    alert_level, action = evaluate_alert_level(pred, bearing_temp_c=bearing_temp_c)
    ts = timestamp_utc or datetime.now(timezone.utc).isoformat(timespec="seconds")

    return TelemetryPacket(
        timestamp_utc=ts,
        machine_id=machine_id,
        bearing_key=bundle.bearing_key,
        spindle_rpm=round(float(rpm), 1),
        bearing_temp_c=round(float(bearing_temp_c), 2),
        rms_g=round(pred.features["rms"], 5),
        kurtosis=round(pred.features["kurtosis"], 3),
        crest_factor=round(pred.features["crest_factor"], 3),
        env_bpfo_1x=round(pred.features["env_bpfo_1x"], 5),
        env_bpfi_1x=round(pred.features["env_bpfi_1x"], 5),
        env_bsf_1x=round(pred.features["env_bsf_1x"], 5),
        predicted_fault=pred.predicted_fault,
        confidence=round(pred.confidence, 4),
        health_index=pred.health_index,
        estimated_rul_hours=pred.estimated_rul_hours,
        alert_level=alert_level,
        recommended_action=action,
    )


def export_telemetry_jsonl(
    packets: list[TelemetryPacket],
    output_path: str | Path,
) -> Path:
    """Write a stream of TelemetryPackets to a newline-delimited JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for pkt in packets:
            fh.write(pkt.to_json() + "\n")
    return path
