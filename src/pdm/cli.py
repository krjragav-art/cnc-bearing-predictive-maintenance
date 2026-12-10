"""Command-line interface for CNC Spindle & Bearing Predictive Maintenance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .model import evaluate_models, load_bundle, save_bundle, train_pdm_models
from .plotting import (
    plot_degradation_trajectory,
    plot_model_evaluation,
    plot_vibration_diagnostics,
)
from .signals import (
    BEARING_CATALOG,
    FaultType,
    generate_degradation_trajectory,
    generate_vibration_signal,
    load_vibration_csv,
)
from .telemetry import export_telemetry_jsonl, generate_telemetry_packet


def run_degradation_benchmark(
    bundle,
    fault_mode: FaultType = "outer_race_fault",
    rpm: float = 1800.0,
    n_steps: int = 80,
) -> tuple[pd.DataFrame, list]:
    """Simulate a full lifecycle run and collect telemetry + RUL tracking."""
    steps = generate_degradation_trajectory(
        target_fault=fault_mode,
        total_life_hours=bundle.nominal_life_hours,
        n_steps=n_steps,
        rpm=rpm,
        fs_hz=bundle.fs_hz,
        bearing=bundle.bearing_key,
        seed=77,
    )
    rows = []
    packets = []
    for st in steps:
        pkt = generate_telemetry_packet(
            bundle=bundle,
            signal=st.acc_g,
            rpm=rpm,
            bearing_temp_c=st.bearing_temp_c,
            fs_hz=bundle.fs_hz,
        )
        packets.append(pkt)
        rows.append(
            {
                "step_index": st.step_index,
                "elapsed_hours": st.elapsed_hours,
                "true_rul_hours": st.true_rul_hours,
                "predicted_rul_hours": pkt.estimated_rul_hours,
                "true_fault": st.true_fault,
                "predicted_fault": pkt.predicted_fault,
                "confidence": pkt.confidence,
                "health_index": pkt.health_index,
                "rms_g": pkt.rms_g,
                "kurtosis": pkt.kurtosis,
                "bearing_temp_c": st.bearing_temp_c,
                "alert_level": pkt.alert_level,
            }
        )
    return pd.DataFrame(rows), packets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CNC Spindle & Bearing Predictive Maintenance CLI"
    )
    parser.add_argument(
        "--bearing",
        default="skf_6205",
        choices=sorted(BEARING_CATALOG.keys()),
        help="Bearing geometry preset",
    )
    parser.add_argument(
        "--model-path",
        default="models/pdm_bundle.joblib",
        help="Path to save/load trained model bundle",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for diagnostic plots and JSONL telemetry exports",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train classifier + RUL regressor, evaluate, and export benchmark artifacts",
    )
    parser.add_argument(
        "--inspect-csv",
        default=None,
        help="Path to a vibration CSV file to diagnose",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=1800.0,
        help="Spindle speed in RPM for CSV inspection or stream simulation",
    )
    parser.add_argument(
        "--simulate-stream",
        action="store_true",
        help="Simulate a run-to-failure telemetry stream and export JSONL + plot",
    )
    parser.add_argument(
        "--fault",
        default="outer_race_fault",
        choices=("outer_race_fault", "inner_race_fault", "ball_fault"),
        help="Fault mode for run-to-failure simulation",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model_path)

    if args.train or not model_path.exists():
        print(f"Training PDM models for bearing '{args.bearing}'...")
        bundle = train_pdm_models(bearing_key=args.bearing)
        save_bundle(bundle, model_path)
        m = bundle.metrics
        print(
            f"Classifier Accuracy: {m.accuracy * 100:.2f}% | "
            f"Macro-F1: {m.macro_f1:.4f} | "
            f"RUL MAE: {m.rul_mae_hours:.2f} h | RUL RMSE: {m.rul_rmse_hours:.2f} h"
        )
        print(evaluate_models(bundle).to_string(index=False))

        fig_eval = plot_model_evaluation(bundle)
        fig_eval.savefig(out_dir / "model_evaluation.png", bbox_inches="tight")
        plt.close(fig_eval)

        for sample_fault in ("outer_race_fault", "inner_race_fault"):
            _, sig = generate_vibration_signal(
                fault_type=sample_fault,
                rpm=args.rpm,
                severity=0.72,
                fs_hz=bundle.fs_hz,
                duration_s=1.0,
                bearing=args.bearing,
                seed=123,
            )
            pred = bundle.predict_signal(sig, fs_hz=bundle.fs_hz, rpm=args.rpm)
            fig_diag = plot_vibration_diagnostics(
                sig, bundle.fs_hz, args.rpm, args.bearing, pred
            )
            fig_diag.savefig(out_dir / f"diag_{sample_fault}.png", bbox_inches="tight")
            plt.close(fig_diag)
    else:
        bundle = load_bundle(model_path)

    if args.inspect_csv:
        _, acc, fs_hz = load_vibration_csv(args.inspect_csv, default_fs_hz=bundle.fs_hz)
        pkt = generate_telemetry_packet(bundle, acc, rpm=args.rpm, fs_hz=fs_hz)
        print(json.dumps(json.loads(pkt.to_json()), indent=2))
        pred = bundle.predict_signal(acc, fs_hz=fs_hz, rpm=args.rpm)
        fig = plot_vibration_diagnostics(acc, fs_hz, args.rpm, bundle.bearing_key, pred)
        fig.savefig(out_dir / "csv_inspection.png", bbox_inches="tight")
        plt.close(fig)

    if args.simulate_stream or args.train:
        traj_df, packets = run_degradation_benchmark(
            bundle, fault_mode=args.fault, rpm=args.rpm
        )
        export_telemetry_jsonl(packets, out_dir / "telemetry_stream.jsonl")
        traj_df.to_csv(out_dir / "degradation_trajectory.csv", index=False)
        fig_traj = plot_degradation_trajectory(traj_df)
        fig_traj.savefig(out_dir / "degradation_rul_trajectory.png", bbox_inches="tight")
        plt.close(fig_traj)
        print(f"Exported telemetry stream ({len(packets)} packets) and trajectory plots to {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
