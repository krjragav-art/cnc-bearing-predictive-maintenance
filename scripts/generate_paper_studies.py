"""Generate parametric study datasets and publication-quality figures for the technical paper."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdm.cli import run_degradation_benchmark
from pdm.features import FEATURE_NAMES
from pdm.model import build_classification_dataset, train_pdm_models
from pdm.signals import BEARING_CATALOG, FaultType, generate_vibration_signal

PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
DATA_DIR = PAPER_DIR / "data"


def run_study_1_ablation() -> pd.DataFrame:
    """Compare Time-Only vs Time+FFT vs Time+FFT+Hilbert across all 3 bearings."""
    feature_sets = {
        "Time-Domain Only (9)": slice(0, 9),
        "Time + Raw FFT (14)": slice(0, 14),
        "Time + FFT + Hilbert (26)": slice(0, 26),
    }
    rows = []
    for bearing_key, spec in BEARING_CATALOG.items():
        x_all, y_all = build_classification_dataset(
            n_samples_per_class=110,
            bearing=bearing_key,
            fs_hz=20000.0,
            seed=42,
        )
        x_tr, x_te, y_tr, y_te = train_test_split(
            x_all, y_all, test_size=0.25, stratify=y_all, random_state=42
        )
        for fs_name, sl in feature_sets.items():
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "rf",
                        RandomForestClassifier(
                            n_estimators=220, max_depth=14, random_state=42, n_jobs=-1
                        ),
                    ),
                ]
            )
            pipe.fit(x_tr[:, sl], y_tr)
            y_pred = pipe.predict(x_te[:, sl])
            rows.append(
                {
                    "bearing_key": bearing_key,
                    "bearing_name": spec.name,
                    "feature_set": fs_name,
                    "n_features": len(FEATURE_NAMES[sl]),
                    "accuracy_pct": round(float(accuracy_score(y_te, y_pred)) * 100.0, 2),
                    "macro_f1": round(float(f1_score(y_te, y_pred, average="macro")), 4),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "study1_feature_ablation.csv", index=False)
    return df


def run_study_2_severity(bundle) -> pd.DataFrame:
    """Sweep spall severity (0.10 to 0.95) across fault modes at 1800 RPM."""
    severities = [0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95]
    faults: tuple[FaultType, ...] = ("outer_race_fault", "inner_race_fault", "ball_fault")
    rows = []
    for fault in faults:
        for sev in severities:
            rms_vals, kurt_vals, conf_vals, snr_vals, correct_vals = [], [], [], [], []
            for rep in range(5):
                _, sig = generate_vibration_signal(
                    fault_type=fault,
                    rpm=1800.0,
                    severity=sev,
                    fs_hz=20000.0,
                    duration_s=1.0,
                    bearing=bundle.bearing_key,
                    seed=1000 + rep * 37 + int(sev * 100),
                )
                pred = bundle.predict_signal(sig, fs_hz=20000.0, rpm=1800.0)
                rms_vals.append(pred.features["rms"])
                kurt_vals.append(pred.features["kurtosis"])
                conf_vals.append(pred.class_probabilities.get(fault, 0.0) * 100.0)
                if fault == "outer_race_fault":
                    snr_vals.append(pred.features["env_bpfo_snr"])
                elif fault == "inner_race_fault":
                    snr_vals.append(pred.features["env_bpfi_snr"])
                else:
                    snr_vals.append(pred.features["env_bsf_snr"])
                correct_vals.append(1.0 if pred.predicted_fault == fault else 0.0)

            rows.append(
                {
                    "fault_mode": fault,
                    "severity": sev,
                    "mean_rms_g": round(float(np.mean(rms_vals)), 4),
                    "mean_kurtosis": round(float(np.mean(kurt_vals)), 2),
                    "mean_target_snr": round(float(np.mean(snr_vals)), 2),
                    "mean_target_prob_pct": round(float(np.mean(conf_vals)), 1),
                    "detection_rate_pct": round(float(np.mean(correct_vals)) * 100.0, 1),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "study2_severity_sensitivity.csv", index=False)
    return df


def run_study_3_rul(bundle) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run full 240 h degradation trajectories for all 3 fault modes."""
    faults: tuple[FaultType, ...] = ("outer_race_fault", "inner_race_fault", "ball_fault")
    summary_rows = []
    trajectories: dict[str, pd.DataFrame] = {}

    for fault in faults:
        traj_df, _ = run_degradation_benchmark(
            bundle=bundle, fault_mode=fault, rpm=1800.0, n_steps=80
        )
        trajectories[fault] = traj_df
        err = traj_df["true_rul_hours"] - traj_df["predicted_rul_hours"]
        mae = float(err.abs().mean())
        rmse = float(np.sqrt(np.mean(err ** 2)))

        warn_hits = traj_df[traj_df["alert_level"] == "WARNING"]
        crit_hits = traj_df[traj_df["alert_level"] == "CRITICAL"]
        first_warn_h = float(warn_hits.iloc[0]["elapsed_hours"]) if not warn_hits.empty else np.nan
        first_crit_h = float(crit_hits.iloc[0]["elapsed_hours"]) if not crit_hits.empty else np.nan
        total_h = float(traj_df["elapsed_hours"].iloc[-1])

        summary_rows.append(
            {
                "fault_mode": fault,
                "total_life_hours": total_h,
                "rul_mae_hours": round(mae, 2),
                "rul_rmse_hours": round(rmse, 2),
                "first_warning_hour": round(first_warn_h, 2),
                "warning_lead_time_hours": round(total_h - first_warn_h, 2),
                "first_critical_hour": round(first_crit_h, 2),
                "critical_lead_time_hours": round(total_h - first_crit_h, 2),
                "final_rms_g": round(float(traj_df["rms_g"].iloc[-1]), 4),
                "final_temp_c": round(float(traj_df["bearing_temp_c"].iloc[-1]), 2),
            }
        )
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(DATA_DIR / "study3_rul_lifecycle_summary.csv", index=False)
    return df_sum, trajectories


def make_figures(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    trajectories: dict[str, pd.DataFrame],
) -> None:
    """Render 3 publication-quality comparative figures."""
    # Figure 1: Feature Ablation Across 3 Bearings
    fig1, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    bearings = list(BEARING_CATALOG.keys())
    feat_sets = [
        "Time-Domain Only (9)",
        "Time + Raw FFT (14)",
        "Time + FFT + Hilbert (26)",
    ]
    x = np.arange(len(bearings))
    width = 0.25
    colors = ["#8da0cb", "#fc8d62", "#2ca02c"]

    for i, fs in enumerate(feat_sets):
        vals = [
            float(
                df1[(df1["bearing_key"] == b) & (df1["feature_set"] == fs)][
                    "accuracy_pct"
                ].iloc[0]
            )
            for b in bearings
        ]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=fs, color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["SKF 6205-2RS", "Rexnord ZA-2115\n(IMS Geometry)", "7008C Angular\nContact CNC"],
        fontsize=9.5,
    )
    ax.set_ylim(45, 108)
    ax.set_ylabel("Multi-RPM Held-Out Accuracy (%)")
    ax.set_title(
        "Feature Engineering Ablation Across Bearing Geometries (1200–3000 RPM)",
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(FIG_DIR / "fig1_ablation_and_bearings.png", bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: Severity Sensitivity (Kurtosis, Envelope SNR, Probability)
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    palette = {
        "outer_race_fault": "#d62728",
        "inner_race_fault": "#9467bd",
        "ball_fault": "#1f77b4",
    }
    for fault, col in palette.items():
        sub = df2[df2["fault_mode"] == fault]
        ax_l.plot(sub["severity"], sub["mean_target_snr"], marker="o", lw=1.8, color=col, label=fault)
        ax_r.plot(
            sub["severity"],
            sub["mean_target_prob_pct"],
            marker="s",
            lw=1.8,
            color=col,
            label=fault,
        )

    ax_l.set_title("Hilbert Envelope Fault SNR vs. Spall Severity", fontweight="bold")
    ax_l.set_xlabel("Normalized Spall Severity (0–1)")
    ax_l.set_ylabel("Target Fault Envelope SNR")
    ax_l.grid(True, alpha=0.3)
    ax_l.legend(fontsize=8.5)

    ax_r.set_title("Classifier Target Confidence vs. Spall Severity", fontweight="bold")
    ax_r.set_xlabel("Normalized Spall Severity (0–1)")
    ax_r.set_ylabel("Predicted Target Fault Probability (%)")
    ax_r.set_ylim(0, 105)
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(fontsize=8.5)
    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "fig2_severity_sensitivity.png", bbox_inches="tight")
    plt.close(fig2)

    # Figure 3: Multi-Fault Health Index & RUL Comparison
    fig3, (ax_hi, ax_rul) = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True, dpi=160)
    for fault, col in palette.items():
        tdf = trajectories[fault]
        ax_hi.plot(tdf["elapsed_hours"], tdf["health_index"], lw=1.7, color=col, label=fault)
        ax_rul.plot(
            tdf["elapsed_hours"],
            tdf["predicted_rul_hours"],
            lw=1.5,
            ls="-.",
            color=col,
            label=f"Pred RUL ({fault})",
        )

    ax_hi.axhline(75.0, color="#d4a017", ls="--", lw=1.1, label="Warning (75%)")
    ax_hi.axhline(45.0, color="#111111", ls=":", lw=1.1, label="Critical (45%)")
    ax_hi.set_ylabel("Health Index (%)")
    ax_hi.set_ylim(0, 105)
    ax_hi.set_title("Multi-Fault Condition Health Index & RUL Tracking (240 h Lifecycle)", fontweight="bold")
    ax_hi.legend(loc="lower left", fontsize=8.5, ncol=2)
    ax_hi.grid(True, alpha=0.3)

    first_df = trajectories["outer_race_fault"]
    ax_rul.plot(first_df["elapsed_hours"], first_df["true_rul_hours"], color="#000000", lw=2.0, label="True RUL (h)")
    ax_rul.set_xlabel("Operating Time (hours)")
    ax_rul.set_ylabel("Remaining Useful Life (h)")
    ax_rul.legend(loc="upper right", fontsize=8.5, ncol=2)
    ax_rul.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(FIG_DIR / "fig3_rul_multi_fault.png", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Running Study 1: Feature engineering ablation across 3 bearings...")
    df1 = run_study_1_ablation()
    print(df1.to_string(index=False))

    bundle = train_pdm_models(bearing_key="skf_6205")

    print("\nRunning Study 2: Spall severity & SNR sweep...")
    df2 = run_study_2_severity(bundle)
    print(df2.to_string(index=False))

    print("\nRunning Study 3: Multi-fault RUL & alert lead-time benchmark...")
    df3, trajectories = run_study_3_rul(bundle)
    print(df3.to_string(index=False))

    make_figures(df1, df2, trajectories)
    print(f"\nSaved paper CSVs to {DATA_DIR} and figures to {FIG_DIR}.")


if __name__ == "__main__":
    main()
