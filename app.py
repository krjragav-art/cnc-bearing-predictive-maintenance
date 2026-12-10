"""Interactive Streamlit Dashboard for CNC Spindle & Bearing Predictive Maintenance."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure src/ is importable even when running `streamlit run app.py` directly
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pdm.cli import run_degradation_benchmark
from pdm.model import PDMModelBundle, evaluate_models, load_bundle, save_bundle, train_pdm_models
from pdm.plotting import (
    plot_degradation_trajectory,
    plot_model_evaluation,
    plot_vibration_diagnostics,
)
from pdm.signals import (
    BEARING_CATALOG,
    FAULT_CLASSES,
    bearing_fault_frequencies,
    generate_vibration_signal,
    load_vibration_csv,
)
from pdm.telemetry import generate_telemetry_packet

MODEL_PATH = ROOT_DIR / "models" / "pdm_bundle.joblib"


@st.cache_resource(show_spinner="Training / loading predictive maintenance models...")
def get_or_train_bundle(bearing_key: str) -> PDMModelBundle:
    if MODEL_PATH.exists():
        loaded = load_bundle(MODEL_PATH)
        if loaded.bearing_key == bearing_key:
            return loaded
    bundle = train_pdm_models(bearing_key=bearing_key)
    save_bundle(bundle, MODEL_PATH)
    return bundle


def main() -> None:
    st.set_page_config(
        page_title="CNC Bearing Predictive Maintenance",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("CNC Spindle & Bearing Predictive Maintenance Dashboard")
    st.caption(
        "Physics-based vibration diagnostics • Hilbert envelope demodulation (BPFO/BPFI/BSF) • "
        "Random Forest fault classifier & RUL predictor • Simulated IoT telemetry"
    )

    with st.sidebar:
        st.header("Spindle & Sensor Setup")
        bearing_key = st.selectbox(
            "Bearing Geometry",
            options=list(BEARING_CATALOG.keys()),
            format_func=lambda k: BEARING_CATALOG[k].name,
        )
        rpm = st.slider("Spindle Speed (RPM)", min_value=900, max_value=3600, value=1800, step=100)
        machine_id = st.text_input("Machine Asset ID", value="CNC-VMC-01")

        if st.button("Retrain Models for Selected Bearing", use_container_width=True):
            st.cache_resource.clear()
            bundle = train_pdm_models(bearing_key=bearing_key)
            save_bundle(bundle, MODEL_PATH)
            st.success("Model bundle retrained and saved.")

        bf = bearing_fault_frequencies(bearing_key, float(rpm))
        st.divider()
        st.subheader("Kinematic Fault Frequencies")
        st.markdown(
            f"- **Shaft (1×):** `{bf.shaft_hz:.2f} Hz`\n"
            f"- **BPFO (Outer):** `{bf.bpfo_hz:.2f} Hz`\n"
            f"- **BPFI (Inner):** `{bf.bpfi_hz:.2f} Hz`\n"
            f"- **BSF (Ball Spin):** `{bf.bsf_hz:.2f} Hz`\n"
            f"- **FTF (Cage):** `{bf.ftf_hz:.2f} Hz`"
        )

    bundle = get_or_train_bundle(bearing_key)

    tab1, tab2, tab3 = st.tabs(
        [
            "Live IoT Spindle Monitor",
            "Run-to-Failure & RUL Analytics",
            "Model Metrics & CSV Diagnostics",
        ]
    )

    with tab1:
        col_ctrl, col_view = st.columns([1, 2.3], gap="large")
        with col_ctrl:
            st.subheader("Fault Injection & Operating State")
            fault_mode = st.selectbox("Simulated Bearing Condition", options=list(FAULT_CLASSES))
            severity = st.slider(
                "Spall / Fault Severity",
                min_value=0.0,
                max_value=1.0,
                value=0.0 if fault_mode == "healthy" else 0.65,
                step=0.05,
                disabled=(fault_mode == "healthy"),
            )
            bearing_temp = st.slider("Bearing Housing Temp (°C)", 25.0, 80.0, 39.0, 0.5)
            seed = st.number_input("Capture Seed", min_value=0, max_value=99999, value=42, step=1)

            if "packet_log" not in st.session_state:
                st.session_state["packet_log"] = []

            _, sig = generate_vibration_signal(
                fault_type=fault_mode,
                rpm=float(rpm),
                severity=0.0 if fault_mode == "healthy" else float(severity),
                fs_hz=bundle.fs_hz,
                duration_s=1.0,
                bearing=bearing_key,
                seed=int(seed),
            )
            pred = bundle.predict_signal(sig, fs_hz=bundle.fs_hz, rpm=float(rpm))
            pkt = generate_telemetry_packet(
                bundle=bundle,
                signal=sig,
                rpm=float(rpm),
                bearing_temp_c=float(bearing_temp),
                machine_id=machine_id,
                fs_hz=bundle.fs_hz,
            )

            if st.button("Stream Packet to Telemetry Log", type="primary", use_container_width=True):
                st.session_state["packet_log"].insert(0, json.loads(pkt.to_json()))
                st.session_state["packet_log"] = st.session_state["packet_log"][:25]

            with st.expander("Latest MQTT-Style JSON Packet", expanded=True):
                st.json(json.loads(pkt.to_json()))

        with col_view:
            if pkt.alert_level == "CRITICAL":
                st.error(f"**CRITICAL ALERT** — {pkt.recommended_action}")
            elif pkt.alert_level == "WARNING":
                st.warning(f"**WARNING** — {pkt.recommended_action}")
            else:
                st.success(f"**NORMAL** — {pkt.recommended_action}")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Predicted Fault", pkt.predicted_fault)
            m2.metric("Confidence", f"{pkt.confidence * 100:.1f}%")
            m3.metric("Health Index", f"{pkt.health_index:.1f}%")
            m4.metric("Est. RUL", f"{pkt.estimated_rul_hours:.1f} h")
            m5.metric("RMS / Kurtosis", f"{pkt.rms_g:.3f} g / {pkt.kurtosis:.2f}")

            fig_diag = plot_vibration_diagnostics(
                sig, bundle.fs_hz, float(rpm), bearing_key, pred
            )
            st.pyplot(fig_diag, use_container_width=True)
            plt.close(fig_diag)

        if st.session_state["packet_log"]:
            st.subheader("Recent Streamed IoT Telemetry Packets")
            st.dataframe(pd.DataFrame(st.session_state["packet_log"]), use_container_width=True)

    with tab2:
        st.subheader("Run-to-Failure Lifecycle & Remaining Useful Life (RUL)")
        c1, c2 = st.columns([1, 2.5], gap="large")
        with c1:
            traj_fault = st.selectbox(
                "Progressive Fault Mode",
                options=["outer_race_fault", "inner_race_fault", "ball_fault"],
            )
            n_steps = st.slider("Monitoring Windows", 40, 120, 80, 10)
            traj_df, packets = run_degradation_benchmark(
                bundle=bundle,
                fault_mode=traj_fault,  # type: ignore[arg-type]
                rpm=float(rpm),
                n_steps=int(n_steps),
            )
            mae_traj = float((traj_df["true_rul_hours"] - traj_df["predicted_rul_hours"]).abs().mean())
            st.metric("Trajectory RUL MAE", f"{mae_traj:.1f} h")
            st.metric("First Warning At", _first_alert_time(traj_df, "WARNING"))
            st.metric("Critical Alert At", _first_alert_time(traj_df, "CRITICAL"))

            st.download_button(
                "Download Trajectory CSV",
                data=traj_df.to_csv(index=False).encode("utf-8"),
                file_name=f"degradation_{traj_fault}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            jsonl_str = "\n".join(p.to_json() for p in packets)
            st.download_button(
                "Download Telemetry JSONL",
                data=jsonl_str.encode("utf-8"),
                file_name=f"telemetry_{traj_fault}.jsonl",
                mime="application/json",
                use_container_width=True,
            )

        with c2:
            fig_traj = plot_degradation_trajectory(
                traj_df,
                title=f"Run-to-Failure Degradation ({traj_fault} @ {rpm} RPM)",
            )
            st.pyplot(fig_traj, use_container_width=True)
            plt.close(fig_traj)

    with tab3:
        st.subheader("Held-Out Model Performance & Custom CSV Inspection")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Classification Accuracy", f"{bundle.metrics.accuracy * 100:.2f}%")
        k2.metric("Macro F1-Score", f"{bundle.metrics.macro_f1:.3f}")
        k3.metric("RUL Test MAE", f"{bundle.metrics.rul_mae_hours:.1f} h")
        k4.metric("RUL Test R²", f"{bundle.metrics.rul_r2:.3f}")

        fig_eval = plot_model_evaluation(bundle)
        st.pyplot(fig_eval, use_container_width=True)
        plt.close(fig_eval)

        st.markdown("#### Per-Class Classification Report")
        st.dataframe(evaluate_models(bundle), use_container_width=True)

        st.divider()
        st.markdown("#### Upload Custom Vibration CSV (NASA IMS / CWRU / Custom Accelerometer)")
        uploaded = st.file_uploader("Upload CSV (single column or `time_s, acc_g`)", type=["csv"])
        if uploaded is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)
            try:
                _, acc_csv, fs_csv = load_vibration_csv(tmp_path, default_fs_hz=bundle.fs_hz)
                pred_csv = bundle.predict_signal(acc_csv, fs_hz=fs_csv, rpm=float(rpm))
                pkt_csv = generate_telemetry_packet(bundle, acc_csv, rpm=float(rpm), fs_hz=fs_csv)
                st.info(
                    f"Diagnosed **{pkt_csv.predicted_fault}** ({pkt_csv.confidence * 100:.1f}% conf) | "
                    f"Health Index: **{pkt_csv.health_index:.1f}%** | RUL: **{pkt_csv.estimated_rul_hours:.1f} h** | "
                    f"Inferred fs: `{fs_csv:.0f} Hz`"
                )
                fig_csv = plot_vibration_diagnostics(
                    acc_csv, fs_csv, float(rpm), bearing_key, pred_csv,
                    title=f"Uploaded CSV Diagnostics — {uploaded.name}",
                )
                st.pyplot(fig_csv, use_container_width=True)
                plt.close(fig_csv)
            finally:
                tmp_path.unlink(missing_ok=True)


def _first_alert_time(df: pd.DataFrame, level: str) -> str:
    hits = df[df["alert_level"] == level]
    if hits.empty:
        return "Not triggered"
    return f"{float(hits.iloc[0]['elapsed_hours']):.1f} h"


if __name__ == "__main__":
    main()
