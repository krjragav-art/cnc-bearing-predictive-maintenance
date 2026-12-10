# CNC Spindle & Bearing Predictive Maintenance (PdM)

An end-to-end Industry 4.0 predictive maintenance pipeline for CNC spindle rolling-element bearings featuring **bearing kinematic frequency modeling**, **FFT & Hilbert envelope demodulation**, **Machine Learning fault classification & Remaining Useful Life (RUL) estimation**, **MQTT-ready JSON telemetry**, and an interactive **Streamlit** monitoring dashboard.

## Engineering Capabilities

1. **Bearing Kinematics & Vibration Signal Engine (`src/pdm/signals.py`)**
   - Computes exact analytical characteristic fault frequencies (**BPFO, BPFI, BSF, FTF**) for preset bearings (`SKF 6205-2RS`, `Rexnord ZA-2115`, `7008C Angular-Contact`).
   - Synthesizes realistic CNC spindle vibration signals with shaft harmonics, tooth-pass cutting harmonics, damped high-frequency structural resonances, and load-zone amplitude modulation (`1×` shaft modulation for inner-race faults; `FTF` cage modulation for ball faults).
   - Generates Weibull-like run-to-failure degradation trajectories and loads external CSV vibration logs (NASA IMS / CWRU / custom accelerometers).

2. **Signal Processing & Hilbert Envelope Demodulation (`src/pdm/features.py`)**
   - Extracts **26 time-domain, raw FFT, and Hilbert envelope features** (RMS, Peak, Crest Factor, Kurtosis, Shape/Impulse/Clearance Factors, Spectral Centroid, Spectral Entropy, and narrowband BPFO/BPFI/BSF/FTF amplitudes and SNR ratios).
   - Bandpass-filters the structural resonance band (`1.5–7.5 kHz`) and applies Hilbert analytic envelope demodulation so bearing fault frequencies are exposed cleanly even under spindle cutting noise.

3. **ML Fault Classifier & RUL Regressor (`src/pdm/model.py`)**
   - Multi-RPM (`1200–3000 RPM`), multi-severity `RandomForestClassifier` pipeline diagnosing `healthy`, `outer_race_fault`, `inner_race_fault`, and `ball_fault`.
   - Trajectory-validated `RandomForestRegressor` predicting **Remaining Useful Life (RUL)** and composite **Health Index (0–100%)**.

4. **Simulated IoT Telemetry & Alert Engine (`src/pdm/telemetry.py`)**
   - Emits MQTT-ready JSON packets (`TelemetryPacket`) with `NORMAL`, `WARNING`, and `CRITICAL` maintenance alerts based on fault confidence, Health Index, RUL, vibration RMS, and bearing housing temperature.

## Benchmark Results & Diagnostic Telemetry

### Multi-Bearing Feature Engineering Ablation (1200–3000 RPM)
| Bearing Geometry | Time-Domain Only (9) | Time + Raw FFT (14) | Time + FFT + Hilbert Envelope (26) |
| :--- | :---: | :---: | :---: |
| SKF 6205-2RS (Deep-Groove) | 86.36% (F1 0.8665) | 89.09% (F1 0.8935) | **100.00% (F1 1.0000)** |
| Rexnord ZA-2115 (IMS Geometry) | 90.91% (F1 0.9109) | 92.73% (F1 0.9280) | **100.00% (F1 1.0000)** |
| 7008C Angular-Contact CNC | 92.73% (F1 0.9278) | 90.91% (F1 0.9097) | **100.00% (F1 1.0000)** |

### Run-to-Failure RUL & Early-Warning Lead Time (240 h Lifecycle @ 1800 RPM)
| Progressive Fault Mode | RUL MAE (h) | RUL RMSE (h) | First Warning (h) | Warning Lead Time (h) | First Critical (h) | Critical Lead Time (h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `outer_race_fault` | 25.38 | 33.96 | 142.78 | **97.22** | 185.32 | 54.68 |
| `inner_race_fault` | 24.73 | 33.84 | 142.78 | **97.22** | 176.20 | 63.80 |
| `ball_fault` | 25.30 | 33.93 | 142.78 | **97.22** | 179.24 | 60.76 |

### Held-Out Model Evaluation & Feature Importance
![Model Evaluation Confusion Matrix & Feature Importance](outputs/model_evaluation.png)

### Outer-Race Fault — Time, FFT & Hilbert Envelope Diagnostics
![Outer-Race Fault Diagnostics](outputs/diag_outer_race_fault.png)

### Inner-Race Fault — Load-Zone Modulation & Sidebands
![Inner-Race Fault Diagnostics](outputs/diag_inner_race_fault.png)

### Run-to-Failure Degradation & RUL Trajectory
![Run-to-Failure RUL Trajectory](outputs/degradation_rul_trajectory.png)

## Quick Start

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run unit & integration tests
pytest -v

# Train models, evaluate metrics, and export benchmark diagnostic plots
python -m pdm.cli --train --bearing skf_6205 --output-dir outputs

# Inspect a custom vibration CSV
python -m pdm.cli --inspect-csv path\to\vibration.csv --rpm 1800 --output-dir outputs

# Launch the interactive Streamlit dashboard
streamlit run app.py
```

## Project Structure

```text
cnc-bearing-predictive-maintenance/
├── app.py                   # Interactive 3-tab Streamlit PdM dashboard
├── pyproject.toml
├── requirements.txt
├── src/pdm/
│   ├── __init__.py
│   ├── cli.py               # CLI training, CSV inspection & stream exporter
│   ├── features.py          # Time, FFT, and Hilbert envelope feature extraction
│   ├── model.py             # Random Forest classifier & RUL regressor
│   ├── plotting.py          # Diagnostic, confusion matrix & RUL lifecycle plots
│   ├── signals.py           # Bearing kinematics, physics synthesis & CSV loader
│   └── telemetry.py         # MQTT-ready JSON packet & alert threshold engine
└── tests/
    └── test_pdm.py
```
