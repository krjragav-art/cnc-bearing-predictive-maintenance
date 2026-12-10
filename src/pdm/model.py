"""Machine learning fault classifier and RUL estimation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, extract_feature_vector, extract_features
from .signals import (
    FAULT_CLASSES,
    BearingSpec,
    FaultType,
    generate_degradation_trajectory,
    generate_vibration_signal,
)


@dataclass
class PredictionOutput:
    """Single-window diagnostic prediction output."""

    predicted_fault: FaultType
    confidence: float
    class_probabilities: dict[str, float]
    health_index: float
    estimated_rul_hours: float
    features: dict[str, float]


@dataclass
class EvaluationMetrics:
    """Held-out evaluation metrics for classifier and RUL regressor."""

    accuracy: float
    macro_f1: float
    confusion_matrix: np.ndarray
    class_labels: tuple[str, ...]
    classification_report: dict[str, Any]
    feature_importances: list[tuple[str, float]]
    rul_mae_hours: float
    rul_rmse_hours: float
    rul_r2: float
    n_train_samples: int
    n_test_samples: int


@dataclass
class PDMModelBundle:
    """Trained fault classifier, RUL regressor, and evaluation metadata."""

    classifier: Pipeline
    rul_regressor: Pipeline
    bearing_key: str
    fs_hz: float
    nominal_life_hours: float
    feature_names: tuple[str, ...]
    metrics: EvaluationMetrics

    def predict_signal(
        self,
        signal: np.ndarray,
        fs_hz: float | None = None,
        rpm: float = 1800.0,
        bearing: BearingSpec | str | None = None,
    ) -> PredictionOutput:
        """Predict fault class, class probabilities, health index, and RUL."""
        use_fs = float(fs_hz or self.fs_hz)
        use_bearing = bearing or self.bearing_key
        feat_dict = extract_features(signal, fs_hz=use_fs, rpm=rpm, bearing=use_bearing)
        vec = np.array([[feat_dict[name] for name in self.feature_names]], dtype=float)

        probs = self.classifier.predict_proba(vec)[0]
        classes = list(self.classifier.classes_)
        prob_map = {str(cls): float(p) for cls, p in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        predicted_fault = str(classes[best_idx])
        confidence = float(probs[best_idx])

        rul_frac = float(np.clip(self.rul_regressor.predict(vec)[0], 0.0, 1.0))
        if predicted_fault == "healthy":
            rul_frac = max(rul_frac, 0.65)
        estimated_rul_hours = round(rul_frac * self.nominal_life_hours, 1)

        p_healthy = prob_map.get("healthy", 0.0)
        rms_val = feat_dict["rms"]
        rms_penalty = float(np.clip((rms_val - 0.06) / 0.40, 0.0, 1.0))
        rul_health = float(np.clip(rul_frac / 0.65, 0.0, 1.0))
        health_index = round(
            float(
                np.clip(
                    100.0 * (0.20 * p_healthy + 0.45 * rul_health + 0.35 * (1.0 - rms_penalty)),
                    0.0,
                    100.0,
                )
            ),
            1,
        )

        return PredictionOutput(
            predicted_fault=predicted_fault,  # type: ignore[arg-type]
            confidence=confidence,
            class_probabilities=prob_map,
            health_index=health_index,
            estimated_rul_hours=estimated_rul_hours,
            features=feat_dict,
        )


def build_classification_dataset(
    n_samples_per_class: int = 120,
    bearing: BearingSpec | str = "skf_6205",
    fs_hz: float = 20000.0,
    duration_s: float = 0.5,
    rpms: tuple[float, ...] = (1200.0, 1500.0, 1800.0, 2100.0, 2400.0, 3000.0),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a balanced multi-RPM, multi-severity labeled feature dataset."""
    rng = np.random.default_rng(seed)
    x_rows: list[np.ndarray] = []
    y_rows: list[str] = []

    for fault in FAULT_CLASSES:
        for i in range(n_samples_per_class):
            rpm = float(rpms[i % len(rpms)])
            severity = 0.0 if fault == "healthy" else float(rng.uniform(0.18, 1.0))
            sample_seed = int(rng.integers(0, 2**31 - 1))
            _, acc = generate_vibration_signal(
                fault_type=fault,
                rpm=rpm,
                severity=severity,
                fs_hz=fs_hz,
                duration_s=duration_s,
                bearing=bearing,
                seed=sample_seed,
            )
            vec = extract_feature_vector(acc, fs_hz=fs_hz, rpm=rpm, bearing=bearing)
            x_rows.append(vec)
            y_rows.append(fault)

    return np.vstack(x_rows), np.array(y_rows)


def build_rul_dataset(
    n_trajectories: int = 12,
    n_steps_per_trajectory: int = 60,
    bearing: BearingSpec | str = "skf_6205",
    fs_hz: float = 20000.0,
    duration_s: float = 0.5,
    nominal_life_hours: float = 240.0,
    seed: int = 108,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate run-to-failure feature matrices and normalized RUL targets [0, 1]."""
    rng = np.random.default_rng(seed)
    fault_modes: tuple[FaultType, ...] = (
        "outer_race_fault",
        "inner_race_fault",
        "ball_fault",
    )
    rpms = (1500.0, 1800.0, 2400.0)

    x_rows: list[np.ndarray] = []
    y_rul_frac: list[float] = []
    traj_ids: list[int] = []

    for tid in range(n_trajectories):
        fault = fault_modes[tid % len(fault_modes)]
        rpm = float(rpms[tid % len(rpms)])
        traj_seed = int(rng.integers(0, 2**31 - 1))
        steps = generate_degradation_trajectory(
            target_fault=fault,
            total_life_hours=nominal_life_hours,
            n_steps=n_steps_per_trajectory,
            rpm=rpm,
            fs_hz=fs_hz,
            duration_s=duration_s,
            bearing=bearing,
            seed=traj_seed,
        )
        for step in steps:
            vec = extract_feature_vector(step.acc_g, fs_hz=fs_hz, rpm=rpm, bearing=bearing)
            x_rows.append(vec)
            y_rul_frac.append(step.true_rul_hours / nominal_life_hours)
            traj_ids.append(tid)

    return np.vstack(x_rows), np.array(y_rul_frac), np.array(traj_ids)


def train_pdm_models(
    bearing_key: str = "skf_6205",
    fs_hz: float = 20000.0,
    n_samples_per_class: int = 110,
    n_rul_trajectories: int = 12,
    nominal_life_hours: float = 240.0,
    seed: int = 42,
) -> PDMModelBundle:
    """Train and evaluate the fault classifier and RUL regressor."""
    x_cls, y_cls = build_classification_dataset(
        n_samples_per_class=n_samples_per_class,
        bearing=bearing_key,
        fs_hz=fs_hz,
        seed=seed,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x_cls, y_cls, test_size=0.25, stratify=y_cls, random_state=seed
    )

    classifier = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=14,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    classifier.fit(x_train, y_train)
    y_pred = classifier.predict(x_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=list(FAULT_CLASSES))
    report = classification_report(
        y_test, y_pred, labels=list(FAULT_CLASSES), output_dict=True, zero_division=0
    )

    rf_est = classifier.named_steps["rf"]
    importances = sorted(
        zip(FEATURE_NAMES, [float(v) for v in rf_est.feature_importances_]),
        key=lambda item: item[1],
        reverse=True,
    )

    # Train RUL regressor with trajectory-level holdout split
    x_rul, y_rul, traj_ids = build_rul_dataset(
        n_trajectories=n_rul_trajectories,
        bearing=bearing_key,
        fs_hz=fs_hz,
        nominal_life_hours=nominal_life_hours,
        seed=seed + 66,
    )
    unique_tids = np.unique(traj_ids)
    n_holdout = max(2, len(unique_tids) // 4)
    test_tids = set(unique_tids[-n_holdout:])
    test_mask = np.array([tid in test_tids for tid in traj_ids])
    train_mask = ~test_mask

    rul_regressor = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf_reg",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=12,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rul_regressor.fit(x_rul[train_mask], y_rul[train_mask])
    rul_pred_test = np.clip(rul_regressor.predict(x_rul[test_mask]), 0.0, 1.0)

    true_h = y_rul[test_mask] * nominal_life_hours
    pred_h = rul_pred_test * nominal_life_hours

    metrics = EvaluationMetrics(
        accuracy=acc,
        macro_f1=macro_f1,
        confusion_matrix=cm,
        class_labels=FAULT_CLASSES,
        classification_report=report,
        feature_importances=importances,
        rul_mae_hours=float(mean_absolute_error(true_h, pred_h)),
        rul_rmse_hours=float(root_mean_squared_error(true_h, pred_h)),
        rul_r2=float(r2_score(true_h, pred_h)),
        n_train_samples=len(x_train),
        n_test_samples=len(x_test),
    )

    return PDMModelBundle(
        classifier=classifier,
        rul_regressor=rul_regressor,
        bearing_key=bearing_key,
        fs_hz=fs_hz,
        nominal_life_hours=nominal_life_hours,
        feature_names=FEATURE_NAMES,
        metrics=metrics,
    )


def evaluate_models(bundle: PDMModelBundle) -> pd.DataFrame:
    """Return per-class precision, recall, F1, and support as a DataFrame."""
    rows = []
    for label in bundle.metrics.class_labels:
        stats = bundle.metrics.classification_report.get(label, {})
        rows.append(
            {
                "Fault Class": label,
                "Precision": round(float(stats.get("precision", 0.0)), 4),
                "Recall": round(float(stats.get("recall", 0.0)), 4),
                "F1-Score": round(float(stats.get("f1-score", 0.0)), 4),
                "Support": int(stats.get("support", 0)),
            }
        )
    return pd.DataFrame(rows)


def save_bundle(bundle: PDMModelBundle, path: str | Path) -> Path:
    """Persist trained PDMModelBundle to disk using joblib."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    return out


def load_bundle(path: str | Path) -> PDMModelBundle:
    """Load a persisted PDMModelBundle from disk."""
    return joblib.load(Path(path))
