
"""
EARTHQUAKE AI - CHRONOLOGICAL PROBABILITY CALIBRATION

Experiment:
1. Train using historical data.
2. Fit isotonic calibration on a separate calibration period.
3. Select thresholds on a later validation period.
4. Evaluate on an untouched 2026 test period.

The target remains a 7-day, same-grid-cell M5+ event indicator.
This is an experimental research model, not an earthquake warning system.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "dataset" / "ml_features_5years.csv"

REPORT_DIR = ROOT / "reports" / "calibration_experiment_2026"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_OUTPUT = MODEL_DIR / "chronological_calibrated_model.pkl"

COMPARISON_OUTPUT = REPORT_DIR / "calibration_comparison.csv"
PREDICTIONS_OUTPUT = REPORT_DIR / "calibrated_test_predictions.csv"
METADATA_OUTPUT = REPORT_DIR / "calibration_metadata.json"

# Date boundaries.
# Each partition is separated from the next by 14 unused days.
TRAIN_END = "2025-09-16"

CALIBRATION_START = "2025-10-01"
CALIBRATION_END = "2025-10-31"

THRESHOLD_START = "2025-11-15"
THRESHOLD_END = "2025-12-17"

TEST_START = "2026-01-01"

# Reproducibility
RANDOM_STATE = 42

# Training negative sampling ratio.
NEGATIVE_TO_POSITIVE_RATIO = 5

# Random Forest settings
N_ESTIMATORS = 150
MAX_DEPTH = 16
MIN_SAMPLES_LEAF = 10

BASE_FEATURES = [
    "events_30d",
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d",
    "magnitude_4_plus_30d",
]

MODEL_FEATURES = BASE_FEATURES + [
    "latitude_sin",
    "latitude_cos",
    "longitude_sin",
    "longitude_cos",
]

# ============================================================
# GENERAL HELPERS
# ============================================================

def log(message):
    print(f"[CALIBRATION] {message}")

def load_dataset():
    log("Loading dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required = [
        "cell_id",
        "date",
        "target",
    ] + BASE_FEATURES

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
        utc=True
    ).dt.tz_convert(None)

    df["cell_id"] = pd.to_numeric(
        df["cell_id"],
        errors="coerce"
    )

    df["target"] = pd.to_numeric(
        df["target"],
        errors="coerce"
    )

    for column in BASE_FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["date", "cell_id", "target"]
    ).copy()

    df = df[
        (df["cell_id"] >= 0)
        & (df["cell_id"] < 2592)
    ].copy()

    df["cell_id"] = df["cell_id"].astype(int)

    df["target"] = df["target"].astype(int)

    df = df[df["target"].isin([0, 1])].copy()

    df[BASE_FEATURES] = df[BASE_FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df[BASE_FEATURES] = df[BASE_FEATURES].fillna(0)

    # Recover grid coordinates from cell_id.
    lat_bin = df["cell_id"] // 72
    lon_bin = df["cell_id"] % 72

    latitude = -90 + lat_bin * 5 + 2.5
    longitude = -180 + lon_bin * 5 + 2.5

    df["latitude_sin"] = np.sin(
        np.radians(latitude)
    )

    df["latitude_cos"] = np.cos(
        np.radians(latitude)
    )

    df["longitude_sin"] = np.sin(
        np.radians(longitude)
    )

    df["longitude_cos"] = np.cos(
        np.radians(longitude)
    )

    df = df.sort_values("date").reset_index(drop=True)

    log(f"Loaded {len(df):,} samples.")

    log(
        f"Dataset coverage: "
        f"{df['date'].min().date()} to "
        f"{df['date'].max().date()}"
    )

    log(
        f"Total positive samples: "
        f"{int(df['target'].sum()):,}"
    )

    return df

# ============================================================
# CHRONOLOGICAL SPLITTING
# ============================================================

def split_data(df):
    log("Creating chronological partitions...")

    train_end = pd.Timestamp(TRAIN_END)

    calibration_start = pd.Timestamp(CALIBRATION_START)
    calibration_end_exclusive = (
        pd.Timestamp(CALIBRATION_END)
        + pd.Timedelta(days=1)
    )

    threshold_start = pd.Timestamp(THRESHOLD_START)
    threshold_end_exclusive = (
        pd.Timestamp(THRESHOLD_END)
        + pd.Timedelta(days=1)
    )

    test_start = pd.Timestamp(TEST_START)

    train = df[
        df["date"] <= train_end
    ].copy()

    calibration = df[
        (df["date"] >= calibration_start)
        & (df["date"] < calibration_end_exclusive)
    ].copy()

    threshold_validation = df[
        (df["date"] >= threshold_start)
        & (df["date"] < threshold_end_exclusive)
    ].copy()

    test = df[
        df["date"] >= test_start
    ].copy()

    if any(
        part.empty
        for part in [
            train,
            calibration,
            threshold_validation,
            test,
        ]
    ):
        raise ValueError(
            "One or more chronological partitions are empty. "
            "Check the dataset date coverage."
        )

    # Require 14 unused calendar days between partitions.
    gaps = [
        (
            train["date"].max(),
            calibration["date"].min(),
            "training/calibration"
        ),
        (
            calibration["date"].max(),
            threshold_validation["date"].min(),
            "calibration/threshold validation"
        ),
        (
            threshold_validation["date"].max(),
            test["date"].min(),
            "threshold validation/test"
        ),
    ]

    for previous_end, next_start, label in gaps:
        unused_days = (
            next_start.normalize()
            - previous_end.normalize()
        ).days - 1

        if unused_days < 14:
            raise ValueError(
                f"Insufficient separation for {label}: "
                f"only {unused_days} unused days."
            )

    log("Chronological partitions created successfully.")

    for name, part in [
        ("TRAIN", train),
        ("CALIBRATION", calibration),
        ("THRESHOLD VALIDATION", threshold_validation),
        ("UNTOUCHED TEST", test),
    ]:
        log(
            f"{name}: "
            f"{part['date'].min().date()} to "
            f"{part['date'].max().date()} | "
            f"{len(part):,} samples | "
            f"{int(part['target'].sum()):,} positives"
        )

    return train, calibration, threshold_validation, test

# ============================================================
# TRAINING
# ============================================================

def train_model(train):
    log("Preparing training data...")

    positives = train[train["target"] == 1]

    negatives = train[train["target"] == 0]

    if positives.empty or negatives.empty:
        raise ValueError(
            "Training data must contain both positive and negative samples."
        )

    negative_count = min(
        len(negatives),
        len(positives) * NEGATIVE_TO_POSITIVE_RATIO
    )

    sampled_negatives = negatives.sample(
        n=negative_count,
        random_state=RANDOM_STATE
    )

    training_data = pd.concat(
        [positives, sampled_negatives],
        ignore_index=True
    )

    training_data = training_data.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    X_train = training_data[MODEL_FEATURES]
    y_train = training_data["target"]

    log(
        f"Training samples: {len(training_data):,}"
    )

    log(
        f"Training positives: {int(y_train.sum()):,}"
    )

    log(
        f"Training negatives: {int((y_train == 0).sum()):,}"
    )

    log("Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced_subsample",
        n_jobs=-1,
        max_samples=0.8,
        random_state=RANDOM_STATE,
    )

    model.fit(X_train, y_train)

    log("Random Forest training completed.")

    return model, training_data

# ============================================================
# PREDICTION
# ============================================================

def predict_raw(model, data):
    X = data[MODEL_FEATURES]

    return model.predict_proba(X)[:, 1]

# ============================================================
# THRESHOLD SELECTION
# ============================================================

def select_f1_threshold(y_true, probabilities):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    thresholds = np.unique(
        np.concatenate([
            np.linspace(0.01, 0.99, 300),
            probabilities
        ])
    )

    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, float(best_f1)

# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    name,
    y_true,
    probabilities,
    threshold,
    baseline_probability
):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    if len(np.unique(y_true)) > 1:
        roc_auc = roc_auc_score(
            y_true,
            probabilities
        )

        pr_auc = average_precision_score(
            y_true,
            probabilities
        )
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    result = {
        "model": name,
        "samples": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y_true,
                probabilities
            )
        ),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "training_prevalence_baseline_brier": float(
            brier_score_loss(
                y_true,
                np.full(
                    len(y_true),
                    baseline_probability
                )
            )
        ),
    }

    return result

# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    print()
    print("=" * 65)
    print("EARTHQUAKE AI PROBABILITY CALIBRATION EXPERIMENT")
    print("=" * 65)

    # 1. Load data.
    df = load_dataset()

    # 2. Chronological partitions.
    (
        train,
        calibration,
        threshold_validation,
        test,
    ) = split_data(df)

    # 3. Train model.
    model, training_data = train_model(train)

    # Baseline estimated only from training data.
    training_prevalence = float(
        train["target"].mean()
    )

    log(
        f"Training prevalence baseline: "
        f"{training_prevalence:.8f}"
    )

    # 4. Get raw calibration scores.
    log("Generating calibration-period scores...")

    calibration_raw = predict_raw(
        model,
        calibration
    )

    calibration_y = calibration["target"].to_numpy()

    # 5. Fit isotonic calibrator.
    log("Fitting isotonic probability calibrator...")

    calibrator = IsotonicRegression(
        y_min=0,
        y_max=1,
        out_of_bounds="clip"
    )

    calibrator.fit(
        calibration_raw,
        calibration_y
    )

    log("Isotonic calibration completed.")

    # 6. Separate threshold-validation period.
    log("Evaluating threshold-validation period...")

    validation_raw = predict_raw(
        model,
        threshold_validation
    )

    validation_calibrated = calibrator.predict(
        validation_raw
    )

    validation_y = threshold_validation[
        "target"
    ].to_numpy()

    raw_threshold, raw_validation_f1 = select_f1_threshold(
        validation_y,
        validation_raw
    )

    calibrated_threshold, calibrated_validation_f1 = (
        select_f1_threshold(
            validation_y,
            validation_calibrated
        )
    )

    log(
        f"Raw threshold: {raw_threshold:.6f} "
        f"(validation F1={raw_validation_f1:.6f})"
    )

    log(
        f"Calibrated threshold: {calibrated_threshold:.6f} "
        f"(validation F1={calibrated_validation_f1:.6f})"
    )

    # 7. Final untouched test.
    log("Evaluating untouched 2026 test period...")

    test_raw = predict_raw(
        model,
        test
    )

    test_calibrated = calibrator.predict(
        test_raw
    )

    test_y = test["target"].to_numpy()

    raw_metrics = calculate_metrics(
        "Raw Random Forest",
        test_y,
        test_raw,
        raw_threshold,
        training_prevalence
    )

    calibrated_metrics = calculate_metrics(
        "Isotonic Calibrated Random Forest",
        test_y,
        test_calibrated,
        calibrated_threshold,
        training_prevalence
    )

    baseline_metrics = calculate_metrics(
        "Training Prevalence Baseline",
        test_y,
        np.full(
            len(test_y),
            training_prevalence
        ),
        0.5,
        training_prevalence
    )

    comparison = pd.DataFrame([
        raw_metrics,
        calibrated_metrics,
        baseline_metrics,
    ])

    comparison.to_csv(
        COMPARISON_OUTPUT,
        index=False
    )

    # 8. Save detailed test predictions.
    predictions = test[
        [
            "cell_id",
            "date",
            "target",
        ]
    ].copy()

    predictions["raw_probability"] = test_raw

    predictions["calibrated_probability"] = (
        test_calibrated
    )

    predictions["raw_prediction"] = (
        test_raw >= raw_threshold
    ).astype(int)

    predictions["calibrated_prediction"] = (
        test_calibrated >= calibrated_threshold
    ).astype(int)

    predictions.to_csv(
        PREDICTIONS_OUTPUT,
        index=False
    )

    # 9. Save model package.
    metadata = {
        "experiment": "chronological_isotonic_calibration",
        "train_end": TRAIN_END,
        "calibration_start": CALIBRATION_START,
        "calibration_end": CALIBRATION_END,
        "threshold_validation_start": THRESHOLD_START,
        "threshold_validation_end": THRESHOLD_END,
        "test_start": TEST_START,
        "training_prevalence": training_prevalence,
        "raw_threshold": raw_threshold,
        "calibrated_threshold": calibrated_threshold,
        "raw_validation_f1": raw_validation_f1,
        "calibrated_validation_f1": calibrated_validation_f1,
        "test_samples": int(len(test)),
        "test_positives": int(test_y.sum()),
        "test_prevalence": float(test_y.mean()),
        "note": (
            "Retrospective cell-day classification experiment. "
            "Not a reliable earthquake prediction or warning system."
        ),
    }

    model_package = {
        "model": model,
        "calibrator": calibrator,
        "features": MODEL_FEATURES,
        "raw_threshold": raw_threshold,
        "calibrated_threshold": calibrated_threshold,
        "metadata": metadata,
    }

    joblib.dump(
        model_package,
        MODEL_OUTPUT
    )

    with open(
        METADATA_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    # 10. Print results.
    print()
    print("=" * 65)
    print("UNTOUCHED TEST RESULTS")
    print("=" * 65)

    display_columns = [
        "model",
        "precision",
        "recall",
        "f1",
        "brier_score",
        "roc_auc",
        "pr_auc",
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    raw_brier = raw_metrics["brier_score"]
    calibrated_brier = calibrated_metrics["brier_score"]
    baseline_brier = raw_metrics[
        "training_prevalence_baseline_brier"
    ]

    print()
    print("=" * 65)
    print("CALIBRATION ANALYSIS")
    print("=" * 65)

    print(f"Raw Brier score:        {raw_brier:.6f}")
    print(f"Calibrated Brier score: {calibrated_brier:.6f}")
    print(f"Baseline Brier score:   {baseline_brier:.6f}")

    if calibrated_brier < raw_brier:
        print(
            "\nRESULT: Isotonic calibration improved "
            "the Brier score on the untouched test set."
        )
    else:
        print(
            "\nRESULT: Isotonic calibration did NOT improve "
            "the Brier score on the untouched test set."
        )

    if calibrated_brier < baseline_brier:
        print(
            "The calibrated model beats the training-prevalence "
            "baseline on Brier score."
        )
    else:
        print(
            "The calibrated model does NOT beat the "
            "training-prevalence baseline on Brier score."
        )

    print()
    print("FILES SAVED:")
    print(COMPARISON_OUTPUT)
    print(PREDICTIONS_OUTPUT)
    print(METADATA_OUTPUT)
    print(MODEL_OUTPUT)

    print()
    print("=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

if __name__ == "__main__":
    main()