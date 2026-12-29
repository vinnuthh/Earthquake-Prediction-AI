
from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve
)

warnings.filterwarnings("ignore")

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "dataset" / "ml_features_5years.csv"

MODEL_DIR = ROOT / "models"

REPORT_DIR = ROOT / "reports" / "chronological_backtest_2026"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

# Validation dates are used for threshold selection.
VALIDATION_START = "2025-10-01"
VALIDATION_END = "2025-12-17"

# The test period is completely excluded from training
# and threshold selection.
TEST_START = "2026-01-01"

# The target looks forward seven days.
TARGET_WINDOW_DAYS = 7

# Seven-day separation between target windows.
GAP_DAYS = 7

# Negative sampling ratio for training only.
NEGATIVE_TO_POSITIVE_RATIO = 5

RANDOM_STATE = 42

FEATURES = [
    "events_30d",
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d",
    "magnitude_4_plus_30d",
    "latitude_sin",
    "latitude_cos",
    "longitude_sin",
    "longitude_cos"
]

REQUIRED_COLUMNS = [
    "cell_id",
    "date",
    "events_30d",
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d",
    "magnitude_4_plus_30d",
    "target"
]

# ============================================================
# UTILITY
# ============================================================

def log(message):

    print(f"[BACKTEST] {message}")

def check_file():

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    log("Loading five-year feature dataset...")

    df = pd.read_csv(
        DATA_FILE,
        usecols=REQUIRED_COLUMNS
    )

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    numeric_columns = [
        "cell_id",
        "events_30d",
        "average_magnitude_30d",
        "max_magnitude_30d",
        "average_depth_30d",
        "magnitude_4_plus_30d",
        "target"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["date", "cell_id", "target"]
    ).copy()

    df = df[
        df["target"].isin([0, 1])
    ].copy()

    df["cell_id"] = df["cell_id"].astype(int)
    df["target"] = df["target"].astype(int)

    df = df[
        df["cell_id"].between(0, 2591)
    ].copy()

    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:

        raise ValueError("Dataset contains no valid samples.")

    log(f"Loaded {len(df):,} samples.")

    log(
        f"Date coverage: {df['date'].min()} "
        f"to {df['date'].max()}"
    )

    return df

# ============================================================
# PREPARE MODEL FEATURES
# ============================================================

def prepare_features(df):

    data = df.copy()

    data["lat_bin"] = data["cell_id"] // 72
    data["lon_bin"] = data["cell_id"] % 72

    data["latitude"] = (
        -90 + data["lat_bin"] * 5 + 2.5
    )

    data["longitude"] = (
        -180 + data["lon_bin"] * 5 + 2.5
    )

    latitude_radians = np.radians(data["latitude"])
    longitude_radians = np.radians(data["longitude"])

    data["latitude_sin"] = np.sin(latitude_radians)
    data["latitude_cos"] = np.cos(latitude_radians)

    data["longitude_sin"] = np.sin(longitude_radians)
    data["longitude_cos"] = np.cos(longitude_radians)

    X = data[FEATURES].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(0)

    return X

# ============================================================
# TEMPORAL SPLIT
# ============================================================

def create_temporal_splits(df):

    validation_start = pd.Timestamp(
        VALIDATION_START,
        tz="UTC"
    )

    validation_end = (
        pd.Timestamp(VALIDATION_END, tz="UTC")
        + pd.Timedelta(days=1)
    )

    test_start = pd.Timestamp(
        TEST_START,
        tz="UTC"
    )

    # Training labels must finish before validation starts.
    train_end_exclusive = (
        validation_start
        - pd.Timedelta(days=GAP_DAYS + TARGET_WINDOW_DAYS)
    )

    # Validation labels must finish before testing starts.
    validation_end_exclusive = (
        test_start
        - pd.Timedelta(days=GAP_DAYS + TARGET_WINDOW_DAYS)
    )

    train = df[
        df["date"] < train_end_exclusive
    ].copy()

    validation = df[
        (df["date"] >= validation_start)
        & (df["date"] < validation_end)
    ].copy()

    test = df[
        df["date"] >= test_start
    ].copy()

    if train.empty or validation.empty or test.empty:

        raise ValueError(
            "One or more temporal splits are empty. "
            "Check dataset coverage and experiment dates."
        )

    if validation_end > validation_end_exclusive:

        raise ValueError(
            "Validation period overlaps the required test gap. "
            "Reduce VALIDATION_END or move TEST_START."
        )

    if train["date"].max() >= validation_start:

        raise ValueError(
            "Training data overlaps the validation period."
        )

    if validation["date"].max() >= test_start:

        raise ValueError(
            "Validation data overlaps the test period."
        )

    log("Temporal split created.")

    log(
        f"TRAIN: {train['date'].min().date()} "
        f"to {train['date'].max().date()}"
    )

    log(
        f"VALIDATION: {validation['date'].min().date()} "
        f"to {validation['date'].max().date()}"
    )

    log(
        f"TEST: {test['date'].min().date()} "
        f"to {test['date'].max().date()}"
    )

    return train, validation, test

# ============================================================
# TRAINING DATA SAMPLING
# ============================================================

def sample_training_data(train):

    log("Preparing training sample...")

    positives = train[
        train["target"] == 1
    ]

    negatives = train[
        train["target"] == 0
    ]

    positive_count = len(positives)

    if positive_count == 0:

        raise ValueError(
            "No positive samples in training data."
        )

    maximum_negatives = min(
        len(negatives),
        positive_count * NEGATIVE_TO_POSITIVE_RATIO
    )

    sampled_negatives = negatives.sample(
        n=maximum_negatives,
        random_state=RANDOM_STATE
    )

    sampled = pd.concat(
        [positives, sampled_negatives],
        ignore_index=True
    )

    sampled = sampled.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    log(f"Training positives: {len(positives):,}")
    log(f"Training negatives available: {len(negatives):,}")
    log(f"Training negatives sampled: {len(sampled_negatives):,}")
    log(f"Final training samples: {len(sampled):,}")

    return sampled

# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

def train_model(train):

    sampled = sample_training_data(train)

    X_train = prepare_features(sampled)
    y_train = sampled["target"].to_numpy()

    log("Training chronological Random Forest...")

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_samples=0.8
    )

    start_time = time.time()

    model.fit(
        X_train,
        y_train
    )

    elapsed = time.time() - start_time

    log(
        f"Training completed in {elapsed / 60:.2f} minutes."
    )

    return model

# ============================================================
# GET POSITIVE CLASS SCORES
# ============================================================

def get_scores(model, df):

    X = prepare_features(df)

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    if 1 not in classes:

        raise ValueError(
            "Model does not contain positive class 1."
        )

    positive_index = classes.index(1)

    return probabilities[:, positive_index]

# ============================================================
# SELECT THRESHOLD USING VALIDATION ONLY
# ============================================================

def choose_threshold(y_true, scores):

    log("Selecting threshold using validation data only...")

    if len(np.unique(y_true)) < 2:

        raise ValueError(
            "Validation needs both positive and negative samples."
        )

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        scores
    )

    if len(thresholds) == 0:

        raise ValueError(
            "Unable to calculate validation thresholds."
        )

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    best_index = int(np.argmax(f1_values))

    best_threshold = float(
        thresholds[best_index]
    )

    log(
        f"Selected validation threshold: {best_threshold:.6f}"
    )

    log(
        f"Validation F1 at selected threshold: "
        f"{f1_values[best_index]:.4f}"
    )

    return best_threshold

# ============================================================
# EVALUATION
# ============================================================

def calculate_metrics(y_true, scores, threshold):

    predictions = (
        scores >= threshold
    ).astype(int)

    metrics = {
        "samples": int(len(y_true)),
        "positive_samples": int(np.sum(y_true)),
        "negative_samples": int(np.sum(y_true == 0)),
        "prevalence": float(np.mean(y_true)),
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
                scores
            )
        )
    }

    if len(np.unique(y_true)) == 2:

        metrics["roc_auc"] = float(
            roc_auc_score(
                y_true,
                scores
            )
        )

        metrics["pr_auc"] = float(
            average_precision_score(
                y_true,
                scores
            )
        )

    else:

        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics["true_negative"] = int(tn)
    metrics["false_positive"] = int(fp)
    metrics["false_negative"] = int(fn)
    metrics["true_positive"] = int(tp)

    baseline_score = float(np.mean(y_true))

    metrics["baseline_brier"] = float(
        brier_score_loss(
            y_true,
            np.full(len(y_true), baseline_score)
        )
    )

    return metrics

# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(model):

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    output = REPORT_DIR / "feature_importance.csv"

    importance.to_csv(
        output,
        index=False
    )

    log(f"Feature importance saved: {output}")

    return importance

# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

def save_test_predictions(test, scores, threshold):

    output = pd.DataFrame({
        "date": test["date"].values,
        "cell_id": test["cell_id"].values,
        "actual_target": test["target"].values,
        "model_score": scores,
        "predicted_target": (
            scores >= threshold
        ).astype(int)
    })

    output["lat_bin"] = output["cell_id"] // 72
    output["lon_bin"] = output["cell_id"] % 72

    output["latitude"] = (
        -90 + output["lat_bin"] * 5 + 2.5
    )

    output["longitude"] = (
        -180 + output["lon_bin"] * 5 + 2.5
    )

    path = REPORT_DIR / "test_predictions.csv"

    output.to_csv(
        path,
        index=False
    )

    log(f"Test predictions saved: {path}")

# ============================================================
# SAVE MODEL PACKAGE
# ============================================================

def save_model(model, threshold, metadata):

    package = {
        "model": model,
        "features": FEATURES,
        "threshold": threshold,
        "metadata": metadata
    }

    output = MODEL_DIR / "chronological_backtest_model.pkl"

    joblib.dump(
        package,
        output
    )

    log(f"Model saved: {output}")

# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("CHRONOLOGICAL EARTHQUAKE MODEL BACKTEST")
    print("=" * 65)

    check_file()

    df = load_dataset()

    train, validation, test = create_temporal_splits(df)

    # Training uses only earlier dates.
    model = train_model(train)

    # Validation selects the threshold.
    log("Scoring validation dataset...")

    validation_scores = get_scores(
        model,
        validation
    )

    validation_threshold = choose_threshold(
        validation["target"].to_numpy(),
        validation_scores
    )

    validation_metrics = calculate_metrics(
        validation["target"].to_numpy(),
        validation_scores,
        validation_threshold
    )

    # Test remains untouched until this point.
    log("Scoring completely held-out test dataset...")

    test_scores = get_scores(
        model,
        test
    )

    test_metrics = calculate_metrics(
        test["target"].to_numpy(),
        test_scores,
        validation_threshold
    )

    # Baseline comparison.
    test_metrics["baseline_method"] = (
        "Constant test-set prevalence"
    )

    test_metrics["model_brier_beats_baseline"] = (
        test_metrics["brier_score"]
        < test_metrics["baseline_brier"]
    )

    # Save reports.
    metrics_comparison = pd.DataFrame([
        {
            "dataset": "validation",
            **validation_metrics
        },
        {
            "dataset": "unseen_test",
            **test_metrics
        }
    ])

    metrics_path = REPORT_DIR / "backtest_metrics.csv"

    metrics_comparison.to_csv(
        metrics_path,
        index=False
    )

    with open(
        REPORT_DIR / "backtest_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "training_end_exclusive": (
                    train["date"].max().isoformat()
                ),
                "validation_start": VALIDATION_START,
                "validation_end": VALIDATION_END,
                "test_start": TEST_START,
                "target_window_days": TARGET_WINDOW_DAYS,
                "gap_days": GAP_DAYS,
                "negative_to_positive_ratio": (
                    NEGATIVE_TO_POSITIVE_RATIO
                ),
                "threshold_selected_on": "validation",
                "threshold": validation_threshold,
                "test_metrics": test_metrics
            },
            file,
            indent=4
        )

    save_test_predictions(
        test,
        test_scores,
        validation_threshold
    )

    save_feature_importance(model)

    save_model(
        model,
        validation_threshold,
        {
            "training_end": str(train["date"].max()),
            "validation_start": VALIDATION_START,
            "validation_end": VALIDATION_END,
            "test_start": TEST_START,
            "threshold_selected_on": "validation",
            "experiment": "chronological_backtest"
        }
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n")
    print("=" * 65)
    print("CHRONOLOGICAL BACKTEST RESULTS")
    print("=" * 65)

    print("\nVALIDATION RESULTS")

    for key, value in validation_metrics.items():

        print(f"{key:25s}: {value}")

    print("\nUNSEEN TEST RESULTS")

    for key, value in test_metrics.items():

        print(f"{key:25s}: {value}")

    print("\n")
    print("=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print(f"\nMetrics: {metrics_path}")

    print(
        "\nModel: "
        f"{MODEL_DIR / 'chronological_backtest_model.pkl'}"
    )

    print(
        "\nReports folder: "
        f"{REPORT_DIR}"
    )

    print("\nIMPORTANT:")
    print(
        "The results are retrospective cell-day classification "
        "metrics, not proof of reliable earthquake prediction."
    )

if __name__ == "__main__":

    main()