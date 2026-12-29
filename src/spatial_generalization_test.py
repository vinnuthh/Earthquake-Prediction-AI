
"""
EARTHQUAKE AI - SPATIAL GENERALIZATION EXPERIMENT

Purpose:
Test whether the model generalizes to geographic blocks
that were completely excluded from model training.

Spatial design:
- Global grid: 5° x 5°
- Spatial blocks: 15° x 15° (3 x 3 grid cells)
- Randomly hold out 20% of spatial blocks.
- Training, calibration and threshold validation use
  only the remaining geographic blocks.
- Final test uses only held-out geographic blocks in 2026.

This is a retrospective research experiment, not a
reliable earthquake prediction or warning system.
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
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "dataset" / "ml_features_5years.csv"

OUTPUT_DIR = ROOT / "reports" / "spatial_generalization_2026"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_OUTPUT = MODEL_DIR / "spatial_generalization_model.pkl"

METRICS_OUTPUT = OUTPUT_DIR / "spatial_metrics.csv"
PREDICTIONS_OUTPUT = OUTPUT_DIR / "spatial_test_predictions.csv"
BLOCKS_OUTPUT = OUTPUT_DIR / "held_out_spatial_blocks.csv"
METADATA_OUTPUT = OUTPUT_DIR / "spatial_metadata.json"

# Chronological partitions
TRAIN_END = "2025-09-16"

CALIBRATION_START = "2025-10-01"
CALIBRATION_END = "2025-10-31"

THRESHOLD_START = "2025-11-15"
THRESHOLD_END = "2025-12-17"

TEST_START = "2026-01-01"

# Spatial configuration
GRID_CELLS_PER_BLOCK = 3
HOLDOUT_FRACTION = 0.20
SPATIAL_RANDOM_STATE = 42

# Model configuration
MODEL_RANDOM_STATE = 42
NEGATIVE_TO_POSITIVE_RATIO = 5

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

FEATURES = BASE_FEATURES + [
    "latitude_sin",
    "latitude_cos",
    "longitude_sin",
    "longitude_cos",
]

# ============================================================
# LOGGING
# ============================================================

def log(message):
    print(f"[SPATIAL TEST] {message}")

# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():

    log("Loading feature dataset...")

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

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
        utc=True
    ).dt.tz_convert(None)

    numeric_columns = [
        "cell_id",
        "target",
    ] + BASE_FEATURES

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["date", "cell_id", "target"]
    ).copy()

    df = df[
        df["cell_id"].between(0, 2591)
    ].copy()

    df["cell_id"] = df["cell_id"].astype(int)
    df["target"] = df["target"].astype(int)

    df = df[df["target"].isin([0, 1])].copy()

    df[BASE_FEATURES] = df[BASE_FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df[BASE_FEATURES] = df[BASE_FEATURES].fillna(0)

    # Recover grid coordinates.
    lat_bin = df["cell_id"] // 72
    lon_bin = df["cell_id"] % 72

    df["latitude"] = (
        -90 + lat_bin * 5 + 2.5
    )

    df["longitude"] = (
        -180 + lon_bin * 5 + 2.5
    )

    # Spatial block indices.
    df["lat_block"] = (
        lat_bin // GRID_CELLS_PER_BLOCK
    )

    df["lon_block"] = (
        lon_bin // GRID_CELLS_PER_BLOCK
    )

    # 24 blocks in each direction.
    df["block_id"] = (
        df["lat_block"] * 24
        + df["lon_block"]
    )

    # Cyclical geographic features.
    df["latitude_sin"] = np.sin(
        np.radians(df["latitude"])
    )

    df["latitude_cos"] = np.cos(
        np.radians(df["latitude"])
    )

    df["longitude_sin"] = np.sin(
        np.radians(df["longitude"])
    )

    df["longitude_cos"] = np.cos(
        np.radians(df["longitude"])
    )

    df = df.sort_values(
        "date"
    ).reset_index(drop=True)

    log(f"Loaded {len(df):,} samples.")

    log(
        f"Coverage: {df['date'].min().date()} "
        f"to {df['date'].max().date()}"
    )

    log(
        f"Total positive samples: "
        f"{int(df['target'].sum()):,}"
    )

    log(
        f"Spatial blocks represented: "
        f"{df['block_id'].nunique():,}"
    )

    return df

# ============================================================
# SPATIAL HOLDOUT
# ============================================================

def create_spatial_holdout(df):

    log("Creating spatially held-out blocks...")

    all_blocks = np.sort(
        df["block_id"].unique()
    )

    rng = np.random.default_rng(
        SPATIAL_RANDOM_STATE
    )

    number_of_heldout = max(
        1,
        int(np.ceil(
            len(all_blocks) * HOLDOUT_FRACTION
        ))
    )

    heldout_blocks = np.sort(
        rng.choice(
            all_blocks,
            size=number_of_heldout,
            replace=False
        )
    )

    heldout_set = set(
        heldout_blocks.tolist()
    )

    df = df.copy()

    df["is_heldout"] = (
        df["block_id"].isin(heldout_set)
    )

    training_geography = df[
        ~df["is_heldout"]
    ].copy()

    heldout_geography = df[
        df["is_heldout"]
    ].copy()

    if training_geography.empty or heldout_geography.empty:
        raise ValueError(
            "Spatial partition produced an empty dataset."
        )

    if set(training_geography["block_id"]).intersection(
        set(heldout_geography["block_id"])
    ):
        raise ValueError(
            "Spatial leakage detected: blocks overlap."
        )

    block_table = pd.DataFrame({
        "block_id": heldout_blocks
    })

    block_table["lat_block"] = (
        block_table["block_id"] // 24
    )

    block_table["lon_block"] = (
        block_table["block_id"] % 24
    )

    block_table["south_latitude"] = (
        -90
        + block_table["lat_block"] * 15
    )

    block_table["north_latitude"] = (
        block_table["south_latitude"] + 15
    )

    block_table["west_longitude"] = (
        -180
        + block_table["lon_block"] * 15
    )

    block_table["east_longitude"] = (
        block_table["west_longitude"] + 15
    )

    block_table.to_csv(
        BLOCKS_OUTPUT,
        index=False
    )

    log(
        f"Total blocks: {len(all_blocks):,}"
    )

    log(
        f"Held-out blocks: {len(heldout_blocks):,}"
    )

    log(
        f"Training geography samples: "
        f"{len(training_geography):,}"
    )

    log(
        f"Held-out geography samples: "
        f"{len(heldout_geography):,}"
    )

    return (
        training_geography,
        heldout_geography,
        block_table
    )

# ============================================================
# TEMPORAL PARTITIONS
# ============================================================

def create_temporal_partitions(training_geography):

    log(
        "Creating time partitions within training geography..."
    )

    train = training_geography[
        training_geography["date"]
        <= pd.Timestamp(TRAIN_END)
    ].copy()

    calibration = training_geography[
        (
            training_geography["date"]
            >= pd.Timestamp(CALIBRATION_START)
        )
        &
        (
            training_geography["date"]
            <= pd.Timestamp(CALIBRATION_END)
        )
    ].copy()

    threshold_validation = training_geography[
        (
            training_geography["date"]
            >= pd.Timestamp(THRESHOLD_START)
        )
        &
        (
            training_geography["date"]
            <= pd.Timestamp(THRESHOLD_END)
        )
    ].copy()

    test_start = pd.Timestamp(TEST_START)

    if any(
        part.empty
        for part in [
            train,
            calibration,
            threshold_validation
        ]
    ):
        raise ValueError(
            "A training-side temporal partition is empty."
        )

    # Verify separation between time partitions.
    partitions = [
        ("TRAIN", train, "CALIBRATION", calibration),
        (
            "CALIBRATION",
            calibration,
            "THRESHOLD VALIDATION",
            threshold_validation
        ),
    ]

    for (
        previous_name,
        previous,
        next_name,
        next_part
    ) in partitions:

        gap = (
            next_part["date"].min().normalize()
            - previous["date"].max().normalize()
        ).days - 1

        if gap < 14:
            raise ValueError(
                f"Insufficient temporal gap between "
                f"{previous_name} and {next_name}: "
                f"{gap} days."
            )

    gap_to_test = (
        test_start
        - threshold_validation["date"].max().normalize()
    ).days - 1

    if gap_to_test < 14:
        raise ValueError(
            "Insufficient temporal separation before test."
        )

    log(
        f"TRAIN: {train['date'].min().date()} "
        f"to {train['date'].max().date()} | "
        f"{len(train):,} samples"
    )

    log(
        f"CALIBRATION: {calibration['date'].min().date()} "
        f"to {calibration['date'].max().date()} | "
        f"{len(calibration):,} samples"
    )

    log(
        f"THRESHOLD VALIDATION: "
        f"{threshold_validation['date'].min().date()} "
        f"to {threshold_validation['date'].max().date()} | "
        f"{len(threshold_validation):,} samples"
    )

    return train, calibration, threshold_validation

# ============================================================
# MODEL TRAINING
# ============================================================

def train_model(train):

    log("Preparing training samples...")

    positives = train[
        train["target"] == 1
    ]

    negatives = train[
        train["target"] == 0
    ]

    if positives.empty or negatives.empty:
        raise ValueError(
            "Training partition must contain both classes."
        )

    negative_count = min(
        len(negatives),
        len(positives) * NEGATIVE_TO_POSITIVE_RATIO
    )

    sampled_negatives = negatives.sample(
        n=negative_count,
        random_state=MODEL_RANDOM_STATE
    )

    training_data = pd.concat(
        [
            positives,
            sampled_negatives
        ],
        ignore_index=True
    )

    training_data = training_data.sample(
        frac=1,
        random_state=MODEL_RANDOM_STATE
    ).reset_index(drop=True)

    X = training_data[FEATURES]
    y = training_data["target"]

    log(
        f"Training records: {len(training_data):,}"
    )

    log(
        f"Positive records: {int(y.sum()):,}"
    )

    log(
        f"Negative records: {int((y == 0).sum()):,}"
    )

    log("Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced_subsample",
        n_jobs=-1,
        max_samples=0.8,
        random_state=MODEL_RANDOM_STATE
    )

    model.fit(X, y)

    log("Training completed.")

    return model

# ============================================================
# PREDICTION
# ============================================================

def predict_probabilities(model, data):

    return model.predict_proba(
        data[FEATURES]
    )[:, 1]

# ============================================================
# THRESHOLD SELECTION
# ============================================================

def select_threshold(y_true, probabilities):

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

    if len(np.unique(y_true)) == 2:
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

    return {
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
        "baseline_brier": float(
            brier_score_loss(
                y_true,
                np.full(
                    len(y_true),
                    baseline_probability
                )
            )
        )
    }

# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print()
    print("=" * 70)
    print("EARTHQUAKE AI - SPATIAL GENERALIZATION TEST")
    print("=" * 70)

    # 1. Load data.
    df = load_dataset()

    # 2. Hold out complete geographic blocks.
    (
        training_geography,
        heldout_geography,
        block_table
    ) = create_spatial_holdout(df)

    # 3. Create time partitions only in training geography.
    (
        train,
        calibration,
        threshold_validation
    ) = create_temporal_partitions(
        training_geography
    )

    # 4. Test only held-out cells in 2026.
    test = heldout_geography[
        heldout_geography["date"]
        >= pd.Timestamp(TEST_START)
    ].copy()

    if test.empty:
        raise ValueError(
            "No 2026 samples found in held-out geography."
        )

    if test["target"].nunique() < 2:
        raise ValueError(
            "Held-out test must contain both target classes."
        )

    if set(train["block_id"]).intersection(
        set(test["block_id"])
    ):
        raise ValueError(
            "Spatial leakage detected between train and test."
        )

    log(
        f"UNSEEN GEOGRAPHIC TEST: "
        f"{test['date'].min().date()} to "
        f"{test['date'].max().date()} | "
        f"{len(test):,} samples | "
        f"{int(test['target'].sum()):,} positives"
    )

    # 5. Train model on training geography only.
    model = train_model(train)

    training_prevalence = float(
        train["target"].mean()
    )

    log(
        f"Training-geography prevalence: "
        f"{training_prevalence:.8f}"
    )

    # 6. Fit calibrator on calibration geography.
    log("Fitting isotonic calibrator...")

    calibration_raw = predict_probabilities(
        model,
        calibration
    )

    calibrator = IsotonicRegression(
        y_min=0,
        y_max=1,
        out_of_bounds="clip"
    )

    calibrator.fit(
        calibration_raw,
        calibration["target"].to_numpy()
    )

    log("Calibrator fitted.")

    # 7. Choose threshold using later validation geography.
    log("Selecting threshold on validation geography...")

    validation_raw = predict_probabilities(
        model,
        threshold_validation
    )

    validation_calibrated = calibrator.predict(
        validation_raw
    )

    validation_y = threshold_validation[
        "target"
    ].to_numpy()

    raw_threshold, raw_validation_f1 = select_threshold(
        validation_y,
        validation_raw
    )

    calibrated_threshold, calibrated_validation_f1 = (
        select_threshold(
            validation_y,
            validation_calibrated
        )
    )

    log(
        f"Raw threshold: {raw_threshold:.6f} | "
        f"F1: {raw_validation_f1:.6f}"
    )

    log(
        f"Calibrated threshold: {calibrated_threshold:.6f} | "
        f"F1: {calibrated_validation_f1:.6f}"
    )

    # 8. Evaluate held-out geography.
    log("Evaluating unseen geographic blocks...")

    test_raw = predict_probabilities(
        model,
        test
    )

    test_calibrated = calibrator.predict(
        test_raw
    )

    test_y = test["target"].to_numpy()

    raw_metrics = calculate_metrics(
        "Spatial Holdout - Raw",
        test_y,
        test_raw,
        raw_threshold,
        training_prevalence
    )

    calibrated_metrics = calculate_metrics(
        "Spatial Holdout - Isotonic",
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
        baseline_metrics
    ])

    comparison.to_csv(
        METRICS_OUTPUT,
        index=False
    )

    # 9. Save predictions.
    predictions = test[
        [
            "cell_id",
            "block_id",
            "latitude",
            "longitude",
            "date",
            "target"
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

    # 10. Save model package.
    metadata = {
        "experiment": "spatial_block_holdout",
        "grid_size_degrees": 5,
        "spatial_block_size_degrees": 15,
        "holdout_fraction": HOLDOUT_FRACTION,
        "spatial_random_state": SPATIAL_RANDOM_STATE,
        "total_blocks": int(
            df["block_id"].nunique()
        ),
        "heldout_blocks": int(
            len(block_table)
        ),
        "train_end": TRAIN_END,
        "calibration_start": CALIBRATION_START,
        "calibration_end": CALIBRATION_END,
        "threshold_validation_start": THRESHOLD_START,
        "threshold_validation_end": THRESHOLD_END,
        "test_start": TEST_START,
        "training_prevalence": training_prevalence,
        "raw_threshold": raw_threshold,
        "calibrated_threshold": calibrated_threshold,
        "test_samples": int(len(test)),
        "test_positives": int(test_y.sum()),
        "test_prevalence": float(test_y.mean()),
        "note": (
            "Held-out 15-degree geographic blocks. "
            "Retrospective cell-day experiment, not a "
            "reliable earthquake prediction system."
        )
    }

    package = {
        "model": model,
        "calibrator": calibrator,
        "features": FEATURES,
        "raw_threshold": raw_threshold,
        "calibrated_threshold": calibrated_threshold,
        "metadata": metadata
    }

    joblib.dump(
        package,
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

    # 11. Display results.
    print()
    print("=" * 70)
    print("UNSEEN GEOGRAPHIC TEST RESULTS")
    print("=" * 70)

    display_columns = [
        "model",
        "samples",
        "positives",
        "precision",
        "recall",
        "f1",
        "brier_score",
        "baseline_brier",
        "roc_auc",
        "pr_auc"
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print()
    print("=" * 70)
    print("SPATIAL GENERALIZATION ANALYSIS")
    print("=" * 70)

    print(
        f"Training prevalence: "
        f"{training_prevalence:.6f}"
    )

    print(
        f"Held-out test prevalence: "
        f"{test_y.mean():.6f}"
    )

    print(
        f"Raw Brier: "
        f"{raw_metrics['brier_score']:.6f}"
    )

    print(
        f"Calibrated Brier: "
        f"{calibrated_metrics['brier_score']:.6f}"
    )

    print(
        f"Training prevalence baseline Brier: "
        f"{calibrated_metrics['baseline_brier']:.6f}"
    )

    if (
        calibrated_metrics["brier_score"]
        < calibrated_metrics["baseline_brier"]
    ):
        print(
            "\nThe calibrated model beats the "
            "training-prevalence baseline on this "
            "spatial holdout test."
        )
    else:
        print(
            "\nThe calibrated model does NOT beat the "
            "training-prevalence baseline on this "
            "spatial holdout test."
        )

    print()
    print("FILES SAVED:")

    print(METRICS_OUTPUT)
    print(PREDICTIONS_OUTPUT)
    print(BLOCKS_OUTPUT)
    print(METADATA_OUTPUT)
    print(MODEL_OUTPUT)

    print()
    print("=" * 70)
    print("SPATIAL GENERALIZATION EXPERIMENT COMPLETED")
    print("=" * 70)

if __name__ == "__main__":
    main()