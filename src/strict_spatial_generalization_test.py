
from pathlib import Path
import json
import time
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
    precision_recall_curve,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "dataset" / "ml_features_5years.csv"

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "strict_spatial_generalization_2026"
)

MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

METRICS_FILE = OUTPUT_DIR / "strict_spatial_metrics.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "strict_spatial_predictions.csv"
BLOCKS_FILE = OUTPUT_DIR / "strict_spatial_blocks.csv"
METADATA_FILE = OUTPUT_DIR / "strict_spatial_metadata.json"

MODEL_FILE = MODEL_DIR / "strict_spatial_model.pkl"

RANDOM_STATE = 42
NEGATIVE_RATIO = 5

N_ESTIMATORS = 150
MAX_DEPTH = 16
MIN_SAMPLES_LEAF = 10

# The 15-degree spatial block grid contains:
# 12 latitude rows x 24 longitude columns = 288 blocks.

LAT_BLOCKS = 12
LON_BLOCKS = 24

# A contiguous 6 x 10 geographic rectangle.
# Latitude block rows 3 through 8.
# Longitude block columns 8 through 17.
#
# Each block is 15 degrees wide.
# Held-out area:
# Latitude: -45 to +45 degrees
# Longitude: -60 to +90 degrees.

HELDOUT_LAT_MIN = 3
HELDOUT_LAT_MAX = 8

HELDOUT_LON_MIN = 8
HELDOUT_LON_MAX = 17

# One-block geographic buffer surrounding the test rectangle.
BUFFER_WIDTH = 1

# Chronological partitions.
TRAIN_START = "2022-01-24"
TRAIN_END = "2025-09-16"

CALIBRATION_START = "2025-10-01"
CALIBRATION_END = "2025-10-31"

VALIDATION_START = "2025-11-15"
VALIDATION_END = "2025-12-17"

TEST_START = "2026-01-01"
TEST_END = "2026-12-18"

FEATURES = [
    "events_30d",
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d",
    "magnitude_4_plus_30d",
    "latitude_sin",
    "latitude_cos",
    "longitude_sin",
    "longitude_cos",
]

REQUIRED_COLUMNS = [
    "cell_id",
    "date",
    "events_30d",
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d",
    "magnitude_4_plus_30d",
    "target",
]


# ============================================================
# LOGGING
# ============================================================

def log(message):
    print(f"[STRICT SPATIAL] {message}", flush=True)


def print_header(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


# ============================================================
# SPATIAL BLOCK ASSIGNMENT
# ============================================================

def calculate_block_id(cell_id):
    lat_bin = cell_id // 72
    lon_bin = cell_id % 72

    lat_block = lat_bin // 3
    lon_block = lon_bin // 3

    return lat_block * LON_BLOCKS + lon_block


def get_block_coordinates(block_id):
    lat_block = block_id // LON_BLOCKS
    lon_block = block_id % LON_BLOCKS

    south = -90 + lat_block * 15
    north = south + 15

    west = -180 + lon_block * 15
    east = west + 15

    return south, north, west, east


def create_spatial_groups():
    heldout = set()
    buffer_blocks = set()

    for lat_block in range(LAT_BLOCKS):
        for lon_block in range(LON_BLOCKS):

            block_id = (
                lat_block * LON_BLOCKS
                + lon_block
            )

            is_heldout = (
                HELDOUT_LAT_MIN
                <= lat_block
                <= HELDOUT_LAT_MAX
                and HELDOUT_LON_MIN
                <= lon_block
                <= HELDOUT_LON_MAX
            )

            if is_heldout:
                heldout.add(block_id)
                continue

            is_buffer = (
                HELDOUT_LAT_MIN - BUFFER_WIDTH
                <= lat_block
                <= HELDOUT_LAT_MAX + BUFFER_WIDTH
                and HELDOUT_LON_MIN - BUFFER_WIDTH
                <= lon_block
                <= HELDOUT_LON_MAX + BUFFER_WIDTH
            )

            if is_buffer:
                buffer_blocks.add(block_id)

    all_blocks = set(range(
        LAT_BLOCKS * LON_BLOCKS
    ))

    training_blocks = (
        all_blocks
        - heldout
        - buffer_blocks
    )

    return (
        training_blocks,
        buffer_blocks,
        heldout,
    )


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def add_model_features(df):
    df = df.copy()

    lat_bin = df["cell_id"] // 72
    lon_bin = df["cell_id"] % 72

    latitude = (
        -90
        + lat_bin * 5
        + 2.5
    )

    longitude = (
        -180
        + lon_bin * 5
        + 2.5
    )

    latitude_radians = np.radians(latitude)
    longitude_radians = np.radians(longitude)

    df["latitude_sin"] = np.sin(latitude_radians)
    df["latitude_cos"] = np.cos(latitude_radians)

    df["longitude_sin"] = np.sin(longitude_radians)
    df["longitude_cos"] = np.cos(longitude_radians)

    df["latitude"] = latitude
    df["longitude"] = longitude

    df["block_id"] = (
        (lat_bin // 3) * LON_BLOCKS
        + (lon_bin // 3)
    )

    return df


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset():
    log("Loading five-year feature dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    log(f"Loaded {len(df):,} samples.")

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    numeric_columns = [
        "cell_id",
        "events_30d",
        "average_magnitude_30d",
        "max_magnitude_30d",
        "average_depth_30d",
        "magnitude_4_plus_30d",
        "target",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(
        subset=[
            "date",
            "cell_id",
            "target",
        ]
    ).copy()

    df["cell_id"] = df["cell_id"].astype(int)
    df["target"] = df["target"].astype(int)

    df = add_model_features(df)

    log(
        f"Coverage: {df['date'].min().date()} "
        f"to {df['date'].max().date()}"
    )

    log(
        f"Total positive samples: "
        f"{int(df['target'].sum()):,}"
    )

    return df


# ============================================================
# SPATIAL GROUP ASSIGNMENT
# ============================================================

def assign_spatial_groups(df):
    training_blocks, buffer_blocks, heldout_blocks = (
        create_spatial_groups()
    )

    df = df.copy()

    df["spatial_group"] = "UNASSIGNED"

    df.loc[
        df["block_id"].isin(training_blocks),
        "spatial_group",
    ] = "TRAINING"

    df.loc[
        df["block_id"].isin(buffer_blocks),
        "spatial_group",
    ] = "BUFFER"

    df.loc[
        df["block_id"].isin(heldout_blocks),
        "spatial_group",
    ] = "HELD_OUT_TEST"

    log(f"Training blocks: {len(training_blocks)}")
    log(f"Buffer blocks: {len(buffer_blocks)}")
    log(f"Held-out blocks: {len(heldout_blocks)}")

    log(
        f"Training geography samples: "
        f"{(df['spatial_group'] == 'TRAINING').sum():,}"
    )

    log(
        f"Buffer geography samples: "
        f"{(df['spatial_group'] == 'BUFFER').sum():,}"
    )

    log(
        f"Held-out geography samples: "
        f"{(df['spatial_group'] == 'HELD_OUT_TEST').sum():,}"
    )

    return (
        df,
        training_blocks,
        buffer_blocks,
        heldout_blocks,
    )


# ============================================================
# TEMPORAL PARTITIONS
# ============================================================

def create_temporal_partitions(df):
    log("Creating chronological partitions...")

    dates = df["date"]

    train = df[
        (dates >= TRAIN_START)
        & (dates <= TRAIN_END)
    ].copy()

    calibration = df[
        (dates >= CALIBRATION_START)
        & (dates <= CALIBRATION_END)
    ].copy()

    validation = df[
        (dates >= VALIDATION_START)
        & (dates <= VALIDATION_END)
    ].copy()

    test = df[
        (dates >= TEST_START)
        & (dates <= TEST_END)
    ].copy()

    partitions = [
        ("TRAIN", train),
        ("CALIBRATION", calibration),
        ("THRESHOLD VALIDATION", validation),
        ("TEST", test),
    ]

    for name, part in partitions:
        if part.empty:
            raise ValueError(
                f"{name} partition is empty."
            )

        log(
            f"{name}: "
            f"{part['date'].min().date()} to "
            f"{part['date'].max().date()} | "
            f"{len(part):,} samples | "
            f"{int(part['target'].sum()):,} positives"
        )

    # Explicit chronology checks.
    if not (
        train["date"].max()
        < calibration["date"].min()
        < calibration["date"].max()
        < validation["date"].min()
        < validation["date"].max()
        < test["date"].min()
    ):
        raise ValueError(
            "Temporal partitions overlap or are out of order."
        )

    return train, calibration, validation, test


# ============================================================
# TRAINING SAMPLE PREPARATION
# ============================================================

def prepare_training_samples(train_df):
    log("Preparing training samples...")

    positive = train_df[
        train_df["target"] == 1
    ]

    negative = train_df[
        train_df["target"] == 0
    ]

    if positive.empty or negative.empty:
        raise ValueError(
            "Training data must contain positive and negative samples."
        )

    negative_count = min(
        len(negative),
        len(positive) * NEGATIVE_RATIO,
    )

    sampled_negative = negative.sample(
        n=negative_count,
        random_state=RANDOM_STATE,
    )

    training = pd.concat(
        [
            positive,
            sampled_negative,
        ],
        ignore_index=True,
    )

    training = training.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    log(f"Training records: {len(training):,}")
    log(f"Positive records: {int(training['target'].sum()):,}")
    log(
        f"Negative records: "
        f"{int((training['target'] == 0).sum()):,}"
    )

    return training


# ============================================================
# MODEL TRAINING
# ============================================================

def train_model(training):
    log("Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_samples=0.8,
    )

    start = time.time()

    X = training[FEATURES].fillna(0)
    y = training["target"]

    model.fit(X, y)

    log(
        f"Training completed in "
        f"{(time.time() - start) / 60:.2f} minutes."
    )

    return model


# ============================================================
# PREDICTION
# ============================================================

def raw_predictions(model, df):
    X = df[FEATURES].fillna(0)

    return model.predict_proba(X)[:, 1]


# ============================================================
# CALIBRATION
# ============================================================

def fit_calibrator(model, calibration_df):
    log("Fitting isotonic calibration...")

    raw = raw_predictions(
        model,
        calibration_df,
    )

    y = calibration_df["target"].to_numpy()

    if len(np.unique(y)) < 2:
        raise ValueError(
            "Calibration data must contain both classes."
        )

    calibrator = IsotonicRegression(
        y_min=0,
        y_max=1,
        out_of_bounds="clip",
    )

    calibrator.fit(raw, y)

    log("Isotonic calibration completed.")

    return calibrator


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def select_threshold(y_true, probabilities):
    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities,
        )
    )

    if len(thresholds) == 0:
        return 0.5, 0.0

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    best_index = int(np.nanargmax(f1_values))

    return (
        float(thresholds[best_index]),
        float(f1_values[best_index]),
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    name,
    y_true,
    probabilities,
    threshold,
    baseline_prevalence,
):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    if len(np.unique(y_true)) == 2:
        roc = roc_auc_score(
            y_true,
            probabilities,
        )

        pr = average_precision_score(
            y_true,
            probabilities,
        )
    else:
        roc = np.nan
        pr = np.nan

    result = {
        "model": name,
        "samples": len(y_true),
        "positives": int(np.sum(y_true)),
        "prevalence": float(np.mean(y_true)),
        "threshold": float(threshold),
        "accuracy": accuracy_score(
            y_true,
            predictions,
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "brier_score": brier_score_loss(
            y_true,
            probabilities,
        ),
        "baseline_brier": brier_score_loss(
            y_true,
            np.full(
                len(y_true),
                baseline_prevalence,
            ),
        ),
        "roc_auc": roc,
        "pr_auc": pr,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

    return result


# ============================================================
# BLOCK REPORT
# ============================================================

def create_block_report(
    training_blocks,
    buffer_blocks,
    heldout_blocks,
):
    rows = []

    for block_id in range(
        LAT_BLOCKS * LON_BLOCKS
    ):
        south, north, west, east = (
            get_block_coordinates(block_id)
        )

        if block_id in heldout_blocks:
            group = "HELD_OUT_TEST"
        elif block_id in buffer_blocks:
            group = "BUFFER"
        else:
            group = "TRAINING"

        rows.append({
            "block_id": block_id,
            "latitude_south": south,
            "latitude_north": north,
            "longitude_west": west,
            "longitude_east": east,
            "spatial_group": group,
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    print_header(
        "EARTHQUAKE AI - STRICT SPATIAL GENERALIZATION TEST"
    )

    overall_start = time.time()

    # Load data.
    df = load_dataset()

    # Assign training, buffer and held-out geography.
    (
        df,
        training_blocks,
        buffer_blocks,
        heldout_blocks,
    ) = assign_spatial_groups(df)

    # Create block report.
    block_report = create_block_report(
        training_blocks,
        buffer_blocks,
        heldout_blocks,
    )

    block_report.to_csv(
        BLOCKS_FILE,
        index=False,
    )

    # Training geography only.
    training_geography = df[
        df["spatial_group"] == "TRAINING"
    ].copy()

    # Held-out geographic test only.
    heldout_geography = df[
        df["spatial_group"] == "HELD_OUT_TEST"
    ].copy()

    # Buffer geography is deliberately excluded.
    buffer_geography = df[
        df["spatial_group"] == "BUFFER"
    ]

    if (
        set(training_geography["block_id"].unique())
        & set(heldout_geography["block_id"].unique())
    ):
        raise ValueError(
            "Spatial leakage: training and test blocks overlap."
        )

    if (
        set(training_geography["block_id"].unique())
        & set(buffer_geography["block_id"].unique())
    ):
        raise ValueError(
            "Spatial leakage: training and buffer blocks overlap."
        )

    if (
        set(heldout_geography["block_id"].unique())
        & set(buffer_geography["block_id"].unique())
    ):
        raise ValueError(
            "Spatial leakage: test and buffer blocks overlap."
        )

    log("Spatial separation checks passed.")

    # Temporal partitions within training geography.
    (
        train,
        calibration,
        validation,
        _,
    ) = create_temporal_partitions(
        training_geography
    )

    # Test partition within held-out geography.
    test = heldout_geography[
        (heldout_geography["date"] >= TEST_START)
        & (heldout_geography["date"] <= TEST_END)
    ].copy()

    if test.empty:
        raise ValueError(
            "Held-out geographic test partition is empty."
        )

    log(
        f"STRICT HELD-OUT TEST: "
        f"{test['date'].min().date()} to "
        f"{test['date'].max().date()} | "
        f"{len(test):,} samples | "
        f"{int(test['target'].sum()):,} positives"
    )

    # Training.
    training = prepare_training_samples(train)

    model = train_model(training)

    # Training geography prevalence.
    baseline_prevalence = float(
        train["target"].mean()
    )

    log(
        f"Training geography prevalence: "
        f"{baseline_prevalence:.8f}"
    )

    # Calibration.
    calibrator = fit_calibrator(
        model,
        calibration,
    )

    # Threshold validation.
    log("Selecting threshold on validation geography...")

    validation_raw = raw_predictions(
        model,
        validation,
    )

    validation_calibrated = calibrator.predict(
        validation_raw
    )

    raw_threshold, raw_validation_f1 = (
        select_threshold(
            validation["target"].to_numpy(),
            validation_raw,
        )
    )

    calibrated_threshold, calibrated_validation_f1 = (
        select_threshold(
            validation["target"].to_numpy(),
            validation_calibrated,
        )
    )

    log(
        f"Raw threshold: {raw_threshold:.6f} "
        f"| Validation F1: {raw_validation_f1:.6f}"
    )

    log(
        f"Calibrated threshold: "
        f"{calibrated_threshold:.6f} "
        f"| Validation F1: {calibrated_validation_f1:.6f}"
    )

    # Held-out test predictions.
    log("Evaluating strict held-out geographic test...")

    test_raw = raw_predictions(
        model,
        test,
    )

    test_calibrated = calibrator.predict(
        test_raw
    )

    y_test = test["target"].to_numpy()

    raw_result = calculate_metrics(
        "Strict Spatial - Raw",
        y_test,
        test_raw,
        raw_threshold,
        baseline_prevalence,
    )

    calibrated_result = calculate_metrics(
        "Strict Spatial - Isotonic",
        y_test,
        test_calibrated,
        calibrated_threshold,
        baseline_prevalence,
    )

    baseline_result = calculate_metrics(
        "Training Prevalence Baseline",
        y_test,
        np.full(
            len(y_test),
            baseline_prevalence,
        ),
        0.5,
        baseline_prevalence,
    )

    metrics = pd.DataFrame([
        raw_result,
        calibrated_result,
        baseline_result,
    ])

    metrics.to_csv(
        METRICS_FILE,
        index=False,
    )

    # Save predictions.
    prediction_output = test[
        [
            "cell_id",
            "block_id",
            "latitude",
            "longitude",
            "date",
            "target",
        ]
    ].copy()

    prediction_output["raw_probability"] = test_raw

    prediction_output[
        "calibrated_probability"
    ] = test_calibrated

    prediction_output["raw_prediction"] = (
        test_raw >= raw_threshold
    ).astype(int)

    prediction_output[
        "calibrated_prediction"
    ] = (
        test_calibrated >= calibrated_threshold
    ).astype(int)

    prediction_output.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    # Save model package.
    model_package = {
        "model": model,
        "calibrator": calibrator,
        "features": FEATURES,
        "raw_threshold": raw_threshold,
        "calibrated_threshold": calibrated_threshold,
        "baseline_prevalence": baseline_prevalence,
        "heldout_blocks": sorted(heldout_blocks),
        "buffer_blocks": sorted(buffer_blocks),
        "training_blocks": sorted(training_blocks),
        "heldout_latitude_block_range": [
            HELDOUT_LAT_MIN,
            HELDOUT_LAT_MAX,
        ],
        "heldout_longitude_block_range": [
            HELDOUT_LON_MIN,
            HELDOUT_LON_MAX,
        ],
    }

    joblib.dump(
        model_package,
        MODEL_FILE,
        compress=3,
    )

    # Metadata.
    metadata = {
        "experiment": "Strict Spatial Generalization Test",
        "created_at_utc": pd.Timestamp.utcnow().isoformat(),
        "dataset": str(DATA_FILE),
        "total_samples": int(len(df)),
        "total_blocks": int(LAT_BLOCKS * LON_BLOCKS),
        "training_block_count": int(len(training_blocks)),
        "buffer_block_count": int(len(buffer_blocks)),
        "heldout_block_count": int(len(heldout_blocks)),
        "heldout_blocks": sorted(heldout_blocks),
        "buffer_blocks": sorted(buffer_blocks),
        "training_blocks": sorted(training_blocks),
        "heldout_geographic_rectangle": {
            "latitude_south": -45,
            "latitude_north": 45,
            "longitude_west": -60,
            "longitude_east": 90,
        },
        "buffer_width_blocks": BUFFER_WIDTH,
        "train_start": TRAIN_START,
        "train_end": TRAIN_END,
        "calibration_start": CALIBRATION_START,
        "calibration_end": CALIBRATION_END,
        "validation_start": VALIDATION_START,
        "validation_end": VALIDATION_END,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "training_prevalence": baseline_prevalence,
        "raw_threshold": raw_threshold,
        "calibrated_threshold": calibrated_threshold,
        "raw_validation_f1": raw_validation_f1,
        "calibrated_validation_f1": calibrated_validation_f1,
        "test_samples": int(len(test)),
        "test_positives": int(y_test.sum()),
        "metrics": metrics.to_dict(orient="records"),
        "methodology": (
            "Contiguous rectangular geographic holdout with a "
            "one-block buffer. Buffer blocks are excluded from "
            "training, calibration, validation and testing. "
            "Model training, calibration and threshold selection "
            "use training geography only. Test evaluation uses "
            "held-out geography and a later time period."
        ),
        "limitations": [
            "This is a retrospective cell-day classification test.",
            "Target windows overlap.",
            "The test region is one geographic rectangle, not a collection of independent tectonic regions.",
            "A one-block buffer does not guarantee independence from all spatial correlations.",
            "Calibration may shift between training and held-out geography.",
            "Model scores are not validated earthquake probabilities or public warnings.",
        ],
        "elapsed_minutes": (
            time.time() - overall_start
        ) / 60,
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    # Results.
    print_header(
        "STRICT SPATIAL GENERALIZATION RESULTS"
    )

    print(
        metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    raw_brier = raw_result["brier_score"]
    calibrated_brier = calibrated_result["brier_score"]
    baseline_brier = calibrated_result["baseline_brier"]

    print_header("SPATIAL GENERALIZATION ANALYSIS")

    print(
        f"Training blocks: {len(training_blocks)}"
    )

    print(
        f"Buffer blocks: {len(buffer_blocks)}"
    )

    print(
        f"Held-out blocks: {len(heldout_blocks)}"
    )

    print(
        f"Training prevalence: {baseline_prevalence:.6f}"
    )

    print(
        f"Held-out test prevalence: "
        f"{float(y_test.mean()):.6f}"
    )

    print(f"Raw Brier: {raw_brier:.6f}")
    print(f"Calibrated Brier: {calibrated_brier:.6f}")
    print(f"Baseline Brier: {baseline_brier:.6f}")

    if calibrated_brier < baseline_brier:
        print(
            "\nThe calibrated model beats the "
            "training-prevalence baseline."
        )
    else:
        print(
            "\nThe calibrated model does NOT beat "
            "the training-prevalence baseline."
        )

    print_header("FILES SAVED")

    print(METRICS_FILE)
    print(PREDICTIONS_FILE)
    print(BLOCKS_FILE)
    print(METADATA_FILE)
    print(MODEL_FILE)

    print_header(
        "STRICT SPATIAL GENERALIZATION EXPERIMENT COMPLETED"
    )

    print(
        f"Total elapsed time: "
        f"{(time.time() - overall_start) / 60:.2f} minutes"
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print()
        print("=" * 72)
        print("STRICT SPATIAL GENERALIZATION EXPERIMENT FAILED")
        print("=" * 72)
        print(f"Error: {error}")
        raise
