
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
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "dataset" / "ml_features_5years.csv"
REPORT_DIR = ROOT / "reports" / "multi_region_generalization_2026"
MODEL_DIR = ROOT / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NEGATIVE_RATIO = 5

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

# Rectangles in 15-degree spatial block coordinates.
# 12 block rows x 24 block columns globally.
REGIONS = {
    "North_America": {"rows": (7, 10), "cols": (3, 6)},
    "South_America": {"rows": (2, 6), "cols": (7, 10)},
    "Europe_Africa": {"rows": (2, 8), "cols": (11, 14)},
    "Asia": {"rows": (5, 10), "cols": (16, 20)},
    "Oceania": {"rows": (1, 4), "cols": (21, 23)},
}

TRAIN_START, TRAIN_END = "2022-01-24", "2025-09-16"
CAL_START, CAL_END = "2025-10-01", "2025-10-31"
VALID_START, VALID_END = "2025-11-15", "2025-12-17"
TEST_START, TEST_END = "2026-01-01", "2026-12-18"


def log(message):
    print(f"[MULTI-REGION] {message}", flush=True)


def make_region_blocks(definition):
    r1, r2 = definition["rows"]
    c1, c2 = definition["cols"]

    return {
        row * 24 + col
        for row in range(r1, r2 + 1)
        for col in range(c1, c2 + 1)
    }


def make_buffer(test_blocks):
    buffer_blocks = set()

    for block in test_blocks:
        row, col = divmod(block, 24)

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr = row + dr
                nc = (col + dc) % 24

                if 0 <= nr < 12:
                    neighbor = nr * 24 + nc
                    if neighbor not in test_blocks:
                        buffer_blocks.add(neighbor)

    return buffer_blocks


def date_mask(data, start, end):
    return (
        (data["date"] >= pd.Timestamp(start))
        & (data["date"] <= pd.Timestamp(end))
    )


def prepare_data(data):
    data = data.copy()

    data["cell_id"] = data["cell_id"].astype(int)
    data["date"] = pd.to_datetime(
        data["date"], errors="coerce", utc=True
    ).dt.tz_localize(None).dt.normalize()

    cell = data["cell_id"]
    lat_bin = cell // 72
    lon_bin = cell % 72

    latitude = -90 + lat_bin * 5 + 2.5
    longitude = -180 + lon_bin * 5 + 2.5

    data["latitude_sin"] = np.sin(np.radians(latitude))
    data["latitude_cos"] = np.cos(np.radians(latitude))
    data["longitude_sin"] = np.sin(np.radians(longitude))
    data["longitude_cos"] = np.cos(np.radians(longitude))

    data["block_row"] = (lat_bin // 3).astype(int)
    data["block_col"] = (lon_bin // 3).astype(int)

    data["block_id"] = (
        data["block_row"] * 24 + data["block_col"]
    ).astype(int)

    return data.dropna(subset=["date", "target"])


def choose_threshold(y, scores):
    if len(np.unique(y)) < 2:
        return 0.5

    thresholds = np.unique(
        np.quantile(scores, np.linspace(0.01, 0.99, 200))
    )

    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:
        prediction = (scores >= threshold).astype(int)
        score = f1_score(y, prediction, zero_division=0)

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold


def evaluate(y, scores, threshold, baseline):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    prediction = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, prediction, labels=[0, 1]
    ).ravel()

    try:
        roc = roc_auc_score(y, scores)
    except ValueError:
        roc = np.nan

    try:
        pr = average_precision_score(y, scores)
    except ValueError:
        pr = np.nan

    return {
        "samples": len(y),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "brier": float(brier_score_loss(y, scores)),
        "baseline_brier": float(
            brier_score_loss(y, np.full(len(y), baseline))
        ),
        "roc_auc": float(roc),
        "pr_auc": float(pr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def run_region(data, name, definition, fold):
    log("")
    log("=" * 65)
    log(f"REGION {fold}: {name}")
    log("=" * 65)

    test_blocks = make_region_blocks(definition)
    buffer_blocks = make_buffer(test_blocks)

    training_blocks = set(range(288)) - test_blocks - buffer_blocks

    geo = data["block_id"]

    train = data[geo.isin(training_blocks) & date_mask(
        data, TRAIN_START, TRAIN_END
    )].copy()

    calibration = data[geo.isin(training_blocks) & date_mask(
        data, CAL_START, CAL_END
    )].copy()

    validation = data[geo.isin(training_blocks) & date_mask(
        data, VALID_START, VALID_END
    )].copy()

    test = data[geo.isin(test_blocks) & date_mask(
        data, TEST_START, TEST_END
    )].copy()

    log(f"Training blocks: {len(training_blocks)}")
    log(f"Buffer blocks: {len(buffer_blocks)}")
    log(f"Held-out blocks: {len(test_blocks)}")
    log(f"Training samples: {len(train):,}")
    log(f"Calibration samples: {len(calibration):,}")
    log(f"Validation samples: {len(validation):,}")
    log(f"Test samples: {len(test):,}")

    if any(x.empty for x in [train, calibration, validation, test]):
        log("Skipping: empty data partition.")
        return None, None, None

    positive = train[train["target"] == 1]
    negative = train[train["target"] == 0]

    if positive.empty or calibration["target"].nunique() < 2:
        log("Skipping: insufficient positive training/calibration data.")
        return None, None, None

    sampled_negative = negative.sample(
        n=min(len(negative), len(positive) * NEGATIVE_RATIO),
        random_state=SEED + fold,
    )

    training = pd.concat(
        [positive, sampled_negative], ignore_index=True
    ).sample(frac=1, random_state=SEED + fold)

    medians = training[FEATURES].median().fillna(0)

    X_train = training[FEATURES].fillna(medians).fillna(0)
    X_cal = calibration[FEATURES].fillna(medians).fillna(0)
    X_valid = validation[FEATURES].fillna(medians).fillna(0)
    X_test = test[FEATURES].fillna(medians).fillna(0)

    y_train = training["target"].astype(int)
    y_cal = calibration["target"].astype(int)
    y_valid = validation["target"].astype(int)
    y_test = test["target"].astype(int)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=SEED + fold,
        n_jobs=-1,
        max_samples=0.8,
    )

    log("Training Random Forest...")
    start = time.time()
    model.fit(X_train, y_train)
    log(f"Training time: {(time.time() - start) / 60:.2f} minutes")

    raw_cal = model.predict_proba(X_cal)[:, 1]
    raw_valid = model.predict_proba(X_valid)[:, 1]
    raw_test = model.predict_proba(X_test)[:, 1]

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_cal, y_cal)

    calibrated_valid = calibrator.predict(raw_valid)
    calibrated_test = calibrator.predict(raw_test)

    raw_threshold = choose_threshold(y_valid, raw_valid)
    calibrated_threshold = choose_threshold(
        y_valid, calibrated_valid
    )

    # Prevalence is measured from the complete chronological
    # training geography, not the sampled training subset.
    baseline = float(train["target"].mean())

    raw_metrics = evaluate(
        y_test, raw_test, raw_threshold, baseline
    )

    calibrated_metrics = evaluate(
        y_test, calibrated_test, calibrated_threshold, baseline
    )

    baseline_metrics = evaluate(
        y_test,
        np.full(len(y_test), baseline),
        0.5,
        baseline,
    )

    log("RAW TEST RESULTS")
    log(str(raw_metrics))

    log("CALIBRATED TEST RESULTS")
    log(str(calibrated_metrics))

    rows = []

    for label, metrics in [
        ("Raw", raw_metrics),
        ("Isotonic_Calibrated", calibrated_metrics),
        ("Training_Prevalence_Baseline", baseline_metrics),
    ]:
        rows.append({
            "region": name,
            "model": label,
            **metrics,
        })

    predictions = pd.DataFrame({
        "region": name,
        "date": test["date"].values,
        "cell_id": test["cell_id"].values,
        "block_id": test["block_id"].values,
        "y_true": y_test.values,
        "raw_score": raw_test,
        "calibrated_score": calibrated_test,
    })

    bundle = {
        "model": model,
        "calibrator": calibrator,
        "features": FEATURES,
        "medians": medians.to_dict(),
        "raw_threshold": raw_threshold,
        "calibrated_threshold": calibrated_threshold,
        "training_prevalence": baseline,
        "test_blocks": sorted(test_blocks),
        "buffer_blocks": sorted(buffer_blocks),
        "training_blocks": sorted(training_blocks),
    }

    return rows, predictions, bundle


def main():
    log("=" * 70)
    log("EARTHQUAKE AI - MULTI-REGION GENERALIZATION")
    log("=" * 70)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    log("Loading dataset...")
    data = pd.read_csv(DATA_FILE)
    log(f"Loaded {len(data):,} samples.")

    required = set(FEATURES[:5]) | {"cell_id", "date", "target"}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    data = prepare_data(data)

    if data["cell_id"].min() < 0 or data["cell_id"].max() >= 2592:
        raise ValueError("Cell IDs must be between 0 and 2591.")

    log(
        f"Coverage: {data['date'].min().date()} "
        f"to {data['date'].max().date()}"
    )

    all_metrics = []
    all_predictions = []
    all_models = {}
    block_records = []

    for fold, (name, definition) in enumerate(REGIONS.items(), 1):
        test_blocks = make_region_blocks(definition)
        buffer_blocks = make_buffer(test_blocks)
        training_blocks = set(range(288)) - test_blocks - buffer_blocks

        for block, role in [
            *((b, "HELD_OUT_TEST") for b in sorted(test_blocks)),
            *((b, "EXCLUDED_BUFFER") for b in sorted(buffer_blocks)),
            *((b, "TRAINING_GEOGRAPHY") for b in sorted(training_blocks)),
        ]:
            block_records.append({
                "region": name,
                "block_id": block,
                "block_row": block // 24,
                "block_col": block % 24,
                "role": role,
            })

        result, predictions, bundle = run_region(
            data, name, definition, fold
        )

        if result is None:
            log(f"Region {name} was skipped.")
            continue

        all_metrics.extend(result)
        all_predictions.append(predictions)
        all_models[name] = bundle

    if not all_metrics:
        raise RuntimeError("No regional experiment completed.")

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    blocks_df = pd.DataFrame(block_records)

    metrics_path = REPORT_DIR / "multi_region_metrics.csv"
    predictions_path = REPORT_DIR / "multi_region_predictions.csv"
    blocks_path = REPORT_DIR / "multi_region_blocks.csv"
    metadata_path = REPORT_DIR / "multi_region_metadata.json"
    model_path = MODEL_DIR / "multi_region_generalization_models.pkl"

    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    blocks_df.to_csv(blocks_path, index=False)

    joblib.dump(all_models, model_path)

    metadata = {
        "experiment": "Multi-region spatial generalization",
        "grid": "5-degree cells and 15-degree blocks",
        "regions": REGIONS,
        "negative_sampling_ratio": NEGATIVE_RATIO,
        "random_seed": SEED,
        "date_partitions": {
            "train": [TRAIN_START, TRAIN_END],
            "calibration": [CAL_START, CAL_END],
            "validation": [VALID_START, VALID_END],
            "test": [TEST_START, TEST_END],
        },
        "completed_regions": list(all_models.keys()),
        "limitations": [
            "Retrospective cell-day classification, not exact earthquake prediction.",
            "Regions are rectangular geographic sectors, not tectonic plate regions.",
            "Each region uses a separately trained model.",
            "Thresholds are selected on validation data, not test data.",
            "Calibration may be unstable when positive samples are limited.",
        ],
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 75)
    print("FINAL MULTI-REGION RESULTS")
    print("=" * 75)

    columns = [
        "region", "model", "samples", "positives",
        "precision", "recall", "f1", "brier",
        "baseline_brier", "roc_auc", "pr_auc",
    ]

    print(
        metrics_df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    print("\nSAVED REPORTS:")
    print(metrics_path)
    print(predictions_path)
    print(blocks_path)
    print(metadata_path)
    print(model_path)

    log("EXPERIMENT FINISHED.")


if __name__ == "__main__":
    main()
