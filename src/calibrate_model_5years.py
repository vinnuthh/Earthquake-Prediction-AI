
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    brier_score_loss,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    precision_recall_curve
)
from sklearn.calibration import calibration_curve

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "dataset" / "ml_features_5years.csv"

MODEL_FILE = ROOT / "models" / "random_forest_model_5years.pkl"

CALIBRATED_MODEL_FILE = (
    ROOT / "models" / "random_forest_model_5years_calibrated.pkl"
)

REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42

HISTORY_DAYS = 30
FUTURE_DAYS = 7

COMMON_TEST_START = pd.Timestamp("2026-10-30", tz="UTC")
COMMON_TEST_END = pd.Timestamp("2026-12-18", tz="UTC")

FEATURE_COLUMNS = [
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


# ============================================================
# PREPARE GEOGRAPHICAL FEATURES
# ============================================================

def prepare_features(df):

    df = df.copy()

    df["lat_bin"] = df["cell_id"] // 72
    df["lon_bin"] = df["cell_id"] % 72

    latitude = (
        -90
        + df["lat_bin"].to_numpy(dtype=np.float32) * 5
        + 2.5
    )

    longitude = (
        -180
        + df["lon_bin"].to_numpy(dtype=np.float32) * 5
        + 2.5
    )

    df["latitude_sin"] = np.sin(
        np.radians(latitude)
    ).astype(np.float32)

    df["latitude_cos"] = np.cos(
        np.radians(latitude)
    ).astype(np.float32)

    df["longitude_sin"] = np.sin(
        np.radians(longitude)
    ).astype(np.float32)

    df["longitude_cos"] = np.cos(
        np.radians(longitude)
    ).astype(np.float32)

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    df.dropna(
        subset=FEATURE_COLUMNS + ["target", "date"],
        inplace=True
    )

    return df


# ============================================================
# SELECT F1 THRESHOLD
# ============================================================

def select_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    if len(thresholds) == 0:
        raise ValueError("No thresholds available.")

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-10
        )
    )

    best_index = int(np.argmax(f1_values))

    return (
        float(thresholds[best_index]),
        float(precision[best_index]),
        float(recall[best_index]),
        float(f1_values[best_index])
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("FIVE-YEAR MODEL PROBABILITY CALIBRATION")
    print("=" * 60)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. CHECK FILES
    # --------------------------------------------------------

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    # --------------------------------------------------------
    # 2. LOAD MODEL
    # --------------------------------------------------------

    print("\nLOADING FIVE-YEAR MODEL...")

    package = joblib.load(MODEL_FILE)

    model = package["model"]

    if list(package["features"]) != FEATURE_COLUMNS:
        raise ValueError("Model feature order does not match.")

    print("MODEL LOADED!")

    # --------------------------------------------------------
    # 3. LOAD DATA
    # --------------------------------------------------------

    print("\nLOADING FIVE-YEAR DATASET...")

    df = pd.read_csv(DATA_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    df = prepare_features(df)

    df["target"] = df["target"].astype(np.int8)

    print("DATA SHAPE:", df.shape)

    # --------------------------------------------------------
    # 4. RECREATE CHRONOLOGICAL VALIDATION PERIOD
    # --------------------------------------------------------

    print("\nCREATING VALIDATION AND TEST PERIODS...")

    unique_dates = np.sort(
        df["date"].unique()
    )

    n_dates = len(unique_dates)

    validation_start = pd.Timestamp(
        unique_dates[int(n_dates * 0.70)]
    )

    test_start = pd.Timestamp(
        unique_dates[int(n_dates * 0.85)]
    )

    validation_end = (
        test_start - pd.Timedelta(days=FUTURE_DAYS)
    )

    validation_df = df[
        (df["date"] >= validation_start)
        & (df["date"] <= validation_end)
    ].copy()

    test_df = df[
        (df["date"] >= COMMON_TEST_START)
        & (df["date"] <= COMMON_TEST_END)
    ].copy()

    print("VALIDATION START:", validation_start)
    print("VALIDATION END:", validation_end)
    print("TEST START:", COMMON_TEST_START)
    print("TEST END:", COMMON_TEST_END)

    print("VALIDATION SAMPLES:", len(validation_df))
    print("TEST SAMPLES:", len(test_df))

    if validation_df.empty or test_df.empty:
        raise ValueError("Validation or test dataset is empty.")

    if validation_df["target"].nunique() < 2:
        raise ValueError("Validation data must contain both classes.")

    if test_df["target"].nunique() < 2:
        raise ValueError("Test data must contain both classes.")

    # --------------------------------------------------------
    # 5. PREPARE VALIDATION ARRAYS
    # --------------------------------------------------------

    print("\nPREPARING VALIDATION ARRAYS...")

    X_validation = validation_df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    y_validation = validation_df[
        "target"
    ].to_numpy(dtype=np.int8)

    # --------------------------------------------------------
    # 6. GET RAW VALIDATION PROBABILITIES
    # --------------------------------------------------------

    print("\nGENERATING VALIDATION PROBABILITIES...")

    raw_validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    print("RAW VALIDATION PREDICTIONS CREATED!")

    # --------------------------------------------------------
    # 7. FIT ISOTONIC CALIBRATION
    # --------------------------------------------------------

    print("\nFITTING ISOTONIC CALIBRATION...")

    calibrator = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip"
    )

    calibrator.fit(
        raw_validation_probabilities,
        y_validation
    )

    calibrated_validation_probabilities = calibrator.predict(
        raw_validation_probabilities
    )

    print("CALIBRATION COMPLETED!")

    # --------------------------------------------------------
    # 8. SELECT THRESHOLD ON CALIBRATED VALIDATION DATA
    # --------------------------------------------------------

    print("\nSELECTING CALIBRATED THRESHOLD...")

    calibrated_threshold, val_precision, val_recall, val_f1 = (
        select_threshold(
            y_validation,
            calibrated_validation_probabilities
        )
    )

    print("CALIBRATED THRESHOLD:", calibrated_threshold)
    print("VALIDATION PRECISION:", val_precision)
    print("VALIDATION RECALL:", val_recall)
    print("VALIDATION F1:", val_f1)

    # --------------------------------------------------------
    # 9. PREPARE TEST ARRAYS
    # --------------------------------------------------------

    print("\nPREPARING UNTOUCHED TEST DATA...")

    X_test = test_df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    y_test = test_df[
        "target"
    ].to_numpy(dtype=np.int8)

    # --------------------------------------------------------
    # 10. EVALUATE ON TEST DATA
    # --------------------------------------------------------

    print("\nGENERATING TEST PROBABILITIES...")

    raw_test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    calibrated_test_probabilities = calibrator.predict(
        raw_test_probabilities
    )

    test_predictions = (
        calibrated_test_probabilities >= calibrated_threshold
    ).astype(np.int8)

    # --------------------------------------------------------
    # 11. CALCULATE METRICS
    # --------------------------------------------------------

    raw_brier = brier_score_loss(
        y_test,
        raw_test_probabilities
    )

    calibrated_brier = brier_score_loss(
        y_test,
        calibrated_test_probabilities
    )

    baseline_brier = brier_score_loss(
        y_test,
        np.full(len(y_test), y_test.mean())
    )

    raw_ap = average_precision_score(
        y_test,
        raw_test_probabilities
    )

    calibrated_ap = average_precision_score(
        y_test,
        calibrated_test_probabilities
    )

    roc_auc = roc_auc_score(
        y_test,
        calibrated_test_probabilities
    )

    accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    print("\n" + "=" * 60)
    print("CALIBRATION TEST RESULTS")
    print("=" * 60)

    print("RAW BRIER SCORE:", raw_brier)
    print("CALIBRATED BRIER SCORE:", calibrated_brier)
    print("PREVALENCE BASELINE BRIER:", baseline_brier)

    print("RAW PR-AUC:", raw_ap)
    print("CALIBRATED PR-AUC:", calibrated_ap)
    print("ROC-AUC:", roc_auc)

    print("TEST ACCURACY:", accuracy)
    print("TEST PRECISION:", precision)
    print("TEST RECALL:", recall)
    print("TEST F1:", f1)

    print("PREDICTED POSITIVE:", int(test_predictions.sum()))
    print("ACTUAL POSITIVE:", int(y_test.sum()))

    # --------------------------------------------------------
    # 12. SAVE METRICS
    # --------------------------------------------------------

    metrics = pd.DataFrame({
        "Metric": [
            "Raw Brier Score",
            "Calibrated Brier Score",
            "Prevalence Baseline Brier",
            "Raw PR-AUC",
            "Calibrated PR-AUC",
            "ROC-AUC",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "Threshold",
            "Test Samples"
        ],
        "Value": [
            raw_brier,
            calibrated_brier,
            baseline_brier,
            raw_ap,
            calibrated_ap,
            roc_auc,
            accuracy,
            precision,
            recall,
            f1,
            calibrated_threshold,
            len(y_test)
        ]
    })

    metrics.to_csv(
        REPORT_DIR / "calibration_evaluation_5years.csv",
        index=False
    )

    # --------------------------------------------------------
    # 13. SAVE CALIBRATION CURVE
    # --------------------------------------------------------

    raw_fraction, raw_mean = calibration_curve(
        y_test,
        raw_test_probabilities,
        n_bins=10,
        strategy="quantile"
    )

    calibrated_fraction, calibrated_mean = calibration_curve(
        y_test,
        calibrated_test_probabilities,
        n_bins=10,
        strategy="quantile"
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    plt.plot(
        raw_mean,
        raw_fraction,
        marker="o",
        label="Raw Model"
    )

    plt.plot(
        calibrated_mean,
        calibrated_fraction,
        marker="o",
        label="Calibrated Model"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Positive Frequency")
    plt.title("Five-Year Model Calibration Curve")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "calibration_curve_5years_final.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 14. SAVE CALIBRATED MODEL PACKAGE
    # --------------------------------------------------------

    print("\nSAVING CALIBRATED MODEL...")

    calibrated_package = {
        "model": model,
        "calibrator": calibrator,
        "features": FEATURE_COLUMNS,
        "threshold": calibrated_threshold,
        "grid_size": 5,
        "history_days": HISTORY_DAYS,
        "future_days": FUTURE_DAYS,
        "earthquake_threshold": 5.0,
        "calibration_method": "isotonic_regression"
    }

    joblib.dump(
        calibrated_package,
        CALIBRATED_MODEL_FILE,
        compress=3
    )

    # --------------------------------------------------------
    # 15. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FIVE-YEAR CALIBRATION COMPLETED")
    print("=" * 60)

    print("\nCALIBRATED MODEL:")
    print(CALIBRATED_MODEL_FILE)

    print("\nREPORTS:")
    print("calibration_evaluation_5years.csv")
    print("calibration_curve_5years_final.png")

    if calibrated_brier < raw_brier:
        print("\nCALIBRATION IMPROVED TEST BRIER SCORE.")
    else:
        print("\nWARNING: CALIBRATION DID NOT IMPROVE TEST BRIER SCORE.")

    if calibrated_brier < baseline_brier:
        print("CALIBRATED MODEL BEATS THE PREVALENCE BASELINE.")
    else:
        print("CALIBRATED MODEL DOES NOT BEAT THE PREVALENCE BASELINE.")

    print("\nIMPORTANT:")
    print(
        "Calibration must be verified on independent future data."
    )
    print(
        "These outputs are experimental estimates, not earthquake warnings."
    )

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
