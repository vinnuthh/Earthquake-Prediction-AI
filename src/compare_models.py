
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "dataset" / "ml_features_5years.csv"

ONE_YEAR_MODEL = ROOT / "models" / "random_forest_model.pkl"
FIVE_YEAR_MODEL = ROOT / "models" / "random_forest_model_5years.pkl"

REPORT_DIR = ROOT / "reports"

# Common unseen test period from the one-year evaluation.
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
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(name, package, X, y):

    model = package["model"]
    threshold = float(package["threshold"])

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    metrics = {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "PR_AUC": average_precision_score(
            y, probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y, probabilities
        ),
        "Brier_Score": brier_score_loss(
            y, probabilities
        ),
        "Predicted_Positive": int(predictions.sum()),
        "Actual_Positive": int(y.sum())
    }

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    return metrics, matrix, probabilities


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 55)
    print("ONE-YEAR VS FIVE-YEAR MODEL COMPARISON")
    print("=" * 55)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. CHECK FILES
    # --------------------------------------------------------

    print("\nCHECKING FILES...")

    for file in [
        DATA_FILE,
        ONE_YEAR_MODEL,
        FIVE_YEAR_MODEL
    ]:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

        print("FOUND:", file.name)

    # --------------------------------------------------------
    # 2. LOAD MODELS
    # --------------------------------------------------------

    print("\nLOADING MODELS...")

    one_year_package = joblib.load(ONE_YEAR_MODEL)
    five_year_package = joblib.load(FIVE_YEAR_MODEL)

    print("ONE-YEAR MODEL LOADED")
    print("FIVE-YEAR MODEL LOADED")

    # --------------------------------------------------------
    # 3. LOAD DATASET
    # --------------------------------------------------------

    print("\nLOADING FIVE-YEAR FEATURES...")

    df = pd.read_csv(DATA_FILE)

    print("DATA SHAPE:", df.shape)

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True
    )

    # --------------------------------------------------------
    # 4. CREATE GEOGRAPHICAL FEATURES
    # --------------------------------------------------------

    print("\nCREATING GEOGRAPHICAL FEATURES...")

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

    # --------------------------------------------------------
    # 5. SELECT COMMON TEST PERIOD
    # --------------------------------------------------------

    print("\nSELECTING COMMON TEST PERIOD...")

    # Derive the five-year model's chronological test start.
    unique_dates = np.sort(df["date"].unique())

    five_year_test_start = pd.Timestamp(
        unique_dates[int(len(unique_dates) * 0.85)]
    )

    # Use the later of the two test starts.
    actual_start = max(
        COMMON_TEST_START,
        five_year_test_start
    )

    test_df = df[
        (df["date"] >= actual_start)
        & (df["date"] <= COMMON_TEST_END)
    ].copy()

    if test_df.empty:
        raise ValueError(
            "No common test samples found. "
            "Check the date range and feature dataset."
        )

    print("ONE-YEAR TEST START:", COMMON_TEST_START)
    print("FIVE-YEAR TEST START:", five_year_test_start)
    print("COMMON TEST START:", actual_start)
    print("COMMON TEST END:", test_df["date"].max())

    print("COMMON TEST SAMPLES:", len(test_df))

    # --------------------------------------------------------
    # 6. PREPARE TEST ARRAYS
    # --------------------------------------------------------

    print("\nPREPARING TEST ARRAYS...")

    for col in FEATURE_COLUMNS:
        test_df[col] = pd.to_numeric(
            test_df[col],
            errors="coerce"
        )

    test_df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    test_df.dropna(
        subset=FEATURE_COLUMNS + ["target"],
        inplace=True
    )

    X = test_df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    y = test_df[
        "target"
    ].to_numpy(dtype=np.int8)

    if len(np.unique(y)) < 2:
        raise ValueError(
            "Common test period must contain both target classes."
        )

    print("X TEST SHAPE:", X.shape)
    print("POSITIVE SAMPLES:", int(y.sum()))
    print("NEGATIVE SAMPLES:", int((y == 0).sum()))
    print("POSITIVE PREVALENCE:", round(y.mean(), 6))

    # --------------------------------------------------------
    # 7. CHECK MODEL FEATURES
    # --------------------------------------------------------

    print("\nCHECKING MODEL FEATURES...")

    for name, package in [
        ("ONE-YEAR", one_year_package),
        ("FIVE-YEAR", five_year_package)
    ]:

        saved_features = package.get("features")

        if saved_features is None:
            raise ValueError(
                f"{name} model does not contain saved feature names."
            )

        if list(saved_features) != FEATURE_COLUMNS:
            raise ValueError(
                f"{name} model feature order does not match "
                "the comparison feature order."
            )

        print(name, "FEATURES VERIFIED")

    # --------------------------------------------------------
    # 8. EVALUATE BOTH MODELS
    # --------------------------------------------------------

    print("\nEVALUATING ONE-YEAR MODEL...")

    one_metrics, one_matrix, one_probabilities = evaluate_model(
        "One-Year Random Forest",
        one_year_package,
        X,
        y
    )

    print("ONE-YEAR MODEL COMPLETED")

    print("\nEVALUATING FIVE-YEAR MODEL...")

    five_metrics, five_matrix, five_probabilities = evaluate_model(
        "Five-Year Random Forest",
        five_year_package,
        X,
        y
    )

    print("FIVE-YEAR MODEL COMPLETED")

    # --------------------------------------------------------
    # 9. DISPLAY RESULTS
    # --------------------------------------------------------

    comparison = pd.DataFrame([
        one_metrics,
        five_metrics
    ])

    print("\n" + "=" * 65)
    print("MODEL COMPARISON RESULTS")
    print("=" * 65)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

    print("\nONE-YEAR CONFUSION MATRIX:")
    print(one_matrix)

    print("\nFIVE-YEAR CONFUSION MATRIX:")
    print(five_matrix)

    # --------------------------------------------------------
    # 10. SAVE RESULTS
    # --------------------------------------------------------

    comparison.to_csv(
        REPORT_DIR / "model_comparison_5years.csv",
        index=False
    )

    # Save confusion matrices.
    pd.DataFrame(
        one_matrix,
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    ).to_csv(
        REPORT_DIR / "one_year_confusion_matrix_common_test.csv"
    )

    pd.DataFrame(
        five_matrix,
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    ).to_csv(
        REPORT_DIR / "five_year_confusion_matrix_common_test.csv"
    )

    # --------------------------------------------------------
    # 11. SAVE SAMPLE-LEVEL PREDICTIONS
    # --------------------------------------------------------

    prediction_results = test_df[
        ["cell_id", "date", "target"]
    ].copy()

    prediction_results["one_year_probability"] = one_probabilities
    prediction_results["five_year_probability"] = five_probabilities

    prediction_results["one_year_prediction"] = (
        one_probabilities >= float(one_year_package["threshold"])
    ).astype(np.int8)

    prediction_results["five_year_prediction"] = (
        five_probabilities >= float(five_year_package["threshold"])
    ).astype(np.int8)

    prediction_results.to_csv(
        REPORT_DIR / "common_test_predictions_5years.csv",
        index=False
    )

    # --------------------------------------------------------
    # 12. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("MODEL COMPARISON COMPLETED")
    print("=" * 65)

    print("\nSAVED REPORTS:")
    print("1. model_comparison_5years.csv")
    print("2. one_year_confusion_matrix_common_test.csv")
    print("3. five_year_confusion_matrix_common_test.csv")
    print("4. common_test_predictions_5years.csv")

    print("\nIMPORTANT:")
    print(
        "Compare PR-AUC, precision, recall, F1 and Brier score."
    )
    print(
        "Do not choose a model using accuracy alone."
    )

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
