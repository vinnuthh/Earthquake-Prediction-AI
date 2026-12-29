
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "dataset" / "ml_features_5years.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "random_forest_model_5years.pkl"
REPORT_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42

# Keep all positive samples and sample at most this many
# negative samples per positive training sample.
NEGATIVE_TO_POSITIVE_RATIO = 15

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
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 55)
    print("FIVE-YEAR RANDOM FOREST MODEL TRAINING")
    print("=" * 55)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\nLOADING FIVE-YEAR FEATURE DATASET...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Run feature_engineering_5years.py first."
        )

    df = pd.read_csv(DATA_FILE)

    print("DATA SHAPE:", df.shape)

    required_columns = [
        "cell_id",
        "date",
        "events_30d",
        "average_magnitude_30d",
        "max_magnitude_30d",
        "average_depth_30d",
        "magnitude_4_plus_30d",
        "target"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # --------------------------------------------------------
    # 2. PREPARE DATA
    # --------------------------------------------------------

    print("\nPREPARING FEATURES...")

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    df.dropna(
        subset=["date", "cell_id", "target"],
        inplace=True
    )

    df["cell_id"] = df["cell_id"].astype(np.int32)
    df["target"] = df["target"].astype(np.int8)

    if not df["target"].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    # Geographic coordinates derived from cell_id.
    df["lat_bin"] = df["cell_id"] // 72
    df["lon_bin"] = df["cell_id"] % 72

    latitude = (
        -90 + df["lat_bin"].to_numpy(dtype=np.float32) * 5 + 2.5
    )

    longitude = (
        -180 + df["lon_bin"].to_numpy(dtype=np.float32) * 5 + 2.5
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
        subset=FEATURE_COLUMNS,
        inplace=True
    )

    df.sort_values(
        "date",
        inplace=True
    )

    df.reset_index(drop=True, inplace=True)

    print("CLEAN DATA SHAPE:", df.shape)
    print("EARLIEST DATE:", df["date"].min())
    print("LATEST DATE:", df["date"].max())

    print("\nTARGET DISTRIBUTION:")
    print(df["target"].value_counts())

    print("\nTARGET PERCENTAGE:")
    print(
        (df["target"].value_counts(normalize=True) * 100)
        .round(4)
    )

    # --------------------------------------------------------
    # 3. CHRONOLOGICAL SPLIT
    # --------------------------------------------------------

    print("\nCREATING CHRONOLOGICAL DATA SPLIT...")

    unique_dates = np.sort(
        df["date"].unique()
    )

    n_dates = len(unique_dates)

    if n_dates < 100:
        raise ValueError("Not enough dates for chronological splitting.")

    validation_start = pd.Timestamp(
        unique_dates[int(n_dates * 0.70)]
    )

    test_start = pd.Timestamp(
        unique_dates[int(n_dates * 0.85)]
    )

    # Seven-day purge to reduce overlap between future target windows.
    train_end = validation_start - pd.Timedelta(days=7)
    validation_end = test_start - pd.Timedelta(days=7)

    train_mask = df["date"] <= train_end

    validation_mask = (
        (df["date"] >= validation_start)
        & (df["date"] <= validation_end)
    )

    test_mask = df["date"] >= test_start

    train_df = df.loc[train_mask].copy()
    validation_df = df.loc[validation_mask].copy()
    test_df = df.loc[test_mask].copy()

    print("TRAINING SAMPLES:", len(train_df))
    print("VALIDATION SAMPLES:", len(validation_df))
    print("TEST SAMPLES:", len(test_df))

    print("\nTRAINING END:", train_df["date"].max())
    print("VALIDATION START:", validation_df["date"].min())
    print("VALIDATION END:", validation_df["date"].max())
    print("TEST START:", test_df["date"].min())
    print("TEST END:", test_df["date"].max())

    if train_df.empty or validation_df.empty or test_df.empty:
        raise ValueError("One of the chronological data splits is empty.")

    if train_df["target"].nunique() < 2:
        raise ValueError("Training data must contain both target classes.")

    if validation_df["target"].nunique() < 2:
        raise ValueError("Validation data must contain both target classes.")

    if test_df["target"].nunique() < 2:
        raise ValueError("Test data must contain both target classes.")

    # --------------------------------------------------------
    # 4. HANDLE CLASS IMBALANCE
    # --------------------------------------------------------

    print("\nHANDLING CLASS IMBALANCE...")

    positive_train = train_df[
        train_df["target"] == 1
    ]

    negative_train = train_df[
        train_df["target"] == 0
    ]

    if len(positive_train) == 0:
        raise ValueError("No positive training samples found.")

    maximum_negatives = (
        len(positive_train) * NEGATIVE_TO_POSITIVE_RATIO
    )

    if len(negative_train) > maximum_negatives:

        negative_train = negative_train.sample(
            n=maximum_negatives,
            random_state=RANDOM_STATE
        )

    sampled_train = pd.concat(
        [positive_train, negative_train],
        ignore_index=True
    )

    sampled_train = sampled_train.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print("ORIGINAL TRAINING SAMPLES:", len(train_df))
    print("POSITIVE TRAINING SAMPLES:", len(positive_train))
    print("SAMPLED NEGATIVE SAMPLES:", len(negative_train))
    print("FINAL TRAINING SAMPLES:", len(sampled_train))

    print("\nSAMPLED TARGET DISTRIBUTION:")
    print(sampled_train["target"].value_counts())

    # --------------------------------------------------------
    # 5. PREPARE ARRAYS
    # --------------------------------------------------------

    print("\nPREPARING NUMPY ARRAYS...")

    X_train = sampled_train[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    y_train = sampled_train[
        "target"
    ].to_numpy(dtype=np.int8)

    X_validation = validation_df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    y_validation = validation_df[
        "target"
    ].to_numpy(dtype=np.int8)

    X_test = test_df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float32)

    y_test = test_df[
        "target"
    ].to_numpy(dtype=np.int8)

    print("X TRAIN:", X_train.shape)
    print("X VALIDATION:", X_validation.shape)
    print("X TEST:", X_test.shape)

    # --------------------------------------------------------
    # 6. TRAIN RANDOM FOREST
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("TRAINING RANDOM FOREST")
    print("=" * 55)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_samples=0.8
    )

    model.fit(
        X_train,
        y_train
    )

    print("\nMODEL TRAINING COMPLETED!")

    # --------------------------------------------------------
    # 7. VALIDATION AND THRESHOLD SELECTION
    # --------------------------------------------------------

    print("\nSELECTING THRESHOLD USING VALIDATION DATA...")

    validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    precision_values, recall_values, thresholds = (
        precision_recall_curve(
            y_validation,
            validation_probabilities
        )
    )

    if len(thresholds) == 0:
        raise ValueError("Could not calculate validation thresholds.")

    f1_values = (
        2 * precision_values[:-1] * recall_values[:-1]
        / (
            precision_values[:-1]
            + recall_values[:-1]
            + 1e-10
        )
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    print("BEST VALIDATION THRESHOLD:", best_threshold)
    print("VALIDATION PRECISION:", precision_values[best_index])
    print("VALIDATION RECALL:", recall_values[best_index])
    print("VALIDATION F1:", f1_values[best_index])

    # --------------------------------------------------------
    # 8. TEST EVALUATION
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("FINAL TEST EVALUATION")
    print("=" * 55)

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(np.int8)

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

    average_precision = average_precision_score(
        y_test,
        test_probabilities
    )

    roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    brier = brier_score_loss(
        y_test,
        test_probabilities
    )

    baseline_brier = brier_score_loss(
        y_test,
        np.full(
            len(y_test),
            y_test.mean(),
            dtype=np.float32
        )
    )

    baseline_ap = y_test.mean()

    matrix = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )

    print("\nTEST ACCURACY:", accuracy)
    print("TEST PRECISION:", precision)
    print("TEST RECALL:", recall)
    print("TEST F1 SCORE:", f1)
    print("TEST AVERAGE PRECISION / PR-AUC:", average_precision)
    print("TEST ROC-AUC:", roc_auc)
    print("MODEL BRIER SCORE:", brier)
    print("TEST PREVALENCE BASELINE BRIER SCORE:", baseline_brier)
    print("BASELINE AVERAGE PRECISION:", baseline_ap)

    print("\nCONFUSION MATRIX:")
    print(matrix)

    print("\nCLASSIFICATION REPORT:")
    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 9. SAVE EVALUATION SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "Average Precision",
            "ROC-AUC",
            "Model Brier Score",
            "Baseline Brier Score",
            "Baseline Average Precision",
            "Classification Threshold",
            "Training Samples Used",
            "Validation Samples",
            "Test Samples"
        ],

        "Value": [
            accuracy,
            precision,
            recall,
            f1,
            average_precision,
            roc_auc,
            brier,
            baseline_brier,
            baseline_ap,
            best_threshold,
            len(sampled_train),
            len(validation_df),
            len(test_df)
        ]
    })

    summary.to_csv(
        REPORT_DIR / "evaluation_summary_5years.csv",
        index=False
    )

    # --------------------------------------------------------
    # 10. SAVE CONFUSION MATRIX
    # --------------------------------------------------------

    plt.figure(figsize=(7, 6))

    plt.imshow(
        matrix,
        interpolation="nearest"
    )

    plt.title("Five-Year Model Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.xticks([0, 1], ["No M5+", "M5+"])
    plt.yticks([0, 1], ["No M5+", "M5+"])

    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center"
            )

    plt.colorbar()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "confusion_matrix_5years.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 11. SAVE PRECISION-RECALL CURVE
    # --------------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall_values,
        precision_values,
        label="Validation"
    )

    test_precision, test_recall, _ = precision_recall_curve(
        y_test,
        test_probabilities
    )

    plt.plot(
        test_recall,
        test_precision,
        label="Test"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Five-Year Precision-Recall Curve")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "precision_recall_5years.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 12. SAVE FEATURE IMPORTANCE
    # --------------------------------------------------------

    importance_df = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    importance_df.to_csv(
        REPORT_DIR / "feature_importance_5years.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Importance")
    plt.title("Five-Year Random Forest Feature Importance")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "feature_importance_5years.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 13. SAVE MODEL
    # --------------------------------------------------------

    print("\nSAVING FIVE-YEAR MODEL...")

    model_package = {
        "model": model,
        "features": FEATURE_COLUMNS,
        "threshold": best_threshold,
        "grid_size": GRID_SIZE if "GRID_SIZE" in globals() else 5,
        "history_days": 30,
        "future_days": 7,
        "earthquake_threshold": 5.0
    }

    joblib.dump(
        model_package,
        MODEL_FILE,
        compress=3
    )

    # --------------------------------------------------------
    # 14. FINAL OUTPUT
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("FIVE-YEAR MODEL TRAINING COMPLETED")
    print("=" * 55)

    print("\nMODEL FILE:")
    print(MODEL_FILE)

    print("\nREPORT FILES:")
    print("1. evaluation_summary_5years.csv")
    print("2. confusion_matrix_5years.png")
    print("3. precision_recall_5years.png")
    print("4. feature_importance_5years.csv")
    print("5. feature_importance_5years.png")

    print("\nIMPORTANT:")
    print("Evaluate model performance using PR-AUC, precision,")
    print("recall and Brier score, not accuracy alone.")

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()
