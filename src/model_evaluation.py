
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    precision_recall_curve,
    roc_curve
)

from sklearn.dummy import DummyClassifier
from sklearn.calibration import calibration_curve


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "ml_features.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest_model.pkl")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)


# ==================================================
# 2. LOAD DATA AND MODEL
# ==================================================

print("\nLOADING DATA AND MODEL...")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"], utc=True)

saved = joblib.load(MODEL_PATH)

model = saved["model"]
feature_columns = saved["features"]
threshold = saved["threshold"]

print("DATA SHAPE:", df.shape)
print("SAVED MODEL THRESHOLD:", threshold)


# ==================================================
# 3. RECREATE GEOGRAPHICAL FEATURES
# ==================================================

print("\nCREATING GEOGRAPHICAL FEATURES...")

df["lat_bin"] = df["cell_id"] // 72
df["lon_bin"] = df["cell_id"] % 72

df["latitude"] = -90 + (df["lat_bin"] * 5) + 2.5
df["longitude"] = -180 + (df["lon_bin"] * 5) + 2.5

df["latitude_sin"] = np.sin(np.radians(df["latitude"]))
df["latitude_cos"] = np.cos(np.radians(df["latitude"]))

df["longitude_sin"] = np.sin(np.radians(df["longitude"]))
df["longitude_cos"] = np.cos(np.radians(df["longitude"]))

print("GEOGRAPHICAL FEATURES CREATED!")

# Verify that every required model feature exists.
missing_features = [
    feature for feature in feature_columns
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

print("ALL MODEL FEATURES AVAILABLE!")


# ==================================================
# 4. RECREATE CHRONOLOGICAL TEST SPLIT
# ==================================================

print("\nPREPARING TEST DATA...")

unique_dates = np.sort(df["date"].unique())

n_dates = len(unique_dates)

validation_start = pd.Timestamp(
    unique_dates[int(n_dates * 0.70)]
)

test_start = pd.Timestamp(
    unique_dates[int(n_dates * 0.85)]
)

train_mask = (
    df["date"] <= validation_start - pd.Timedelta(days=7)
)

validation_mask = (
    (df["date"] >= validation_start)
    & (df["date"] <= test_start - pd.Timedelta(days=7))
)

test_mask = df["date"] >= test_start

test_df = df.loc[test_mask].copy()

X_test = test_df[feature_columns]
y_test = test_df["target"].astype(int)

print("TRAINING SAMPLES:", train_mask.sum())
print("VALIDATION SAMPLES:", validation_mask.sum())
print("TEST SAMPLES:", len(test_df))

print("TEST START:", test_df["date"].min())
print("TEST END:", test_df["date"].max())


# ==================================================
# 5. GENERATE MODEL PREDICTIONS
# ==================================================

print("\nGENERATING RANDOM FOREST PREDICTIONS...")

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

print("PREDICTIONS GENERATED SUCCESSFULLY!")


# ==================================================
# 6. BASELINE COMPARISON
# ==================================================

print("\nBASELINE MODEL COMPARISON")

train_df = df.loc[train_mask]

X_train = train_df[feature_columns]
y_train = train_df["target"].astype(int)

baseline = DummyClassifier(strategy="prior")

baseline.fit(X_train, y_train)

baseline_probabilities = baseline.predict_proba(X_test)[:, 1]

model_ap = average_precision_score(
    y_test,
    probabilities
)

baseline_ap = average_precision_score(
    y_test,
    baseline_probabilities
)

print(
    f"Random Forest Average Precision: {model_ap:.4f}"
)

print(
    f"Baseline Average Precision:      {baseline_ap:.4f}"
)


# ==================================================
# 7. CLASSIFICATION METRICS
# ==================================================

print("\nCLASSIFICATION RESULTS")

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

print("Accuracy: ", accuracy)
print("Precision:", precision)
print("Recall:   ", recall)
print("F1 Score: ", f1)
print("PR-AUC:   ", model_ap)

if len(np.unique(y_test)) == 2:
    roc_auc = roc_auc_score(y_test, probabilities)
    print("ROC-AUC:  ", roc_auc)
else:
    roc_auc = None
    print("ROC-AUC unavailable: only one class in test data.")

model_brier = brier_score_loss(
    y_test, probabilities
)

baseline_brier = brier_score_loss(
    y_test, baseline_probabilities
)

print("Model Brier Score:   ", model_brier)
print("Baseline Brier Score:", baseline_brier)

print("\nDETAILED CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# ==================================================
# 8. CONFUSION MATRIX
# ==================================================

print("\nGENERATING CONFUSION MATRIX...")

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No M5+ event", "M5+ event"],
    yticklabels=["No M5+ event", "M5+ event"]
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.close()


# ==================================================
# 9. PRECISION-RECALL CURVE
# ==================================================

print("GENERATING PRECISION-RECALL CURVE...")

precision_curve, recall_curve, _ = precision_recall_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall_curve,
    precision_curve,
    label=f"Random Forest (AP={model_ap:.3f})"
)

plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    label=f"Positive prevalence={y_test.mean():.3f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "precision_recall_curve.png"),
    dpi=300
)

plt.close()


# ==================================================
# 10. ROC CURVE
# ==================================================

print("GENERATING ROC CURVE...")

if len(np.unique(y_test)) == 2:

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"Random Forest (AUC={roc_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random baseline"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(REPORT_DIR, "roc_curve.png"),
        dpi=300
    )

    plt.close()


# ==================================================
# 11. PROBABILITY CALIBRATION
# ==================================================

print("GENERATING CALIBRATION CURVE...")

fraction_positive, mean_predicted = calibration_curve(
    y_test,
    probabilities,
    n_bins=10,
    strategy="quantile"
)

baseline_fraction, baseline_mean = calibration_curve(
    y_test,
    baseline_probabilities,
    n_bins=10,
    strategy="quantile"
)

plt.figure(figsize=(8, 6))

plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="Random Forest"
)

plt.plot(
    baseline_mean,
    baseline_fraction,
    marker="s",
    label="Prior baseline"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

plt.xlabel("Mean predicted probability")
plt.ylabel("Observed positive frequency")
plt.title("Probability Calibration Curve")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "calibration_curve.png"),
    dpi=300
)

plt.close()


# ==================================================
# 12. MONTHLY TEST PERFORMANCE
# ==================================================

print("\nMONTHLY TEST PERFORMANCE")

test_df["probability"] = probabilities
test_df["prediction"] = predictions

test_df["month"] = (
    test_df["date"].dt.strftime("%Y-%m")
)

monthly_results = []

for month, group in test_df.groupby("month"):

    actual = group["target"].astype(int)
    predicted = group["prediction"]

    monthly_results.append({

        "month": month,

        "samples": len(group),

        "positive_cases": int(actual.sum()),

        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),

        "recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),

        "f1": f1_score(
            actual,
            predicted,
            zero_division=0
        )

    })

monthly_df = pd.DataFrame(monthly_results)

print(monthly_df.to_string(index=False))

monthly_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "monthly_test_performance.csv"
    ),
    index=False
)


# ==================================================
# 13. THRESHOLD ANALYSIS
# ==================================================

print("\nTHRESHOLD ANALYSIS")

threshold_values = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    threshold
]

threshold_results = []

for t in sorted(set(threshold_values)):

    pred = (
        probabilities >= t
    ).astype(int)

    threshold_results.append({

        "threshold": t,

        "precision": precision_score(
            y_test,
            pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_test,
            pred,
            zero_division=0
        ),

        "flagged_samples": int(pred.sum())

    })

threshold_df = pd.DataFrame(threshold_results)

print(threshold_df.to_string(index=False))

threshold_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "threshold_analysis.csv"
    ),
    index=False
)


# ==================================================
# 14. FEATURE IMPORTANCE
# ==================================================

print("\nGENERATING FEATURE IMPORTANCE GRAPH")

importance_df = pd.DataFrame({

    "feature": feature_columns,

    "importance": model.feature_importances_

}).sort_values(
    "importance",
    ascending=True
)

plt.figure(figsize=(9, 6))

plt.barh(
    importance_df["feature"],
    importance_df["importance"]
)

plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")

plt.tight_layout()

plt.savefig(
    os.path.join(
        REPORT_DIR,
        "feature_importance_evaluation.png"
    ),
    dpi=300
)

plt.close()


# ==================================================
# 15. SAVE EVALUATION SUMMARY
# ==================================================

summary = {

    "test_samples": len(y_test),

    "positive_cases": int(y_test.sum()),

    "positive_prevalence": float(y_test.mean()),

    "threshold": float(threshold),

    "accuracy": float(accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "average_precision": float(model_ap),

    "baseline_average_precision": float(baseline_ap),

    "roc_auc": (
        float(roc_auc)
        if roc_auc is not None
        else None
    ),

    "brier_score": float(model_brier),

    "baseline_brier_score": float(baseline_brier)

}

summary_df = pd.DataFrame([summary])

summary_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "evaluation_summary.csv"
    ),
    index=False
)


# ==================================================
# 16. FINAL OUTPUT
# ==================================================

print("\n========================================")
print("ADVANCED MODEL EVALUATION COMPLETED!")
print("========================================")

print("\nREPORTS SAVED IN:")
print(REPORT_DIR)

print("\nGENERATED FILES:")

print("1. confusion_matrix.png")
print("2. precision_recall_curve.png")
print("3. roc_curve.png")
print("4. calibration_curve.png")
print("5. feature_importance_evaluation.png")
print("6. monthly_test_performance.csv")
print("7. threshold_analysis.csv")
print("8. evaluation_summary.csv")

print("\nPROJECT STAGE 9 COMPLETED!")
