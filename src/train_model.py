
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

# =====================================================
# 1. LOAD FEATURE DATASET
# =====================================================

project_folder = Path(__file__).resolve().parent.parent

input_file = project_folder / "dataset" / "ml_features.csv"
model_folder = project_folder / "models"

model_folder.mkdir(exist_ok=True)

df = pd.read_csv(input_file, parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)

print("DATASET SHAPE:", df.shape)


# =====================================================
# 2. CREATE GEOGRAPHICAL FEATURES
# =====================================================

# Decode the geographical grid cell ID.

lat_bin = df["cell_id"] // 72
lon_bin = df["cell_id"] % 72

# Calculate the centre of each 5-degree grid cell.

latitude = -87.5 + lat_bin * 5
longitude = -177.5 + lon_bin * 5

# Convert coordinates into cyclical features.

lat_rad = np.radians(latitude)
lon_rad = np.radians(longitude)

df["latitude_sin"] = np.sin(lat_rad)
df["latitude_cos"] = np.cos(lat_rad)

df["longitude_sin"] = np.sin(lon_rad)
df["longitude_cos"] = np.cos(lon_rad)


# =====================================================
# 3. DEFINE FEATURES AND TARGET
# =====================================================

feature_columns = [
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

X = df[feature_columns]
y = df["target"].astype(int)

print("\nFEATURES:", feature_columns)

print("\nTARGET DISTRIBUTION:")
print(y.value_counts())


# =====================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# =====================================================

unique_dates = np.sort(df["date"].unique())

n_dates = len(unique_dates)

validation_start = pd.Timestamp(
    unique_dates[int(n_dates * 0.70)]
)

test_start = pd.Timestamp(
    unique_dates[int(n_dates * 0.85)]
)

# Purge six days before each boundary.
# This prevents future seven-day target windows
# from crossing between data splits.

train_mask = (
    df["date"] <= validation_start - pd.Timedelta(days=7)
)

validation_mask = (
    (df["date"] >= validation_start) &
    (df["date"] <= test_start - pd.Timedelta(days=7))
)

test_mask = df["date"] >= test_start

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_validation = X.loc[validation_mask]
y_validation = y.loc[validation_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("\nTRAINING SAMPLES:", len(X_train))
print("VALIDATION SAMPLES:", len(X_validation))
print("TEST SAMPLES:", len(X_test))

if min(
    y_train.sum(),
    y_validation.sum(),
    y_test.sum()
) == 0:
    raise ValueError(
        "At least one data split has no positive samples. "
        "Check the date distribution before training."
    )


# =====================================================
# 5. TRAIN RANDOM FOREST CLASSIFIER
# =====================================================

print("\nTRAINING RANDOM FOREST MODEL...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=16,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")


# =====================================================
# 6. SELECT CLASSIFICATION THRESHOLD
# =====================================================

validation_probabilities = model.predict_proba(
    X_validation
)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_validation,
    validation_probabilities
)

# Choose the threshold with the highest validation F1.
# Do not use the test set to select this threshold.

f1_scores = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-12)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

print("\nBEST VALIDATION THRESHOLD:", best_threshold)
print("VALIDATION F1:", f1_scores[best_index])


# =====================================================
# 7. EVALUATE ON UNSEEN TEST DATA
# =====================================================

test_probabilities = model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n====================================")
print("FINAL TEST RESULTS")
print("====================================")

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, test_predictions))

print(
    "\nPR-AUC (AVERAGE PRECISION):",
    average_precision_score(
        y_test,
        test_probabilities
    )
)

if y_test.nunique() == 2:
    print(
        "ROC-AUC:",
        roc_auc_score(
            y_test,
            test_probabilities
        )
    )


# =====================================================
# 8. FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance.to_string(index=False))


# =====================================================
# 9. SAVE TRAINED MODEL
# =====================================================

model_path = model_folder / "random_forest_model.pkl"

joblib.dump(
    {
        "model": model,
        "features": feature_columns,
        "threshold": float(best_threshold)
    },
    model_path
)

print("\nMODEL SAVED SUCCESSFULLY!")
print("MODEL PATH:", model_path)

print("\n====================================")
print("TRAINING PROCESS COMPLETED")
print("====================================")
