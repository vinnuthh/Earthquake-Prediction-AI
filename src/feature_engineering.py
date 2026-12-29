
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# 1. FIND PROJECT DIRECTORY AND LOAD DATA
# =====================================================

project_folder = Path(__file__).resolve().parent.parent

input_file = (
    project_folder / "dataset" / "cleaned_earthquake_data.csv"
)

output_file = (
    project_folder / "dataset" / "ml_features.csv"
)

df = pd.read_csv(input_file)

df["time"] = pd.to_datetime(
    df["time"], errors="coerce", utc=True
)

df = df.dropna(
    subset=["time", "latitude", "longitude",
            "depth", "magnitude"]
)

print("INPUT RECORDS:", len(df))


# =====================================================
# 2. CREATE GEOGRAPHICAL GRID (5° x 5°)
# =====================================================

df["lat_bin"] = np.floor(
    (df["latitude"] + 90) / 5
).clip(0, 35).astype(int)

df["lon_bin"] = np.floor(
    (df["longitude"] + 180) / 5
).clip(0, 71).astype(int)

df["cell_id"] = (
    df["lat_bin"] * 72 + df["lon_bin"]
)

print("GEOGRAPHICAL CELLS CREATED")


# =====================================================
# 3. CREATE DAILY EARTHQUAKE STATISTICS
# =====================================================

df["date"] = df["time"].dt.floor("D")

# Preserve negative depths in the original data.
# Exclude them from average-depth calculations.

df["valid_depth"] = df["depth"].where(
    df["depth"] >= 0
)

df["magnitude_4_plus"] = (
    df["magnitude"] >= 4.0
).astype(int)

df["strong_event"] = (
    df["magnitude"] >= 5.0
).astype(int)

daily = (
    df.groupby(["cell_id", "date"])
    .agg(
        event_count=("magnitude", "count"),
        magnitude_sum=("magnitude", "sum"),
        max_magnitude=("magnitude", "max"),
        depth_sum=("valid_depth", "sum"),
        valid_depth_count=("valid_depth", "count"),
        magnitude_4_plus=("magnitude_4_plus", "sum"),
        strong_event_count=("strong_event", "sum")
    )
    .reset_index()
)

print("DAILY STATISTICS CREATED")


# =====================================================
# 4. CREATE COMPLETE REGION-DATE PANEL
# =====================================================

all_cells = np.arange(36 * 72)

all_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D",
    tz="UTC"
)

full_index = pd.MultiIndex.from_product(
    [all_cells, all_dates],
    names=["cell_id", "date"]
)

panel = (
    daily.set_index(["cell_id", "date"])
    .reindex(full_index)
    .reset_index()
)

# Fill missing daily event counts with zero.

count_columns = [
    "event_count",
    "magnitude_sum",
    "depth_sum",
    "valid_depth_count",
    "magnitude_4_plus",
    "strong_event_count"
]

panel[count_columns] = (
    panel[count_columns].fillna(0)
)

# A day without an earthquake has no maximum magnitude.
# Zero is used as a no-event indicator.

panel["max_magnitude"] = (
    panel["max_magnitude"].fillna(0)
)

print("COMPLETE REGION-DATE PANEL CREATED")


# =====================================================
# 5. CALCULATE PREVIOUS 30-DAY FEATURES
# =====================================================

panel = panel.sort_values(
    ["cell_id", "date"]
).reset_index(drop=True)

grouped = panel.groupby("cell_id", sort=False)

# Shift by one day to prevent using current-day data.

def rolling_sum(column):
    return (
        grouped[column]
        .transform(
            lambda s: s.shift(1).rolling(
                window=30,
                min_periods=30
            ).sum()
        )
    )

def rolling_max(column):
    return (
        grouped[column]
        .transform(
            lambda s: s.shift(1).rolling(
                window=30,
                min_periods=30
            ).max()
        )
    )

panel["events_30d"] = rolling_sum("event_count")

panel["magnitude_sum_30d"] = (
    rolling_sum("magnitude_sum")
)

panel["max_magnitude_30d"] = (
    rolling_max("max_magnitude")
)

panel["depth_sum_30d"] = (
    rolling_sum("depth_sum")
)

panel["valid_depth_count_30d"] = (
    rolling_sum("valid_depth_count")
)

panel["magnitude_4_plus_30d"] = (
    rolling_sum("magnitude_4_plus")
)

# Calculate average magnitude.

panel["average_magnitude_30d"] = (
    panel["magnitude_sum_30d"] /
    panel["events_30d"].replace(0, np.nan)
)

# Calculate average valid depth.

panel["average_depth_30d"] = (
    panel["depth_sum_30d"] /
    panel["valid_depth_count_30d"].replace(0, np.nan)
)

# No previous earthquakes means no historical event
# information. Encode this explicitly using zero.

feature_columns_to_fill = [
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d"
]

panel[feature_columns_to_fill] = (
    panel[feature_columns_to_fill].fillna(0)
)

print("30-DAY FEATURES CREATED")


# =====================================================
# 6. CREATE FUTURE 7-DAY TARGET
# =====================================================

# Target = 1 if at least one M5+ earthquake occurs
# on the prediction date or during the next 6 days.

panel["future_7d_strong_events"] = (
    panel.groupby("cell_id")["strong_event_count"]
    .transform(
        lambda s: sum(
            s.shift(-i) for i in range(7)
        )
    )
)

panel["target"] = (
    panel["future_7d_strong_events"] > 0
).astype(int)

print("FUTURE TARGET CREATED")


# =====================================================
# 7. PREPARE FINAL MACHINE LEARNING DATASET
# =====================================================

feature_columns = [
    "cell_id",
    "date",
    "events_30d",
    "average_magnitude_30d",
    "max_magnitude_30d",
    "average_depth_30d",
    "magnitude_4_plus_30d",
    "target"
]

ml_df = panel[feature_columns].copy()

# Remove the first 30 days because complete historical
# information is not available.

ml_df = ml_df.dropna(
    subset=["events_30d"]
)

# Remove the final 6 days because their complete
# seven-day future outcome is not observable.

last_date = panel["date"].max()

ml_df = ml_df[
    ml_df["date"] <= (
        last_date - pd.Timedelta(days=6)
    )
].copy()

# Final safety check.

ml_df = ml_df.dropna()

# Sort records chronologically.

ml_df = ml_df.sort_values(
    ["date", "cell_id"]
).reset_index(drop=True)


# =====================================================
# 8. SAVE MACHINE LEARNING DATASET
# =====================================================

ml_df.to_csv(
    output_file,
    index=False
)


# =====================================================
# 9. DISPLAY FINAL RESULTS
# =====================================================

print("\n====================================")
print("FEATURE ENGINEERING COMPLETED")
print("====================================")

print("\nFINAL DATASET SHAPE:")
print(ml_df.shape)

print("\nFEATURE COLUMNS:")
print(ml_df.columns.tolist())

print("\nTARGET DISTRIBUTION:")
print(ml_df["target"].value_counts())

print("\nTARGET PERCENTAGES:")
print(
    (ml_df["target"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nMISSING VALUES:")
print(ml_df.isnull().sum())

print("\nTOTAL MISSING VALUES:")
print(ml_df.isnull().sum().sum())

print("\nSAVED FILE:")
print(output_file)

print("\n====================================")
print("PROCESS FINISHED SUCCESSFULLY")
print("====================================")
