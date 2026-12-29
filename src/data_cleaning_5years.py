
import os
import pandas as pd
import numpy as np


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "earthquake_data_5years.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "cleaned_earthquake_data_5years.csv"
)


# ==================================================
# 2. LOAD DATA
# ==================================================

print("\nLOADING FIVE-YEAR EARTHQUAKE DATA...")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

original_count = len(df)

print("RAW DATA SHAPE:", df.shape)
print("ORIGINAL RECORDS:", original_count)


# ==================================================
# 3. STANDARDIZE COLUMN NAMES
# ==================================================

df.columns = df.columns.str.strip().str.lower()

required_columns = [
    "id",
    "time",
    "latitude",
    "longitude",
    "depth",
    "magnitude",
    "place"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# ==================================================
# 4. REMOVE DUPLICATES
# ==================================================

print("\nREMOVING DUPLICATES...")

before_duplicates = len(df)

df = df.drop_duplicates(
    subset=["id"]
)

duplicates_removed = (
    before_duplicates - len(df)
)

print("DUPLICATES REMOVED:", duplicates_removed)


# ==================================================
# 5. CONVERT DATA TYPES
# ==================================================

print("\nCONVERTING DATA TYPES...")

df["time"] = pd.to_datetime(
    df["time"],
    errors="coerce",
    utc=True
)

numeric_columns = [
    "latitude",
    "longitude",
    "depth",
    "magnitude"
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ==================================================
# 6. HANDLE MISSING VALUES
# ==================================================

print("\nCHECKING MISSING VALUES...")

print(df.isnull().sum())

# Time, coordinates and magnitude are essential.
df = df.dropna(
    subset=[
        "time",
        "latitude",
        "longitude",
        "magnitude"
    ]
)

# Missing depth is retained as NaN.
# It will be excluded from depth statistics later.

# Missing place is replaced with a descriptive label.
df["place"] = df["place"].fillna(
    "Unknown location"
)

# Missing event IDs receive unique placeholders.
missing_id = (
    df["id"].isna()
    | df["id"].astype(str).str.strip().eq("")
)

df.loc[missing_id, "id"] = [
    f"missing_id_{i}"
    for i in range(missing_id.sum())
]


# ==================================================
# 7. VALIDATE COORDINATES
# ==================================================

print("\nVALIDATING COORDINATES...")

invalid_coordinates = (
    (df["latitude"] < -90)
    | (df["latitude"] > 90)
    | (df["longitude"] < -180)
    | (df["longitude"] > 180)
)

print(
    "INVALID COORDINATE RECORDS:",
    invalid_coordinates.sum()
)

df = df.loc[
    ~invalid_coordinates
].copy()


# ==================================================
# 8. VALIDATE MAGNITUDE
# ==================================================

print("\nVALIDATING MAGNITUDE...")

invalid_magnitude = (
    ~np.isfinite(df["magnitude"])
    | (df["magnitude"] < 2.5)
    | (df["magnitude"] > 10)
)

print(
    "INVALID MAGNITUDE RECORDS:",
    invalid_magnitude.sum()
)

df = df.loc[
    ~invalid_magnitude
].copy()


# ==================================================
# 9. INVESTIGATE DEPTH VALUES
# ==================================================

print("\nINVESTIGATING DEPTH...")

invalid_depth = (
    ~np.isfinite(df["depth"])
    | (df["depth"] < -10)
    | (df["depth"] > 1000)
)

print(
    "DEPTH VALUES TO INVESTIGATE:",
    invalid_depth.sum()
)

# Do not automatically delete negative depths.
# Preserve original depth values for investigation.
# Exclude clearly implausible values from the cleaned
# depth field while retaining the earthquake event.

df.loc[
    invalid_depth,
    "depth"
] = np.nan


# ==================================================
# 10. DATE RANGE VALIDATION
# ==================================================

print("\nVALIDATING DATE RANGE...")

start_date = pd.Timestamp(
    "2021-12-25",
    tz="UTC"
)

end_date = pd.Timestamp(
    "2026-12-25",
    tz="UTC"
)

invalid_dates = (
    (df["time"] < start_date)
    | (df["time"] >= end_date)
)

print(
    "RECORDS OUTSIDE REQUESTED DATE RANGE:",
    invalid_dates.sum()
)

df = df.loc[
    ~invalid_dates
].copy()


# ==================================================
# 11. SORT DATA
# ==================================================

df = df.sort_values(
    "time"
).reset_index(drop=True)


# ==================================================
# 12. FINAL MISSING VALUE CHECK
# ==================================================

print("\nFINAL MISSING VALUES:")

print(df.isnull().sum())


# ==================================================
# 13. SAVE CLEANED DATA
# ==================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# 14. FINAL REPORT
# ==================================================

print("\n========================================")
print("FIVE-YEAR DATA CLEANING COMPLETED!")
print("========================================")

print("ORIGINAL RECORDS:", original_count)

print("FINAL CLEANED RECORDS:", len(df))

print(
    "RECORDS REMOVED:",
    original_count - len(df)
)

print(
    "EARLIEST RECORD:",
    df["time"].min()
)

print(
    "LATEST RECORD:",
    df["time"].max()
)

print(
    "MINIMUM MAGNITUDE:",
    df["magnitude"].min()
)

print(
    "MAXIMUM MAGNITUDE:",
    df["magnitude"].max()
)

print(
    "AVERAGE MAGNITUDE:",
    round(df["magnitude"].mean(), 2)
)

print("\nYEARLY EARTHQUAKE COUNTS:")

print(
    df.groupby(
        df["time"].dt.year
    ).size().to_string()
)

print("\nMONTHLY EARTHQUAKE COUNTS:")

print(
    df.groupby(
        df["time"].dt.strftime("%Y-%m")
    ).size().to_string()
)

print("\nCLEANED DATASET SAVED:")
print(OUTPUT_FILE)

print("\nNEXT STEP: FIVE-YEAR FEATURE ENGINEERING")
