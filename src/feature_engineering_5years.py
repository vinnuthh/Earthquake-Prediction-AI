
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import gc

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "dataset" / "cleaned_earthquake_data_5years.csv"
OUTPUT_FILE = PROJECT_ROOT / "dataset" / "ml_features_5years.csv"

START_DATE = pd.Timestamp("2021-12-25", tz="UTC")
END_DATE = pd.Timestamp("2026-12-25", tz="UTC")  # Exclusive

GRID_SIZE = 5
LAT_BINS = 36
LON_BINS = 72
TOTAL_CELLS = LAT_BINS * LON_BINS

HISTORY_DAYS = 30
FUTURE_DAYS = 7
EARTHQUAKE_THRESHOLD = 5.0

# ============================================================
# HELPER FUNCTION
# ============================================================

def rolling_previous_days(data, window):
    """
    Calculates the sum of the previous 'window' days.

    The current prediction day is excluded.
    """

    cumulative = np.cumsum(
        data,
        axis=1,
        dtype=np.float64
    )

    cumulative = np.concatenate(
        [
            np.zeros((data.shape[0], 1), dtype=np.float64),
            cumulative
        ],
        axis=1
    )

    return (
        cumulative[:, window:]
        - cumulative[:, :-window]
    )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 40)
    print("FIVE-YEAR FEATURE ENGINEERING")
    print("=" * 40)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\nLOADING CLEANED EARTHQUAKE DATA...")

    if not INPUT_FILE.exists():
        print("ERROR: Input file not found:")
        print(INPUT_FILE)
        sys.exit(1)

    df = pd.read_csv(INPUT_FILE)

    print("INPUT RECORDS:", len(df))

    # Support either USGS 'mag' or cleaned 'magnitude' column.
    if "mag" not in df.columns and "magnitude" in df.columns:
        df.rename(columns={"magnitude": "mag"}, inplace=True)

    required_columns = [
        "time",
        "latitude",
        "longitude",
        "mag",
        "depth"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print("ERROR: Missing columns:", missing_columns)
        print("AVAILABLE COLUMNS:", list(df.columns))
        sys.exit(1)

    # --------------------------------------------------------
    # 2. CLEAN AND VALIDATE DATA
    # --------------------------------------------------------

    print("\nVALIDATING DATE RANGE...")

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce",
        utc=True
    )

    for col in ["latitude", "longitude", "mag", "depth"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df.dropna(
        subset=[
            "time",
            "latitude",
            "longitude",
            "mag"
        ],
        inplace=True
    )

    df = df[
        (df["time"] >= START_DATE)
        & (df["time"] < END_DATE)
    ].copy()

    df = df[
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & df["mag"].between(2.5, 10.0)
    ].copy()

    if df.empty:
        print("ERROR: No valid earthquake records found.")
        sys.exit(1)

    print("EARLIEST RECORD:", df["time"].min())
    print("LATEST RECORD:", df["time"].max())

    # --------------------------------------------------------
    # 3. CREATE GEOGRAPHICAL GRID
    # --------------------------------------------------------

    print("\nCREATING 5-DEGREE GEOGRAPHICAL GRID...")

    df["lat_bin"] = np.floor(
        (df["latitude"] + 90) / GRID_SIZE
    ).astype(np.int16)

    df["lon_bin"] = np.floor(
        (df["longitude"] + 180) / GRID_SIZE
    ).astype(np.int16)

    df["lat_bin"] = df["lat_bin"].clip(0, LAT_BINS - 1)
    df["lon_bin"] = df["lon_bin"].clip(0, LON_BINS - 1)

    df["cell_id"] = (
        df["lat_bin"] * LON_BINS
        + df["lon_bin"]
    ).astype(np.int32)

    print("TOTAL GEOGRAPHICAL CELLS:", TOTAL_CELLS)
    print("ACTIVE CELLS:", df["cell_id"].nunique())

    # --------------------------------------------------------
    # 4. CREATE COMPLETE DAILY INDEX
    # --------------------------------------------------------

    print("\nCREATING COMPLETE DAILY TIME INDEX...")

    dates = pd.date_range(
        start=START_DATE,
        end=END_DATE - pd.Timedelta(days=1),
        freq="D"
    )

    n_days = len(dates)

    print("TOTAL DAYS:", n_days)

    feature_days = (
        n_days - HISTORY_DAYS - FUTURE_DAYS + 1
    )

    if feature_days <= 0:
        print("ERROR: Not enough days for feature engineering.")
        sys.exit(1)

    expected_samples = TOTAL_CELLS * feature_days

    print("VALID PREDICTION DAYS:", feature_days)
    print("EXPECTED OUTPUT SAMPLES:", expected_samples)

    # --------------------------------------------------------
    # 5. CONVERT RECORDS TO DAILY CELL INDICES
    # --------------------------------------------------------

    print("\nCALCULATING DAILY EARTHQUAKE STATISTICS...")

    df["day_index"] = (
        (df["time"].dt.normalize() - START_DATE)
        .dt.days
    ).astype(np.int32)

    cell_ids = df["cell_id"].to_numpy(dtype=np.int32)
    day_ids = df["day_index"].to_numpy(dtype=np.int32)

    magnitudes = df["mag"].to_numpy(dtype=np.float32)
    depths = df["depth"].to_numpy(dtype=np.float32)

    flat_indices = (
        cell_ids * n_days + day_ids
    )

    total_positions = TOTAL_CELLS * n_days

    # Daily earthquake counts.
    daily_events = np.bincount(
        flat_indices,
        minlength=total_positions
    ).reshape(TOTAL_CELLS, n_days).astype(np.float32)

    # Daily magnitude sum.
    daily_magnitude_sum = np.bincount(
        flat_indices,
        weights=magnitudes,
        minlength=total_positions
    ).reshape(TOTAL_CELLS, n_days).astype(np.float32)

    # Daily maximum magnitude.
    daily_max_flat = np.zeros(
        total_positions,
        dtype=np.float32
    )

    np.maximum.at(
        daily_max_flat,
        flat_indices,
        magnitudes
    )

    daily_max_magnitude = daily_max_flat.reshape(
        TOTAL_CELLS,
        n_days
    )

    del daily_max_flat

    # Daily magnitude 4+ counts.
    magnitude_4_mask = magnitudes >= 4.0

    daily_magnitude_4_plus = np.bincount(
        flat_indices[magnitude_4_mask],
        minlength=total_positions
    ).reshape(TOTAL_CELLS, n_days).astype(np.float32)

    # Daily depth statistics.
    valid_depth_mask = (
        np.isfinite(depths)
        & (depths >= 0)
        & (depths <= 1000)
    )

    daily_depth_sum = np.bincount(
        flat_indices[valid_depth_mask],
        weights=depths[valid_depth_mask],
        minlength=total_positions
    ).reshape(TOTAL_CELLS, n_days).astype(np.float32)

    daily_valid_depth_count = np.bincount(
        flat_indices[valid_depth_mask],
        minlength=total_positions
    ).reshape(TOTAL_CELLS, n_days).astype(np.float32)

    # Daily M5+ earthquake counts for future target.
    magnitude_5_mask = magnitudes >= EARTHQUAKE_THRESHOLD

    daily_magnitude_5_plus = np.bincount(
        flat_indices[magnitude_5_mask],
        minlength=total_positions
    ).reshape(TOTAL_CELLS, n_days).astype(np.int32)

    print("DAILY STATISTICS CREATED!")

    # Free original dataframe and temporary arrays.
    del df
    del flat_indices
    del cell_ids
    del day_ids
    del magnitudes
    del depths

    gc.collect()

    # --------------------------------------------------------
    # 6. CALCULATE PREVIOUS 30-DAY FEATURES
    # --------------------------------------------------------

    print("\nCALCULATING PREVIOUS 30-DAY FEATURES...")

    events_30d_all = rolling_previous_days(
        daily_events,
        HISTORY_DAYS
    )

    magnitude_sum_30d_all = rolling_previous_days(
        daily_magnitude_sum,
        HISTORY_DAYS
    )

    magnitude_4_plus_30d_all = rolling_previous_days(
        daily_magnitude_4_plus,
        HISTORY_DAYS
    )

    depth_sum_30d_all = rolling_previous_days(
        daily_depth_sum,
        HISTORY_DAYS
    )

    valid_depth_count_30d_all = rolling_previous_days(
        daily_valid_depth_count,
        HISTORY_DAYS
    )

    # Keep only prediction days with a complete future window.
    events_30d = events_30d_all[:, :feature_days]
    magnitude_sum_30d = magnitude_sum_30d_all[:, :feature_days]
    magnitude_4_plus_30d = magnitude_4_plus_30d_all[:, :feature_days]
    depth_sum_30d = depth_sum_30d_all[:, :feature_days]
    valid_depth_count_30d = valid_depth_count_30d_all[:, :feature_days]

    # Average magnitude over previous 30 days.
    average_magnitude_30d = np.divide(
        magnitude_sum_30d,
        events_30d,
        out=np.zeros_like(magnitude_sum_30d),
        where=events_30d > 0
    )

    # Average depth over valid previous 30-day depth records.
    average_depth_30d = np.divide(
        depth_sum_30d,
        valid_depth_count_30d,
        out=np.zeros_like(depth_sum_30d),
        where=valid_depth_count_30d > 0
    )

    print("30-DAY FEATURES CREATED!")

    # --------------------------------------------------------
    # 7. CALCULATE PREVIOUS 30-DAY MAXIMUM MAGNITUDE
    # --------------------------------------------------------

    print("\nCALCULATING MAXIMUM MAGNITUDE...")

    # IMPORTANT:
    # Exclude the final FUTURE_DAYS from the source.
    # This produces exactly feature_days windows.

    max_windows = np.lib.stride_tricks.sliding_window_view(
        daily_max_magnitude[:, :n_days - FUTURE_DAYS],
        window_shape=HISTORY_DAYS,
        axis=1
    )

    max_magnitude_30d = np.max(
        max_windows,
        axis=-1
    ).astype(np.float32)

    del max_windows

    if max_magnitude_30d.shape != (TOTAL_CELLS, feature_days):
        raise ValueError(
            "Maximum magnitude feature shape mismatch: "
            f"{max_magnitude_30d.shape}"
        )

    print("MAXIMUM MAGNITUDE FEATURES CREATED!")

    # --------------------------------------------------------
    # 8. CREATE FUTURE 7-DAY TARGET
    # --------------------------------------------------------

    print("\nCREATING FUTURE 7-DAY TARGET...")

    future_cumulative = np.cumsum(
        daily_magnitude_5_plus,
        axis=1,
        dtype=np.int32
    )

    future_cumulative = np.concatenate(
        [
            np.zeros(
                (TOTAL_CELLS, 1),
                dtype=np.int32
            ),
            future_cumulative
        ],
        axis=1
    )

    future_counts = (
        future_cumulative[:, FUTURE_DAYS:]
        - future_cumulative[:, :-FUTURE_DAYS]
    )

    # Select prediction days starting after 30 historical days.
    future_counts = future_counts[
        :,
        HISTORY_DAYS:HISTORY_DAYS + feature_days
    ]

    target = (future_counts > 0).astype(np.int8)

    print("FUTURE TARGET CREATED!")

    # --------------------------------------------------------
    # 9. VALIDATE FEATURE SHAPES
    # --------------------------------------------------------

    print("\nVALIDATING FEATURE SHAPES...")

    feature_arrays = {
        "events_30d": events_30d,
        "average_magnitude_30d": average_magnitude_30d,
        "max_magnitude_30d": max_magnitude_30d,
        "average_depth_30d": average_depth_30d,
        "magnitude_4_plus_30d": magnitude_4_plus_30d,
        "target": target
    }

    expected_shape = (TOTAL_CELLS, feature_days)

    for name, array in feature_arrays.items():

        print(name, ":", array.shape)

        if array.shape != expected_shape:
            raise ValueError(
                f"Incorrect shape for {name}: {array.shape}"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"Non-finite values found in {name}"
            )

    # --------------------------------------------------------
    # 10. CREATE FINAL DATAFRAME
    # --------------------------------------------------------

    print("\nCREATING FINAL MACHINE LEARNING DATASET...")

    valid_dates = dates[
        HISTORY_DAYS:HISTORY_DAYS + feature_days
    ]

    result = pd.DataFrame({
        "cell_id": np.repeat(
            np.arange(TOTAL_CELLS, dtype=np.int32),
            feature_days
        ),

        "date": np.tile(
            valid_dates.to_numpy(),
            TOTAL_CELLS
        ),

        "events_30d": events_30d.reshape(-1),

        "average_magnitude_30d": average_magnitude_30d.reshape(-1),

        "max_magnitude_30d": max_magnitude_30d.reshape(-1),

        "average_depth_30d": average_depth_30d.reshape(-1),

        "magnitude_4_plus_30d": magnitude_4_plus_30d.reshape(-1),

        "target": target.reshape(-1)
    })

    # --------------------------------------------------------
    # 11. FINAL VALIDATION
    # --------------------------------------------------------

    print("\nFINAL DATASET VALIDATION...")

    result.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    result.fillna(
        {
            "events_30d": 0,
            "average_magnitude_30d": 0,
            "max_magnitude_30d": 0,
            "average_depth_30d": 0,
            "magnitude_4_plus_30d": 0,
            "target": 0
        },
        inplace=True
    )

    result["cell_id"] = result["cell_id"].astype(np.int32)
    result["target"] = result["target"].astype(np.int8)

    if len(result) != expected_samples:
        raise ValueError(
            f"Sample count mismatch: expected {expected_samples}, "
            f"got {len(result)}"
        )

    if not result["target"].isin([0, 1]).all():
        raise ValueError("Target contains values other than 0 and 1.")

    # --------------------------------------------------------
    # 12. SAVE DATASET
    # --------------------------------------------------------

    print("\nSAVING FIVE-YEAR FEATURE DATASET...")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # 13. DISPLAY SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("FIVE-YEAR FEATURE ENGINEERING COMPLETED")
    print("=" * 50)

    print("\nDATASET SHAPE:", result.shape)

    print("\nDATE RANGE:")
    print("START:", result["date"].min())
    print("END:", result["date"].max())

    print("\nTOTAL GEOGRAPHICAL CELLS:", TOTAL_CELLS)
    print("ACTIVE CELLS IN SOURCE DATA:", "See input records")

    print("\nTARGET DISTRIBUTION:")
    print(result["target"].value_counts())

    print("\nTARGET PERCENTAGE:")
    print(
        (result["target"].value_counts(normalize=True) * 100)
        .round(4)
    )

    print("\nMISSING VALUES:")
    print(result.isnull().sum())

    print("\nFEATURE SUMMARY:")
    print(result.describe())

    print("\nSAVED FILE:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
