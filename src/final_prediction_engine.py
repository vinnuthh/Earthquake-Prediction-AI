
"""
FINAL EARTHQUAKE AI ACTIVITY SCREENING ENGINE

Purpose:
- Fetch recent M2.5+ earthquake observations from USGS.
- Calculate 30-day historical features for all 2,592 global grid cells.
- Score each cell using the five-year Random Forest model.
- Rank cells by relative model score.
- Export CSV and JSON results.

Important:
The model score is an experimental relative screening score.
It is NOT a calibrated earthquake probability or an earthquake warning.
"""

from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import requests

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models" / "random_forest_model_5years.pkl"

OUTPUT_DIR = ROOT / "reports" / "live_prediction"

OUTPUT_CSV = OUTPUT_DIR / "current_global_activity_scores.csv"
OUTPUT_JSON = OUTPUT_DIR / "current_prediction_metadata.json"
OUTPUT_EVENTS = OUTPUT_DIR / "latest_usgs_events.csv"

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

GRID_SIZE = 5
LAT_BINS = 36
LON_BINS = 72
TOTAL_CELLS = LAT_BINS * LON_BINS

HISTORY_DAYS = 30
MIN_MAGNITUDE = 2.5

REQUEST_TIMEOUT = 60

# Exact feature names used by the five-year model.
EXPECTED_FEATURES = [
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

# ============================================================
# LOGGING
# ============================================================

def log(message):
    print(f"[FINAL ENGINE] {message}")

# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    log("Loading five-year Random Forest model...")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_FILE}"
        )

    package = joblib.load(MODEL_FILE)

    if isinstance(package, dict):

        if "model" not in package:
            raise ValueError(
                "Model package does not contain a 'model' entry."
            )

        model = package["model"]

        features = package.get(
            "features",
            EXPECTED_FEATURES
        )

    else:

        model = package
        features = EXPECTED_FEATURES

    features = list(features)

    if features != EXPECTED_FEATURES:

        raise ValueError(
            "Model feature order does not match the expected "
            "nine-feature training configuration.\n"
            f"Loaded: {features}\n"
            f"Expected: {EXPECTED_FEATURES}"
        )

    if not hasattr(model, "predict_proba"):

        raise ValueError(
            "The loaded model does not support predict_proba()."
        )

    log("Model loaded successfully.")

    return model, features

# ============================================================
# FETCH LIVE USGS EARTHQUAKES
# ============================================================

def fetch_recent_earthquakes():

    log("Connecting to USGS earthquake database...")

    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=HISTORY_DAYS)

    params = {
        "format": "geojson",
        "starttime": start_time.strftime(
            "%Y-%m-%dT%H:%M:%S"
        ),
        "endtime": end_time.strftime(
            "%Y-%m-%dT%H:%M:%S"
        ),
        "minmagnitude": MIN_MAGNITUDE,
        "orderby": "time-asc",
        "limit": 20000,
    }

    headers = {
        "User-Agent": "EarthquakePredictionAI/1.0"
    }

    try:

        response = requests.get(
            USGS_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        data = response.json()

    except requests.RequestException as error:

        raise RuntimeError(
            f"Could not retrieve earthquake data from USGS: {error}"
        )

    features = data.get("features", [])

    records = []

    for event in features:

        properties = event.get("properties", {})
        geometry = event.get("geometry")

        if not geometry:
            continue

        coordinates = geometry.get("coordinates", [])

        if len(coordinates) < 3:
            continue

        longitude = coordinates[0]
        latitude = coordinates[1]
        depth = coordinates[2]

        magnitude = properties.get("mag")
        timestamp = properties.get("time")
        place = properties.get("place")

        if magnitude is None or timestamp is None:
            continue

        if not np.isfinite(latitude) or not np.isfinite(longitude):
            continue

        if not -90 <= latitude <= 90:
            continue

        if not -180 <= longitude <= 180:
            continue

        event_time = pd.to_datetime(
            timestamp,
            unit="ms",
            utc=True
        )

        records.append({
            "time": event_time,
            "latitude": float(latitude),
            "longitude": float(longitude),
            "depth": (
                float(depth)
                if depth is not None and np.isfinite(depth)
                else np.nan
            ),
            "magnitude": float(magnitude),
            "place": (
                str(place)
                if place
                else "Unknown location"
            ),
        })

    columns = [
        "time",
        "latitude",
        "longitude",
        "depth",
        "magnitude",
        "place",
    ]

    earthquakes = pd.DataFrame(
        records,
        columns=columns
    )

    if earthquakes.empty:

        log("USGS returned no qualifying earthquakes.")

    else:

        earthquakes = earthquakes.sort_values(
            "time"
        ).reset_index(drop=True)

        log(
            f"Retrieved {len(earthquakes):,} earthquakes."
        )

        log(
            f"Magnitude range: "
            f"{earthquakes['magnitude'].min():.1f} to "
            f"{earthquakes['magnitude'].max():.1f}"
        )

    return earthquakes, start_time, end_time

# ============================================================
# CREATE GLOBAL GRID
# ============================================================

def create_global_grid():

    log("Creating all global 5-degree grid cells...")

    cells = []

    for lat_bin in range(LAT_BINS):

        for lon_bin in range(LON_BINS):

            latitude = (
                -90 + lat_bin * GRID_SIZE + GRID_SIZE / 2
            )

            longitude = (
                -180 + lon_bin * GRID_SIZE + GRID_SIZE / 2
            )

            cell_id = lat_bin * LON_BINS + lon_bin

            cells.append({
                "cell_id": cell_id,
                "lat_bin": lat_bin,
                "lon_bin": lon_bin,
                "latitude": latitude,
                "longitude": longitude,
            })

    grid = pd.DataFrame(cells)

    if len(grid) != TOTAL_CELLS:
        raise RuntimeError("Global grid cell count is incorrect.")

    return grid

# ============================================================
# ASSIGN EARTHQUAKES TO GRID CELLS
# ============================================================

def assign_grid_cells(earthquakes):

    earthquakes = earthquakes.copy()

    if earthquakes.empty:

        earthquakes["lat_bin"] = pd.Series(dtype="int64")
        earthquakes["lon_bin"] = pd.Series(dtype="int64")
        earthquakes["cell_id"] = pd.Series(dtype="int64")

        return earthquakes

    earthquakes["lat_bin"] = np.floor(
        (earthquakes["latitude"] + 90) / GRID_SIZE
    ).astype(int)

    earthquakes["lon_bin"] = np.floor(
        (earthquakes["longitude"] + 180) / GRID_SIZE
    ).astype(int)

    # Protect boundary values such as latitude 90 and longitude 180.
    earthquakes["lat_bin"] = earthquakes["lat_bin"].clip(
        0, LAT_BINS - 1
    )

    earthquakes["lon_bin"] = earthquakes["lon_bin"].clip(
        0, LON_BINS - 1
    )

    earthquakes["cell_id"] = (
        earthquakes["lat_bin"] * LON_BINS
        + earthquakes["lon_bin"]
    )

    return earthquakes

# ============================================================
# CALCULATE 30-DAY FEATURES
# ============================================================

def calculate_features(grid, earthquakes):

    log("Calculating 30-day seismic features...")

    grid = grid.copy()

    if earthquakes.empty:

        grouped = pd.DataFrame(
            columns=[
                "cell_id",
                "events_30d",
                "average_magnitude_30d",
                "max_magnitude_30d",
                "average_depth_30d",
                "magnitude_4_plus_30d",
                "place",
            ]
        )

    else:

        earthquakes = assign_grid_cells(earthquakes)

        grouped = earthquakes.groupby(
            "cell_id"
        ).agg(
            events_30d=("magnitude", "count"),
            average_magnitude_30d=("magnitude", "mean"),
            max_magnitude_30d=("magnitude", "max"),
            average_depth_30d=("depth", "mean"),
            magnitude_4_plus_30d=(
                "magnitude",
                lambda values: int((values >= 4.0).sum())
            ),
            place=(
                "place",
                lambda values: (
                    values.mode().iloc[0]
                    if not values.mode().empty
                    else "Unknown location"
                )
            ),
        ).reset_index()

    grid = grid.merge(
        grouped,
        on="cell_id",
        how="left"
    )

    numeric_features = [
        "events_30d",
        "average_magnitude_30d",
        "max_magnitude_30d",
        "average_depth_30d",
        "magnitude_4_plus_30d",
    ]

    for column in numeric_features:

        grid[column] = pd.to_numeric(
            grid[column],
            errors="coerce"
        ).fillna(0)

    grid["events_30d"] = grid["events_30d"].astype(int)

    grid["magnitude_4_plus_30d"] = (
        grid["magnitude_4_plus_30d"].astype(int)
    )

    grid["place"] = grid["place"].fillna(
        "No recent named location"
    )

    # Geographic encoding used during model training.
    latitude_radians = np.radians(grid["latitude"])
    longitude_radians = np.radians(grid["longitude"])

    grid["latitude_sin"] = np.sin(latitude_radians)
    grid["latitude_cos"] = np.cos(latitude_radians)

    grid["longitude_sin"] = np.sin(longitude_radians)
    grid["longitude_cos"] = np.cos(longitude_radians)

    log("Feature calculation completed.")

    return grid

# ============================================================
# SCORE ALL GLOBAL GRID CELLS
# ============================================================

def score_grid_cells(model, features, grid):

    log("Running AI screening across the entire globe...")

    X = grid[features].copy()

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    if 1 not in classes:

        raise ValueError(
            "The trained model does not contain positive class 1."
        )

    positive_class_index = classes.index(1)

    scores = probabilities[:, positive_class_index]

    grid = grid.copy()

    grid["relative_model_score"] = scores

    # Percentile is a ranking aid, not a probability.
    grid["score_percentile"] = (
        grid["relative_model_score"].rank(
            method="average",
            pct=True
        ) * 100
    )

    grid = grid.sort_values(
        "relative_model_score",
        ascending=False
    ).reset_index(drop=True)

    grid["rank"] = np.arange(1, len(grid) + 1)

    grid["score_percentile"] = (
        grid["score_percentile"].round(2)
    )

    grid["relative_model_score"] = (
        grid["relative_model_score"].round(6)
    )

    log("Scoring completed.")

    return grid

# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    ranked_grid,
    earthquakes,
    start_time,
    end_time
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ranked_grid.to_csv(
        OUTPUT_CSV,
        index=False
    )

    earthquakes.to_csv(
        OUTPUT_EVENTS,
        index=False
    )

    top_20 = ranked_grid.head(20)

    metadata = {
        "project": "Earthquake Prediction AI",
        "engine": "Final Global Activity Screening Engine",
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "data_source": "USGS Earthquake Catalog",

        "history_start_utc": start_time.isoformat(),
        "history_end_utc": end_time.isoformat(),

        "minimum_magnitude": MIN_MAGNITUDE,
        "history_days": HISTORY_DAYS,

        "grid_size_degrees": GRID_SIZE,
        "total_global_cells": TOTAL_CELLS,

        "earthquake_observations": int(
            len(earthquakes)
        ),

        "model": MODEL_FILE.name,

        "output_type": (
            "Relative experimental seismic activity screening score"
        ),

        "scientific_warning": (
            "Scores are not calibrated earthquake probabilities, "
            "not deterministic forecasts, and must not be used "
            "as public earthquake warnings."
        ),

        "top_20_cells": top_20[
            [
                "rank",
                "cell_id",
                "latitude",
                "longitude",
                "place",
                "events_30d",
                "relative_model_score",
                "score_percentile",
            ]
        ].to_dict(orient="records"),
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=str
        )

    log("Results saved successfully.")

    print("\nOUTPUT FILES")
    print("=" * 65)
    print(OUTPUT_CSV)
    print(OUTPUT_EVENTS)
    print(OUTPUT_JSON)

# ============================================================
# DISPLAY TOP RESULTS
# ============================================================

def display_results(ranked_grid):

    print("\n")
    print("=" * 90)
    print("EARTHQUAKE AI - TOP GLOBAL ACTIVITY SCREENING AREAS")
    print("=" * 90)

    display_columns = [
        "rank",
        "cell_id",
        "latitude",
        "longitude",
        "place",
        "events_30d",
        "relative_model_score",
        "score_percentile",
    ]

    print(
        ranked_grid.head(20)[
            display_columns
        ].to_string(index=False)
    )

    print("\n")
    print("=" * 90)

    print(
        "NOTE: Relative model scores are for experimental ranking only."
    )

    print(
        "They are NOT calibrated earthquake probabilities or warnings."
    )

    print("=" * 90)

# ============================================================
# MAIN
# ============================================================

def main():

    start_clock = time.time()

    print("\n")
    print("=" * 75)
    print("EARTHQUAKE PREDICTION AI")
    print("FINAL GLOBAL ACTIVITY SCREENING ENGINE")
    print("=" * 75)

    try:

        model, features = load_model()

        earthquakes, start_time, end_time = (
            fetch_recent_earthquakes()
        )

        grid = create_global_grid()

        grid = calculate_features(
            grid,
            earthquakes
        )

        ranked_grid = score_grid_cells(
            model,
            features,
            grid
        )

        save_results(
            ranked_grid,
            earthquakes,
            start_time,
            end_time
        )

        display_results(ranked_grid)

        elapsed = time.time() - start_clock

        print(
            f"\nTotal execution time: {elapsed:.2f} seconds"
        )

        print("\nFINAL ENGINE COMPLETED SUCCESSFULLY.")

    except Exception as error:

        print("\nENGINE FAILED.")
        print(f"Error: {error}")

        raise

if __name__ == "__main__":
    main()