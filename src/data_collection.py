
import os
import time
import requests
import pandas as pd

from datetime import datetime, timedelta, timezone


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

os.makedirs(DATASET_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    DATASET_DIR,
    "earthquake_data_5years.csv"
)

USGS_API = (
    "https://earthquake.usgs.gov/fdsnws/event/1/query"
)

START_DATE = datetime(
    2021, 12, 25, tzinfo=timezone.utc
)

END_DATE = datetime(
    2026, 12, 25, tzinfo=timezone.utc
)

MIN_MAGNITUDE = 2.5

MAX_RECORDS = 20000

REQUEST_DELAY = 1

COLUMNS = [
    "id",
    "time",
    "latitude",
    "longitude",
    "depth",
    "magnitude",
    "place"
]


# ==================================================
# 2. FETCH EARTHQUAKES FROM USGS
# ==================================================

def fetch_earthquakes(start_time, end_time):

    all_records = []

    offset = 1

    while True:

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

            "limit": MAX_RECORDS,

            "offset": offset

        }

        print(
            f"Requesting records from offset {offset}..."
        )

        response = requests.get(
            USGS_API,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        data = response.json()

        features = data.get("features", [])

        if not features:
            break

        for feature in features:

            properties = feature.get(
                "properties", {}
            )

            geometry = feature.get(
                "geometry", {}
            )

            coordinates = geometry.get(
                "coordinates"
            )

            if not coordinates or len(coordinates) < 3:
                continue

            longitude = coordinates[0]
            latitude = coordinates[1]
            depth = coordinates[2]

            magnitude = properties.get("mag")

            event_time = properties.get("time")

            if magnitude is None or event_time is None:
                continue

            record = {

                "id": feature.get("id"),

                "time": pd.to_datetime(
                    event_time,
                    unit="ms",
                    utc=True
                ),

                "latitude": latitude,

                "longitude": longitude,

                "depth": depth,

                "magnitude": magnitude,

                "place": properties.get("place")

            }

            all_records.append(record)

        print(
            f"Retrieved {len(features)} records "
            f"in this request."
        )

        # Continue pagination if the result reached
        # the maximum page size.
        if len(features) < MAX_RECORDS:
            break

        offset += len(features)

        time.sleep(REQUEST_DELAY)

    return all_records


# ==================================================
# 3. GENERATE MONTHLY DATE RANGES
# ==================================================

def generate_month_ranges(start_date, end_date):

    current = start_date

    while current < end_date:

        next_month = (
            current.replace(day=28) + timedelta(days=4)
        ).replace(day=1)

        chunk_end = min(next_month, end_date)

        yield current, chunk_end

        current = chunk_end


# ==================================================
# 4. MAIN DATA COLLECTION
# ==================================================

def main():

    print("\n========================================")
    print("FIVE-YEAR EARTHQUAKE DATA COLLECTION")
    print("========================================")

    print("SOURCE: USGS")
    print("START DATE:", START_DATE)
    print("END DATE:", END_DATE)
    print("MINIMUM MAGNITUDE:", MIN_MAGNITUDE)

    print("\nOUTPUT FILE:")
    print(OUTPUT_FILE)

    print("\nSTARTING DOWNLOAD...\n")

    # Create a fresh output file.
    # The original earthquake_data.csv is untouched.
    if os.path.exists(OUTPUT_FILE):

        os.remove(OUTPUT_FILE)

    session = requests.Session()

    session.headers.update({
        "User-Agent": "EarthquakePredictionAI/1.0"
    })

    all_records = []

    month_number = 0

    try:

        for month_start, month_end in generate_month_ranges(
            START_DATE,
            END_DATE
        ):

            month_number += 1

            print("\n----------------------------------------")

            print(
                f"MONTH {month_number}: "
                f"{month_start.date()} TO {month_end.date()}"
            )

            print("----------------------------------------")

            records = fetch_earthquakes(
                month_start,
                month_end
            )

            print(
                "RECORDS RETRIEVED:",
                len(records)
            )

            all_records.extend(records)

            # Save a checkpoint after every month.
            if all_records:

                checkpoint_df = pd.DataFrame(
                    all_records,
                    columns=COLUMNS
                )

                checkpoint_df = checkpoint_df.drop_duplicates(
                    subset=["id"]
                )

                checkpoint_df.to_csv(
                    OUTPUT_FILE,
                    index=False
                )

            print(
                "TOTAL UNIQUE RECORDS SO FAR:",
                len(all_records)
            )

            time.sleep(REQUEST_DELAY)

    except requests.RequestException as error:

        print("\nUSGS API REQUEST FAILED!")

        print("ERROR:", error)

        print(
            "Any previously saved monthly checkpoint "
            "is preserved."
        )

        return

    finally:

        session.close()

    # ==============================================
    # 5. FINAL DATA CLEANUP
    # ==============================================

    print("\nFINALIZING DATASET...")

    if not all_records:

        print("NO EARTHQUAKE RECORDS WERE RETRIEVED.")

        return

    df = pd.DataFrame(
        all_records,
        columns=COLUMNS
    )

    original_count = len(df)

    df = df.drop_duplicates(
        subset=["id"]
    )

    df = df.dropna(
        subset=[
            "time",
            "latitude",
            "longitude",
            "magnitude"
        ]
    )

    df = df.sort_values(
        "time"
    ).reset_index(drop=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ==============================================
    # 6. DATASET SUMMARY
    # ==============================================

    print("\n========================================")
    print("DATA COLLECTION COMPLETED!")
    print("========================================")

    print("\nTOTAL RECORDS:", len(df))

    print(
        "DUPLICATES REMOVED:",
        original_count - len(df)
    )

    print(
        "EARLIEST EARTHQUAKE:",
        df["time"].min()
    )

    print(
        "LATEST EARTHQUAKE:",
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

    print("\nMONTHLY RECORD COUNTS:")

    monthly_counts = (
        df.groupby(
            df["time"].dt.strftime("%Y-%m")
        )
        .size()
    )

    print(monthly_counts.to_string())

    print("\nDATASET SAVED SUCCESSFULLY!")

    print(OUTPUT_FILE)

    print("\nNEXT STEP: FIVE-YEAR DATA CLEANING")


# ==================================================
# 7. EXECUTION
# ==================================================

if __name__ == "__main__":

    main()
