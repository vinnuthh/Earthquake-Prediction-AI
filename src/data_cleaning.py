
import pandas as pd
from pathlib import Path

# Find project directory
project_folder = Path(__file__).resolve().parent.parent

# Load raw dataset
input_file = project_folder / "dataset" / "earthquake_data.csv"

df = pd.read_csv(input_file)

# Store original record count
original_count = len(df)

print("RAW DATA SHAPE:", df.shape)

# 1. Convert columns into correct data types
df["time"] = pd.to_datetime(
    df["time"], errors="coerce", utc=True
)

numeric_columns = [
    "latitude", "longitude", "depth", "magnitude"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# 2. Remove exact duplicate records
df = df.drop_duplicates()

# 3. Remove records missing essential information
df = df.dropna(
    subset=[
        "time", "latitude", "longitude",
        "depth", "magnitude"
    ]
)

# 4. Validate geographic coordinates
df = df[
    df["latitude"].between(-90, 90) &
    df["longitude"].between(-180, 180)
]

# 5. Check magnitude values
df = df[df["magnitude"].between(-2, 10)]

# 6. Check negative depth values
negative_depth_count = (df["depth"] < 0).sum()

print(
    "Negative depth records to investigate:",
    negative_depth_count
)

# 7. Handle missing place descriptions
df["place"] = df["place"].fillna("Unknown")

# 8. Sort records by time
df = df.sort_values("time")

# 9. Save cleaned dataset
output_file = (
    project_folder / "dataset" / "cleaned_earthquake_data.csv"
)

df.to_csv(output_file, index=False)

print("\nDATA CLEANING COMPLETED!")
print("Original records:", original_count)
print("Cleaned records:", len(df))

print("Remaining missing values:")
print(df.isnull().sum())

print("\nCleaned dataset saved at:", output_file)
