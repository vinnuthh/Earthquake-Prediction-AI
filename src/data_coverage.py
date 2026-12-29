
import pandas as pd
from pathlib import Path

project = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    project / "dataset" / "cleaned_earthquake_data.csv",
    parse_dates=["time"]
)

print("EARLIEST RECORD:", df["time"].min())
print("LATEST RECORD:", df["time"].max())

print("\nMONTHLY RECORD COUNTS:")

monthly = (
    df.set_index("time")
      .resample("ME")
      .size()
)

print(monthly)

print("\nTOTAL RECORDS:", len(df))
print("COVERAGE CHECK COMPLETED!")
