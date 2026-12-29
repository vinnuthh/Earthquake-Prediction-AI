
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate project folders
project_folder = Path(__file__).resolve().parent.parent
data_file = project_folder / "dataset" / "cleaned_earthquake_data.csv"

# Create output folder
output_folder = project_folder / "reports"
output_folder.mkdir(exist_ok=True)

# Load cleaned earthquake data
df = pd.read_csv(data_file, parse_dates=["time"])

print("========== EARTHQUAKE EXPLORATORY ANALYSIS ==========")

print("\nTotal earthquake records:", len(df))
print("Average magnitude:", round(df["magnitude"].mean(), 2))
print("Maximum magnitude:", df["magnitude"].max())
print("Average depth:", round(df["depth"].mean(), 2))

# GRAPH 1: Magnitude distribution
plt.figure(figsize=(9, 5))
plt.hist(df["magnitude"], bins=30, edgecolor="black")
plt.title("Earthquake Magnitude Distribution")
plt.xlabel("Magnitude")
plt.ylabel("Number of Earthquakes")
plt.tight_layout()
plt.savefig(output_folder / "magnitude_distribution.png")
plt.close()

print("\nGraph 1 saved: magnitude_distribution.png")

# GRAPH 2: Depth distribution
# Exclude negative depths from this graph for readability.
valid_depths = df[df["depth"] >= 0]["depth"]

plt.figure(figsize=(9, 5))
plt.hist(valid_depths, bins=30, edgecolor="black")
plt.title("Earthquake Depth Distribution")
plt.xlabel("Depth (km)")
plt.ylabel("Number of Earthquakes")
plt.tight_layout()
plt.savefig(output_folder / "depth_distribution.png")
plt.close()

print("Graph 2 saved: depth_distribution.png")

# GRAPH 3: Monthly earthquake frequency
df["month"] = df["time"].dt.to_period("M")

monthly_count = df.groupby("month").size()

plt.figure(figsize=(11, 5))
monthly_count.plot(kind="line", marker="o")
plt.title("Monthly Earthquake Frequency")
plt.xlabel("Month")
plt.ylabel("Number of Earthquakes")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_folder / "monthly_frequency.png")
plt.close()

print("Graph 3 saved: monthly_frequency.png")

# GRAPH 4: Global earthquake distribution
plt.figure(figsize=(12, 6))

scatter = plt.scatter(
    df["longitude"],
    df["latitude"],
    c=df["magnitude"],
    cmap="viridis",
    s=8,
    alpha=0.7
)

plt.colorbar(scatter, label="Magnitude")
plt.title("Global Earthquake Distribution")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.xlim(-180, 180)
plt.ylim(-90, 90)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(output_folder / "global_earthquake_map.png")
plt.close()

print("Graph 4 saved: global_earthquake_map.png")

print("\n========== EDA COMPLETED ==========")
print("All graphs saved in the reports folder.")
