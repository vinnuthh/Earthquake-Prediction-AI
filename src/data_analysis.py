
import pandas as pd
from pathlib import Path

# Locate our dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "dataset" / "earthquake_data.csv"

# Load dataset
df = pd.read_csv(file_path)

print("\n========== EARTHQUAKE DATA ANALYSIS ==========")

# 1. Display first 5 records
print("\nFirst 5 Earthquake Records:")
print(df.head())

# 2. Dataset size
print("\nDataset Shape:")
print(df.shape)

# 3. Column information
print("\nColumn Information:")
print(df.info())

# 4. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 6. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

print("\n========== ANALYSIS COMPLETED ==========")
