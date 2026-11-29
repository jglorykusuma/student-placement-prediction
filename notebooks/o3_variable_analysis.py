
# VARIABLE TYPE ANALYSIS

import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    PROJECT_DIR / "data" / "Placement_Data_Full_Class.csv"
)

# Identify numerical variables
numerical_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

# Identify categorical variables
categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\n========== NUMERICAL VARIABLES ==========")

for column in numerical_columns:
    print(column)

print("\n========== CATEGORICAL VARIABLES ==========")

for column in categorical_columns:
    print(column)

# Analyze categorical values
print("\n========== CATEGORY DISTRIBUTION ==========")

for column in categorical_columns:
    print("\nColumn:", column)
    print(df[column].value_counts(dropna=False))
