

# UNIVERSITY STUDENT PLACEMENT AND SALARY EXPLORER
# PHASE 1: DATA DICTIONARY

import pandas as pd
from pathlib import Path

# Locate project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(
    PROJECT_DIR / "data" / "Placement_Data_Full_Class.csv"
)

# Create data dictionary
data_dictionary = pd.DataFrame({
    "Column_Name": df.columns,
    "Data_Type": df.dtypes.astype(str).values,
    "Missing_Values": df.isnull().sum().values,
    "Unique_Values": df.nunique().values
})

# Display data dictionary
print("\n========== DATA DICTIONARY ==========")
print(data_dictionary.to_string(index=False))

# Save data dictionary
data_dictionary.to_csv(
    PROJECT_DIR / "data" / "data_dictionary.csv",
    index=False
)

print("\nData dictionary saved successfully!")
