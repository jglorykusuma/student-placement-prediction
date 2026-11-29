
# UNIVERSITY STUDENT PLACEMENT AND SALARY EXPLORER
# PHASE 1: DATASET EXPLORATION

# STEP 1: Import libraries
import pandas as pd
import numpy as np

# STEP 2: Load dataset
#df = pd.read_csv("data/Placement_Data_Full_Class.csv")
from pathlib import Path

# Get the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate the dataset
DATA_PATH = PROJECT_DIR / "data" / "Placement_Data_Full_Class.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# STEP 3: Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# STEP 4: Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# STEP 5: Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# STEP 6: Data types
print("\nDATA TYPES")
print(df.dtypes)

# STEP 7: Dataset information
print("\nDATASET INFORMATION")
df.info()

# STEP 8: Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe(include="all"))

# STEP 9: Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# STEP 10: Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())
