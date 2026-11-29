
# ==========================================
# STEP 7: FEATURE SELECTION
# Student Placement Prediction Project
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------

project_path = Path(__file__).resolve().parent.parent

data_path = project_path / "data" / "Placement_Data_Full_Class.csv"

df = pd.read_csv(data_path)

print("\n========== FEATURE SELECTION ==========")

print("\nDataset Loaded Successfully!")

print("Dataset Shape:", df.shape)


# ------------------------------------------
# 2. Convert Placement Status into Numbers
# ------------------------------------------

df["status_encoded"] = df["status"].map({
    "Not Placed": 0,
    "Placed": 1
})

print("\nPlacement Status Encoding:")
print("Not Placed = 0")
print("Placed = 1")


# ------------------------------------------
# 3. Select Numerical Features
# ------------------------------------------

numerical_features = [
    "ssc_p",
    "hsc_p",
    "degree_p",
    "etest_p",
    "mba_p"
]

selected_data = df[numerical_features + ["status_encoded"]]


# ------------------------------------------
# 4. Calculate Correlation Matrix
# ------------------------------------------

correlation_matrix = selected_data.corr()

print("\n========== CORRELATION MATRIX ==========")

print(correlation_matrix.round(3))


# ------------------------------------------
# 5. Correlation with Placement
# ------------------------------------------

placement_correlation = (
    correlation_matrix["status_encoded"]
    .drop("status_encoded")
    .sort_values(ascending=False)
)

print("\n========== CORRELATION WITH PLACEMENT ==========")

print(placement_correlation.round(4))


# ------------------------------------------
# 6. Save Correlation Results
# ------------------------------------------

docs_path = project_path / "docs"

docs_path.mkdir(exist_ok=True)

output_path = docs_path / "feature_correlation.csv"

placement_correlation.to_csv(
    output_path,
    header=["Correlation with Placement"]
)

print("\nCorrelation results saved to:")
print(output_path)


# ------------------------------------------
# 7. Visualize Correlation
# ------------------------------------------

plt.figure(figsize=(8, 5))

placement_correlation.sort_values().plot(
    kind="barh"
)

plt.title("Correlation of Numerical Features with Placement")

plt.xlabel("Correlation Coefficient")

plt.ylabel("Features")

plt.grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.show()


# ------------------------------------------
# 8. Final Summary
# ------------------------------------------

print("\n========== FEATURE SELECTION COMPLETED ==========")
