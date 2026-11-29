
# UNIVERSITY STUDENT PLACEMENT AND SALARY EXPLORER
# PHASE 2: BIVARIATE ANALYSIS

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Locate project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Create output folder
OUTPUT_DIR = PROJECT_DIR / "docs" / "screenshots" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(
    PROJECT_DIR / "data" / "Placement_Data_Full_Class.csv"
)

# Numerical variables
academic_columns = [
    "ssc_p",
    "hsc_p",
    "degree_p",
    "etest_p",
    "mba_p"
]

# Compare academic performance by placement status
print("\nACADEMIC PERFORMANCE BY PLACEMENT STATUS")

print(
    df.groupby("status")[academic_columns]
    .agg(["mean", "median"])
    .round(2)
)

# Generate boxplots
for column in academic_columns:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="status",
        y=column,
        hue="status",
        legend=False
    )

    plt.title(
        column + " vs Placement Status"
    )

    plt.xlabel("Placement Status")
    plt.ylabel("Academic Percentage")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / ("boxplot_" + column + ".png"),
        dpi=300
    )

    plt.show()


# Categorical variables vs placement status
categorical_columns = [
    "gender",
    "workex",
    "hsc_s",
    "degree_t",
    "specialisation"
]

print("\nCATEGORICAL ANALYSIS")

for column in categorical_columns:

    print("\n", column)

    print(
        pd.crosstab(
            df[column],
            df["status"],
            normalize="index"
        ).round(3) * 100
    )

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x=column,
        hue="status"
    )

    plt.title(column + " vs Placement Status")
    plt.xlabel(column)
    plt.ylabel("Number of Students")

    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / ("countplot_" + column + ".png"),
        dpi=300
    )

    plt.show()

print("\nBIVARIATE ANALYSIS COMPLETED!")
