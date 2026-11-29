
# UNIVERSITY STUDENT PLACEMENT AND SALARY EXPLORER
# PHASE 2: UNIVARIATE ANALYSIS

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Create folder for graphs
OUTPUT_DIR = PROJECT_DIR / "docs" / "screenshots" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(
    PROJECT_DIR / "data" / "Placement_Data_Full_Class.csv"
)

# 1. PLACEMENT STATUS DISTRIBUTION

print("\nPLACEMENT STATUS DISTRIBUTION")
print(df["status"].value_counts())

plt.figure(figsize=(7, 5))
df["status"].value_counts().plot(
    kind="bar",
    title="Figure 1: Student Placement Status Distribution"
)

plt.xlabel("Placement Status")
plt.ylabel("Number of Students")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "figure_01_placement_status.png",
            dpi=300)
plt.show()


# 2. ACADEMIC PERCENTAGE DISTRIBUTIONS

academic_columns = [
    "ssc_p",
    "hsc_p",
    "degree_p",
    "etest_p",
    "mba_p"
]

for column in academic_columns:

    print("\nSTATISTICAL SUMMARY:", column)
    print(df[column].describe())

    plt.figure(figsize=(7, 5))

    plt.hist(
        df[column],
        bins=15,
        edgecolor="black"
    )

    plt.title("Distribution of " + column)
    plt.xlabel("Percentage")
    plt.ylabel("Number of Students")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / ("histogram_" + column + ".png"),
        dpi=300
    )

    plt.show()


# 3. SALARY DISTRIBUTION AMONG PLACED STUDENTS

placed_students = df[df["status"] == "Placed"]

salary_data = placed_students["salary"].dropna()

print("\nSALARY SUMMARY")
print(salary_data.describe())

plt.figure(figsize=(7, 5))

plt.hist(
    salary_data,
    bins=15,
    edgecolor="black"
)

plt.title("Figure: Salary Distribution of Placed Students")
plt.xlabel("Salary")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "salary_distribution.png",
    dpi=300
)

plt.show()


# 4. VERIFY MISSING SALARY VALUES

print("\nSALARY MISSING VALUES BY PLACEMENT STATUS")

print(pd.crosstab(
    df["status"],
    df["salary"].isnull(),
    margins=True
))

print("\nALL UNIVARIATE ANALYSIS COMPLETED!")
