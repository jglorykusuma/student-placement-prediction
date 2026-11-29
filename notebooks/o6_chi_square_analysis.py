
# UNIVERSITY STUDENT PLACEMENT AND SALARY EXPLORER
# PHASE 3: CHI-SQUARE TESTING

import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(
    PROJECT_DIR / "data" / "Placement_Data_Full_Class.csv"
)

# Categorical variables
categorical_columns = [
    "gender",
    "workex",
    "hsc_s",
    "degree_t",
    "specialisation",
    "ssc_b",
    "hsc_b"
]

alpha = 0.05

print("\n========== CHI-SQUARE TEST RESULTS ==========")

results = []

for column in categorical_columns:

    # Create contingency table
    table = pd.crosstab(
        df[column],
        df["status"]
    )

    # Perform Chi-Square test
    chi2, p_value, dof, expected = chi2_contingency(table)

    # Calculate Cramer's V
    n = table.to_numpy().sum()
    minimum_dimension = min(table.shape) - 1

    cramers_v = np.sqrt(
        chi2 / (n * minimum_dimension)
    ) if minimum_dimension > 0 else np.nan

    # Print results
    print("\nVariable:", column)
    print("\nContingency Table:")
    print(table)

    print("Chi-Square Statistic:", round(chi2, 4))
    print("Degrees of Freedom:", dof)
    print("P-value:", round(p_value, 6))
    print("Cramer's V:", round(cramers_v, 4))

    if p_value < alpha:
        print("Conclusion: Significant association with placement")
    else:
        print("Conclusion: No statistically significant association")

    if (expected < 5).any():
        print("Warning: Some expected frequencies are below 5.")

    results.append({
        "Variable": column,
        "Chi_Square": chi2,
        "Degrees_of_Freedom": dof,
        "P_Value": p_value,
        "Cramers_V": cramers_v
    })

# Save results
results_df = pd.DataFrame(results)

output_path = PROJECT_DIR / "docs" / "chi_square_results.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(output_path, index=False)

print("\n========== FINAL SUMMARY ==========")
print(results_df.round(4).to_string(index=False))

print("\nChi-Square analysis completed!")
