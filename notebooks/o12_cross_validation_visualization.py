import pandas as pd
import matplotlib.pyplot as plt
import os

# Load cross-validation results
df = pd.read_csv("../docs/cross_validation_results.csv")

# Display results
print(df)

# Metrics to compare
metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

# Create output folder
os.makedirs("../docs", exist_ok=True)

# Plot comparison
df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("5-Fold Cross-Validation Model Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()

# Save chart
plt.savefig("../docs/cross_validation_comparison.png", dpi=300)

plt.show()

print("Chart saved successfully!")
