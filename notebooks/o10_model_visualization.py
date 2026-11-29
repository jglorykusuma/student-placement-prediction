
# ==========================================
# STEP 10: MODEL VISUALIZATION
# Student Placement Prediction Project
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------

project_path = Path(__file__).resolve().parent.parent

data_path = project_path / "data" / "Placement_Data_Full_Class.csv"

df = pd.read_csv(data_path)

df = df.drop(columns=["sl_no", "salary"])

X = df.drop(columns=["status"])

y = df["status"].map({
    "Not Placed": 0,
    "Placed": 1
})


# ------------------------------------------
# 2. Train Test Split
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ------------------------------------------
# 3. Preprocessing
# ------------------------------------------

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ------------------------------------------
# 4. Train Logistic Regression
# ------------------------------------------

model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL VISUALIZATION ==========")

print("Logistic Regression Accuracy:", round(accuracy, 4))


# ------------------------------------------
# 5. Confusion Matrix Visualization
# ------------------------------------------

plt.figure(figsize=(6, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Not Placed", "Placed"],
    cmap="Blues"
)

plt.title("Logistic Regression Confusion Matrix")

plt.tight_layout()

plt.savefig(
    project_path / "docs" / "confusion_matrix.png"
)

plt.show()


# ------------------------------------------
# 6. Feature Importance
# ------------------------------------------

feature_names = model.named_steps[
    "preprocessing"
].get_feature_names_out()

coefficients = model.named_steps[
    "model"
].coef_[0]

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Importance": abs(coefficients)
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")

print(importance_df.head(15).to_string(index=False))


# ------------------------------------------
# 7. Save Feature Importance
# ------------------------------------------

importance_df.to_csv(
    project_path / "docs" / "feature_importance.csv",
    index=False
)


# ------------------------------------------
# 8. Feature Importance Visualization
# ------------------------------------------

top_features = importance_df.head(15).sort_values(
    by="Coefficient"
)

plt.figure(figsize=(9, 7))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.axvline(0, linestyle="--", linewidth=1)

plt.title("Logistic Regression Feature Coefficients")

plt.xlabel("Coefficient")

plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    project_path / "docs" / "feature_importance.png"
)

plt.show()


# ------------------------------------------
# 9. Save Trained Model
# ------------------------------------------

models_path = project_path / "models"

models_path.mkdir(exist_ok=True)

joblib.dump(
    model,
    models_path / "placement_model.pkl"
)

print("\nTrained model saved successfully!")

print("Location: models/placement_model.pkl")

print("\n========== STEP 10 COMPLETED ==========")
