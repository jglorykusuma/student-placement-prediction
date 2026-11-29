
# ==========================================
# STEP 9: MACHINE LEARNING MODEL TRAINING
# Student Placement Prediction Project
# ==========================================

import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------

project_path = Path(__file__).resolve().parent.parent

data_path = project_path / "data" / "Placement_Data_Full_Class.csv"

df = pd.read_csv(data_path)

print("\n========== MACHINE LEARNING ==========")

print("\nDataset Loaded Successfully!")


# ------------------------------------------
# 2. Prepare Features and Target
# ------------------------------------------

df = df.drop(columns=["sl_no", "salary"])

X = df.drop(columns=["status"])

y = df["status"].map({
    "Not Placed": 0,
    "Placed": 1
})

print("Features:", X.shape)
print("Target:", y.shape)


# ------------------------------------------
# 3. Identify Feature Types
# ------------------------------------------

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()


# ------------------------------------------
# 4. Split Dataset
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# ------------------------------------------
# 5. Create Preprocessing Pipelines
# ------------------------------------------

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
# 6. Define Machine Learning Models
# ------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    )
}


# ------------------------------------------
# 7. Train and Evaluate Models
# ------------------------------------------

results = []

for name, model in models.items():

    print("\n====================================")
    print("MODEL:", name)
    print("====================================")

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Make predictions
    y_pred = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    # Display results
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Not Placed", "Placed"],
        zero_division=0
    ))

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })


# ------------------------------------------
# 8. Compare All Models
# ------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))


# ------------------------------------------
# 9. Save Model Comparison Results
# ------------------------------------------

docs_path = project_path / "docs"

docs_path.mkdir(exist_ok=True)

results_df.to_csv(
    docs_path / "model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")

print("\nFile: docs/model_comparison.csv")


# ------------------------------------------
# 10. Identify Best Model
# ------------------------------------------

best_model = results_df.iloc[0]

print("\n========== BEST MODEL ==========")

print("Model:", best_model["Model"])

print("Accuracy:", round(best_model["Accuracy"], 4))

print("F1 Score:", round(best_model["F1_Score"], 4))


print("\n========== MODEL TRAINING COMPLETED ==========")
