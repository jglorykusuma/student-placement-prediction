
# ==========================================
# STEP 8: DATA PREPROCESSING
# Student Placement Prediction Project
# ==========================================

import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------

project_path = Path(__file__).resolve().parent.parent

data_path = project_path / "data" / "Placement_Data_Full_Class.csv"

df = pd.read_csv(data_path)

print("\n========== DATA PREPROCESSING ==========")

print("\nDataset Loaded Successfully!")
print("Original Shape:", df.shape)


# ------------------------------------------
# 2. Check Missing Values
# ------------------------------------------

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())


# ------------------------------------------
# 3. Check Duplicate Records
# ------------------------------------------

print("\n========== DUPLICATE RECORDS ==========")

print("Duplicate Rows:", df.duplicated().sum())


# ------------------------------------------
# 4. Remove Unnecessary Columns
# ------------------------------------------

df = df.drop(columns=["sl_no", "salary"])

print("\nRemoved sl_no and salary columns.")

print("Updated Shape:", df.shape)


# ------------------------------------------
# 5. Separate Features and Target
# ------------------------------------------

X = df.drop(columns=["status"])

y = df["status"].map({
    "Not Placed": 0,
    "Placed": 1
})

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


# ------------------------------------------
# 6. Identify Numerical and Categorical Features
# ------------------------------------------

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)


# ------------------------------------------
# 7. Split Dataset
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# ------------------------------------------
# 8. Preprocessing Pipelines
# ------------------------------------------

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ------------------------------------------
# 9. Combine Preprocessing
# ------------------------------------------

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ------------------------------------------
# 10. Fit Training Data and Transform
# ------------------------------------------

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

print("\n========== PROCESSED DATA ==========")

print("Training Data Shape:", X_train_processed.shape)
print("Testing Data Shape:", X_test_processed.shape)


# ------------------------------------------
# 11. Save Processed Data
# ------------------------------------------

docs_path = project_path / "docs"

docs_path.mkdir(exist_ok=True)

train_df = pd.DataFrame(
    X_train_processed.toarray()
    if hasattr(X_train_processed, "toarray")
    else X_train_processed,
    columns=feature_names
)

test_df = pd.DataFrame(
    X_test_processed.toarray()
    if hasattr(X_test_processed, "toarray")
    else X_test_processed,
    columns=feature_names
)

train_df["status"] = y_train.reset_index(drop=True)

test_df["status"] = y_test.reset_index(drop=True)

train_df.to_csv(
    docs_path / "processed_train.csv",
    index=False
)

test_df.to_csv(
    docs_path / "processed_test.csv",
    index=False
)

print("\nProcessed datasets saved successfully!")

print("\n========== PREPROCESSING COMPLETED ==========")
