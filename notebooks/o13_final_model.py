
import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "Placement_Data_Full_Class.csv")

# Prepare features and target
df = df.drop(columns=["sl_no", "salary"])

X = df.drop(columns=["status"])
y = df["status"].map({"Not Placed": 0, "Placed": 1})

# Identify feature types
numerical_features = X.select_dtypes(include=["number"]).columns
categorical_features = X.select_dtypes(include=["object", "str"]).columns

# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Build final Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

# Train on complete dataset
model.fit(X, y)

# Save model
model_path = BASE_DIR / "models" / "placement_model_rf.pkl"
model_path.parent.mkdir(exist_ok=True)

joblib.dump(model, model_path)

print("FINAL MODEL TRAINED SUCCESSFULLY!")
print("Model: Random Forest")
print("Training records:", len(X))
print("Features:", X.shape[1])
print("Saved at:", model_path)
