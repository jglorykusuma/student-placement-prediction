
import pandas as pd
import joblib
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load saved model
model = joblib.load(BASE_DIR / "models" / "placement_model_rf.pkl")

# Sample new student data
student = pd.DataFrame([{
    "gender": "M",
    "ssc_p": 80.0,
    "ssc_b": "Central",
    "hsc_p": 75.0,
    "hsc_b": "Central",
    "hsc_s": "Science",
    "degree_p": 78.0,
    "degree_t": "Sci&Tech",
    "workex": "Yes",
    "etest_p": 85.0,
    "specialisation": "Mkt&Fin",
    "mba_p": 75.0
}])

# Predict placement
prediction = model.predict(student)[0]

# Calculate placement probability
probability = model.predict_proba(student)[0][1] * 100

print("\nSTUDENT PLACEMENT PREDICTION")
print("----------------------------")

if prediction == 1:
    print("Prediction: Placed")
else:
    print("Prediction: Not Placed")

print(f"Estimated placement probability: {probability:.2f}%")
