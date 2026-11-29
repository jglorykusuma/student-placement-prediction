# Student Placement Prediction and Analysis Using Machine Learning

## Project Overview
This project uses Machine Learning to analyze student academic and personal attributes and predict their placement status.

It also provides an interactive dashboard built using Streamlit to explore placement data and make sample predictions.
## Dashboard Screenshots

### 1. Dashboard Overview
![Dashboard Overview](screenshots/dashboard.png)

### 2. Placement Analysis
![Placement Analysis](screenshots/placement_analysis.png)

### 3. Student Placement Prediction
![Placement Prediction](screenshots/prediction.png)
## Objectives
- Analyze student placement data.
- Identify factors associated with placement outcomes.
- Perform data preprocessing and exploratory data analysis.
- Train and compare multiple Machine Learning algorithms.
- Build an interactive placement prediction dashboard.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib, Seaborn and Plotly
- Scikit-learn
- Streamlit

## Machine Learning Algorithms
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)

## Dataset
The project uses a student placement dataset containing academic scores, educational background, work experience and placement status.

- Total records: 215
- Placed students: 148
- Not placed students: 67

## Model Evaluation
Five-fold stratified cross-validation was used to compare the models.

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Logistic Regression | 86.51% | 90.45% |
| Decision Tree | 79.53% | 84.99% |
| Random Forest | 87.44% | 91.41% |
| KNN | 83.26% | 88.50% |

Random Forest was selected as the final model based on its cross-validation performance.

## Project Structure
- `app.py` – Streamlit dashboard
- `data/` – Dataset
- `docs/` – Project documentation and analysis outputs
- `models/` – Saved machine learning models
- `notebooks/` – Project implementation scripts and analysis

## How to Run the Project

1. Clone this repository:
   `git clone https://github.com/jglorykusuma/student-placement-prediction.git`

2. Open the project folder:
   `cd student-placement-prediction`

3. Create and activate a virtual environment:
   `python3 -m venv .venv`
   `source .venv/bin/activate`

4. Install the required libraries:
   `pip install pandas numpy matplotlib seaborn scipy scikit-learn streamlit plotly joblib`

5. Run the dashboard:
   `python -m streamlit run app.py`

## Disclaimer
This project is developed for educational purposes. Predictions are estimates and should not be used as the sole basis for real hiring or placement decisions.
