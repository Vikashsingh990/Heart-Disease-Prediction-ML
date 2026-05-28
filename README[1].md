# Heart Disease Prediction – End-to-End Data Science Project

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A full end-to-end machine learning pipeline for predicting heart disease risk using a 10,000-patient healthcare dataset. The project covers data exploration, descriptive analysis, feature engineering, model building, evaluation, and live predictions.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Summary](#pipeline-summary)
- [Results](#results)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)

---

## Project Overview

Cardiovascular disease is the leading cause of death worldwide. Early prediction of heart disease risk enables timely clinical intervention. This project builds and evaluates multiple classification models to predict whether a patient is at risk of heart disease, using clinical and lifestyle features.

**Target Variable:** `HeartDisease` (0 = No Disease, 1 = Heart Disease)  
**Dataset Size:** 10,000 rows × 19 features  
**Class Balance:** ~51.7% positive (heart disease)

---

## Dataset

The dataset is synthetically generated to mirror the structure and distributions of the classic **UCI Heart Disease dataset**, extended with lifestyle and metabolic features.

| Feature | Description | Type |
|---|---|---|
| Age | Patient age (years) | Numeric |
| Sex | 0 = Female, 1 = Male | Binary |
| ChestPainType | 0–3 (Typical → Asymptomatic) | Categorical |
| RestingBP | Resting blood pressure (mmHg) | Numeric |
| Cholesterol | Serum cholesterol (mg/dL) | Numeric |
| FastingBS | Fasting blood sugar > 120 mg/dL | Binary |
| RestingECG | ECG results (0=Normal, 1=ST-T, 2=LVH) | Categorical |
| MaxHR | Max heart rate achieved | Numeric |
| ExerciseAngina | Exercise-induced angina (0/1) | Binary |
| Oldpeak | ST depression induced by exercise | Numeric |
| ST_Slope | Slope of peak exercise ST segment | Categorical |
| CA | Number of major vessels (0–4) | Ordinal |
| Thal | Thalassemia type (0–3) | Categorical |
| BMI | Body mass index | Numeric |
| Smoking | Smoker (0/1) | Binary |
| Diabetes | Diabetic (0/1) | Binary |
| BP_Medication | On blood pressure medication (0/1) | Binary |
| FamilyHistory | Family history of heart disease (0/1) | Binary |
| **HeartDisease** | **Target: 0=No, 1=Yes** | **Binary** |

**Missing values:** ~2% introduced in `RestingBP`, `Cholesterol`, `BMI` — handled via median imputation.

---

## Project Structure

```
heart_disease_prediction/
├── data/
│   ├── heart_disease_dataset.csv        # Raw generated dataset
│   ├── heart_disease_cleaned.csv        # After preprocessing
│   └── heart_disease_engineered.csv     # After feature engineering
│
├── scripts/
│   ├── 01_data_exploration.py           # EDA & preprocessing
│   ├── 02_descriptive_analysis.py       # Statistical analysis
│   ├── 03_feature_engineering.py        # Feature creation & encoding
│   ├── 04_model_building.py             # Train 4 models + compare
│   ├── 05_model_evaluation.py           # Deep evaluation + importance
│   └── 06_predictions.py               # Predict on new patient data
│
├── outputs/
│   ├── 01_data_exploration.png
│   ├── 02_descriptive_analysis.png
│   ├── 03_feature_engineering.png
│   ├── 04_model_building.png
│   ├── 05_model_evaluation.png
│   ├── 06_predictions.png
│   ├── predictions_new_patients.csv
│   ├── best_model.pkl
│   └── scaler.pkl
│
└── README.md
```

---

## Pipeline Summary

### 01 – Data Exploration & Preprocessing
- Shape inspection, data types, memory usage
- Missing value analysis and median imputation
- Target variable distribution check
- Cleaned dataset export

### 02 – Descriptive Analysis
- Extended statistics: mean, median, std, skewness, kurtosis, IQR
- Categorical distributions with patient-level breakdowns
- Group-level comparison: heart disease vs no disease
- Correlation analysis with target variable

### 03 – Feature Engineering
19 engineered features added including:
- `BMI_Category` — Underweight / Normal / Overweight / Obese
- `Age_Group` — Bucketed age bands
- `Hypertension` — Binary flag (RestingBP ≥ 140)
- `MetabolicRisk` — Composite score (0–4)
- `LifestyleRisk` — Composite score (0–3)
- `BP_MaxHR_Ratio` — Blood pressure to max heart rate ratio
- One-hot encoding of `ChestPainType`, `ST_Slope`, `RestingECG`

### 04 – Model Building
Four classifiers trained and compared:

| Model | Accuracy | ROC-AUC | CV-AUC |
|---|---|---|---|
| Logistic Regression | ~0.72 | ~0.78 | ~0.78 |
| **Random Forest** | **~0.73** | **~0.80** | **~0.80** |
| SVM | ~0.72 | ~0.79 | ~0.79 |
| KNN | ~0.68 | ~0.74 | ~0.74 |

### 05 – Model Evaluation
- Full metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Average Precision
- Top 15 feature importances (Random Forest)
- Precision-Recall curve
- Learning curve (bias-variance analysis)
- Threshold sensitivity analysis (0.3 → 0.7)
- Prediction probability distribution

### 06 – Predictions
- Simulates 10 new patient records
- Generates probability score and risk tier (Low / Medium / High)
- Outputs `predictions_new_patients.csv`

---

## Results

**Best Model: Random Forest**
- **ROC-AUC: ~0.80**
- **F1-Score: ~0.73**
- Top predictors: `CA`, `Thal`, `ExerciseAngina`, `Oldpeak`, `Age`, `MaxHR`, `MetabolicRisk`

**Key Clinical Findings:**
- Patients with CA ≥ 2 are significantly more likely to have heart disease
- Exercise-induced angina is a strong positive predictor
- Higher MaxHR is protective (negative correlation)
- Metabolic Risk Score is the most predictive engineered feature

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/heart-disease-prediction.git
cd heart-disease-prediction
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### 3. Run the full pipeline
```bash
cd scripts
python 01_data_exploration.py
python 02_descriptive_analysis.py
python 03_feature_engineering.py
python 04_model_building.py
python 05_model_evaluation.py
python 06_predictions.py
```

All outputs (plots, CSVs, model files) are saved to the `outputs/` directory.

---

## Technologies Used

| Library | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical computing |
| `matplotlib` | Visualisations |
| `seaborn` | Statistical plots |
| `scikit-learn` | ML models, metrics, preprocessing |
| `joblib` | Model serialisation |

---

## License

This project is licensed under the MIT License.

---

*Built as a data science portfolio project demonstrating a full end-to-end ML pipeline on healthcare data.*
