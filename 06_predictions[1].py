"""
=============================================================
  06 – Predictions on New Data
  Heart Disease Prediction Project
=============================================================
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import warnings; warnings.filterwarnings("ignore")

df = pd.read_csv("../data/heart_disease_engineered.csv")
print("=" * 65)
print("  06 – PREDICTIONS ON NEW PATIENT DATA")
print("=" * 65)

drop_cols = ["HeartDisease"] + (["Target_Label"] if "Target_Label" in df.columns else [])
X = df.drop(columns=drop_cols)
y = df["HeartDisease"]
feature_cols = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# ── Simulate 10 new patients ─────────────────────────────────
np.random.seed(7)
new_patients_raw = pd.DataFrame({
    "PatientID":       [f"P{i:03d}" for i in range(1, 11)],
    "Age":             [62, 45, 71, 38, 55, 67, 49, 73, 52, 60],
    "Sex":             [1,  0,  1,  0,  1,  1,  0,  1,  0,  1],
    "RestingBP":       [145,118,160,110,135,155,122,170,128,148],
    "Cholesterol":     [280,195,320,168,245,310,212,350,220,275],
    "MaxHR":           [120,155,105,168,138,110,162,98, 145,125],
    "BMI":             [31.2,24.8,35.1,22.3,28.7,33.4,26.1,37.2,25.5,30.8],
    "ExerciseAngina":  [1,  0,  1,  0,  0,  1,  0,  1,  0,  1],
    "Oldpeak":         [2.5,0.4,3.1,0.1,1.2,2.8,0.6,3.5,0.9,2.1],
    "Smoking":         [1,  0,  1,  0,  1,  1,  0,  1,  0,  1],
    "Diabetes":        [1,  0,  1,  0,  0,  1,  0,  1,  0,  1],
    "FamilyHistory":   [1,  0,  1,  0,  1,  1,  1,  1,  0,  1],
    "CA":              [2,  0,  3,  0,  1,  2,  0,  3,  0,  2],
    "Thal":            [3,  2,  3,  2,  2,  3,  2,  3,  2,  3],
})
ids = new_patients_raw.pop("PatientID")

# Compute engineered features
new_patients_raw["FastingBS"]       = (new_patients_raw["Cholesterol"]>240).astype(int)
new_patients_raw["RestingECG"]      = np.random.choice([0,1,2], 10, p=[0.5,0.48,0.02])
new_patients_raw["ST_Slope"]        = np.random.choice([0,1,2], 10, p=[0.22,0.47,0.31])
new_patients_raw["ChestPainType"]   = np.random.choice([0,1,2,3],10, p=[0.47,0.28,0.17,0.08])
new_patients_raw["BP_Medication"]   = [1,0,1,0,0,1,0,1,0,1]
new_patients_raw["BMI_Category"]    = new_patients_raw["BMI"].apply(
    lambda b: 0 if b<18.5 else (1 if b<25 else (2 if b<30 else 3)))
new_patients_raw["Age_Group"]       = pd.cut(new_patients_raw["Age"],
    bins=[0,40,50,60,70,100], labels=[0,1,2,3,4]).astype(int)
new_patients_raw["Hypertension"]    = (new_patients_raw["RestingBP"]>=140).astype(int)
new_patients_raw["HighCholesterol"] = (new_patients_raw["Cholesterol"]>=240).astype(int)
new_patients_raw["BP_MaxHR_Ratio"]  = (new_patients_raw["RestingBP"]/new_patients_raw["MaxHR"]).round(3)
new_patients_raw["MetabolicRisk"]   = (new_patients_raw["Hypertension"] +
    new_patients_raw["HighCholesterol"] + new_patients_raw["Diabetes"] +
    new_patients_raw["BMI_Category"].apply(lambda x: 1 if x>=2 else 0))
new_patients_raw["LifestyleRisk"]   = (new_patients_raw["Smoking"] +
    new_patients_raw["BP_Medication"] + new_patients_raw["FamilyHistory"])
new_patients_raw["Chol_Age_Ratio"]  = (new_patients_raw["Cholesterol"]/new_patients_raw["Age"]).round(2)
new_patients_raw["ExerciseTolerance"]=(((new_patients_raw["MaxHR"]>140) &
    (new_patients_raw["ExerciseAngina"]==0)).astype(int))

# One-hot encode to match training features
new_enc = pd.get_dummies(new_patients_raw,
                         columns=["ChestPainType","ST_Slope","RestingECG"],
                         drop_first=False)
# Align columns
for col in feature_cols:
    if col not in new_enc.columns:
        new_enc[col] = 0
new_enc = new_enc[feature_cols]

# ── Predict ──────────────────────────────────────────────────
probs   = rf.predict_proba(new_enc)[:,1]
preds   = rf.predict(new_enc)
risk    = pd.cut(probs, bins=[0,0.3,0.6,1.0],
                 labels=["Low Risk","Medium Risk","High Risk"])

results = pd.DataFrame({
    "PatientID":       ids.values,
    "Age":             new_patients_raw["Age"].values,
    "Sex":             new_patients_raw["Sex"].map({0:"F",1:"M"}).values,
    "BMI":             new_patients_raw["BMI"].values,
    "Cholesterol":     new_patients_raw["Cholesterol"].values,
    "Prediction":      ["Heart Disease" if p else "No Disease" for p in preds],
    "Probability(%)":  (probs * 100).round(1),
    "Risk_Level":      risk,
})

print("\n  Predictions for 10 New Patients:\n")
print(results.to_string(index=False))

results.to_csv("../outputs/predictions_new_patients.csv", index=False)
print("\n  Predictions saved -> ../outputs/predictions_new_patients.csv")

# ── Risk distribution ────────────────────────────────────────
risk_vc = risk.value_counts()
print(f"\n  Risk Level Distribution:")
for level, cnt in risk_vc.items():
    print(f"    {level:<15}: {cnt} patients")

# ── Visualisations ───────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
fig.suptitle("Predictions – 10 New Patient Cases", fontsize=14, fontweight="bold")

# 1 – Probability bar chart per patient
ax = axes[0]
bar_colors = ["#C44E52" if p else "#4C72B0" for p in preds]
bars = ax.bar(results["PatientID"], results["Probability(%)"],
              color=bar_colors, edgecolor="white")
ax.axhline(50, color="black", linestyle="--", lw=1.2, label="Threshold 50%")
ax.set_title("Heart Disease Probability\nper Patient")
ax.set_ylabel("P(Heart Disease) %")
ax.set_ylim(0, 105)
ax.tick_params(axis="x", rotation=35)
ax.legend(fontsize=8)
for bar, v in zip(bars, results["Probability(%)"].values):
    ax.text(bar.get_x()+bar.get_width()/2, v+1.5,
            f"{v:.0f}%", ha="center", fontsize=7.5)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#C44E52",label="Heart Disease"),
                   Patch(color="#4C72B0",label="No Disease")], fontsize=8)

# 2 – Risk level pie
ax = axes[1]
risk_counts = [risk_vc.get("Low Risk",0),
               risk_vc.get("Medium Risk",0),
               risk_vc.get("High Risk",0)]
ax.pie(risk_counts, labels=["Low Risk","Medium Risk","High Risk"],
       colors=["#55A868","#DD8452","#C44E52"],
       autopct="%1.0f%%", startangle=90,
       wedgeprops={"width":0.55}, textprops={"fontsize":10})
ax.set_title("Risk Level Distribution\n(10 New Patients)")

# 3 – BMI vs Cholesterol coloured by prediction
ax = axes[2]
for i, row in results.iterrows():
    c = "#C44E52" if row["Prediction"]=="Heart Disease" else "#4C72B0"
    ax.scatter(row["BMI"], row["Cholesterol"], s=180, c=c,
               edgecolors="white", linewidths=1.2, zorder=5)
    ax.annotate(row["PatientID"], (row["BMI"], row["Cholesterol"]),
                textcoords="offset points", xytext=(5,4), fontsize=7.5)
ax.set_title("BMI vs Cholesterol\nColoured by Prediction")
ax.set_xlabel("BMI"); ax.set_ylabel("Cholesterol (mg/dL)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#C44E52",label="Heart Disease"),
                   Patch(color="#4C72B0",label="No Disease")], fontsize=8)

plt.tight_layout()
plt.savefig("../outputs/06_predictions.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved -> ../outputs/06_predictions.png")
print("\n  PREDICTIONS COMPLETE")
