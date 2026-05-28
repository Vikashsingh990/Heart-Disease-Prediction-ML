"""
=============================================================
  03 – Feature Engineering
  Heart Disease Prediction Project
=============================================================
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings; warnings.filterwarnings("ignore")

df = pd.read_csv("../data/heart_disease_cleaned.csv")
print("=" * 65)
print("  03 – FEATURE ENGINEERING")
print("=" * 65)
print(f"\n  Input shape: {df.shape}")

# ── New features ─────────────────────────────────────────────
# 1. BMI category
def bmi_cat(b):
    if b < 18.5: return 0   # Underweight
    elif b < 25: return 1   # Normal
    elif b < 30: return 2   # Overweight
    else:        return 3   # Obese
df["BMI_Category"] = df["BMI"].apply(bmi_cat)

# 2. Age group
df["Age_Group"] = pd.cut(df["Age"], bins=[0,40,50,60,70,100],
                          labels=[0,1,2,3,4]).astype(int)

# 3. Hypertension flag (RestingBP >= 140)
df["Hypertension"] = (df["RestingBP"] >= 140).astype(int)

# 4. High cholesterol flag
df["HighCholesterol"] = (df["Cholesterol"] >= 240).astype(int)

# 5. Pulse pressure proxy
df["BP_MaxHR_Ratio"] = (df["RestingBP"] / df["MaxHR"]).round(3)

# 6. Metabolic risk score (additive)
df["MetabolicRisk"] = (df["Hypertension"] + df["HighCholesterol"] +
                       df["Diabetes"] + df["BMI_Category"].apply(lambda x: 1 if x>=2 else 0))

# 7. Lifestyle risk score
df["LifestyleRisk"] = df["Smoking"] + df["BP_Medication"] + df["FamilyHistory"]

# 8. Cholesterol-per-age ratio
df["Chol_Age_Ratio"] = (df["Cholesterol"] / df["Age"]).round(2)

# 9. Exercise tolerance (High MaxHR + No ExerciseAngina = good)
df["ExerciseTolerance"] = ((df["MaxHR"] > 140) & (df["ExerciseAngina"]==0)).astype(int)

# 10. Ordinal encode CA and Thal (already numeric, confirm)
# One-hot encode ChestPainType, ST_Slope, RestingECG
df = pd.get_dummies(df, columns=["ChestPainType","ST_Slope","RestingECG"], drop_first=False)

new_features = ["BMI_Category","Age_Group","Hypertension","HighCholesterol",
                "BP_MaxHR_Ratio","MetabolicRisk","LifestyleRisk",
                "Chol_Age_Ratio","ExerciseTolerance"]

print("\n  New Features Created:")
for f in new_features:
    print(f"  + {f:<25}  ({df[f].dtype})")
print("  + One-hot: ChestPainType, ST_Slope, RestingECG")
print(f"\n  Output shape: {df.shape}")

# ── Correlation of new features with target ──────────────────
num_corr_cols = new_features
corr = df[num_corr_cols + ["HeartDisease"]].corr()["HeartDisease"].drop("HeartDisease").sort_values(ascending=False)
print("\n  Correlation of new features with HeartDisease:\n")
for feat, val in corr.items():
    bar = "█" * int(abs(val)*25)
    sign = "+" if val > 0 else "-"
    print(f"  {feat:<28} {val:+.4f}  {bar}")

df.to_csv("../data/heart_disease_engineered.csv", index=False)
print("\n  Engineered dataset saved -> ../data/heart_disease_engineered.csv")

# ── Visualisations ───────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle("Feature Engineering – Heart Disease Dataset", fontsize=14, fontweight="bold")

# 1 – BMI Category distribution
ax = axes[0,0]
bmi_vc = df["BMI_Category"].value_counts().sort_index()
ax.bar(["Underweight","Normal","Overweight","Obese"], bmi_vc.values,
       color=["#4C72B0","#55A868","#DD8452","#C44E52"], edgecolor="white")
ax.set_title("BMI Category Distribution")
ax.set_ylabel("Count")
for i,(v) in enumerate(bmi_vc.values):
    ax.text(i, v+30, str(v), ha="center", fontsize=9)

# 2 – MetabolicRisk vs HeartDisease
ax = axes[0,1]
mr_tgt = df.groupby(["MetabolicRisk","HeartDisease"]).size().unstack(fill_value=0)
mr_tgt.plot(kind="bar", ax=ax, color=["#4C72B0","#C44E52"], edgecolor="white", rot=0)
ax.set_title("Metabolic Risk Score vs Heart Disease")
ax.set_xlabel("Metabolic Risk Score (0-4)")
ax.set_ylabel("Count")
ax.legend(["No Disease","Heart Disease"], fontsize=8)

# 3 – LifestyleRisk vs HeartDisease
ax = axes[0,2]
lr_tgt = df.groupby(["LifestyleRisk","HeartDisease"]).size().unstack(fill_value=0)
lr_tgt.plot(kind="bar", ax=ax, color=["#4C72B0","#C44E52"], edgecolor="white", rot=0)
ax.set_title("Lifestyle Risk Score vs Heart Disease")
ax.set_xlabel("Lifestyle Risk Score (0-3)")
ax.set_ylabel("Count")
ax.legend(["No Disease","Heart Disease"], fontsize=8)

# 4 – BP_MaxHR_Ratio distribution
ax = axes[1,0]
ax.hist(df[df["HeartDisease"]==0]["BP_MaxHR_Ratio"], bins=30, alpha=0.7,
        color="#4C72B0", label="No Disease", edgecolor="white")
ax.hist(df[df["HeartDisease"]==1]["BP_MaxHR_Ratio"], bins=30, alpha=0.7,
        color="#C44E52", label="Heart Disease", edgecolor="white")
ax.set_title("BP/MaxHR Ratio by Target")
ax.set_xlabel("RestingBP / MaxHR"); ax.legend(fontsize=8)

# 5 – Age Group distribution
ax = axes[1,1]
ag_tgt = df.groupby(["Age_Group","HeartDisease"]).size().unstack(fill_value=0)
ag_tgt.index = ["<40","40-50","50-60","60-70","70+"]
ag_tgt.plot(kind="bar", ax=ax, color=["#4C72B0","#C44E52"], edgecolor="white", rot=0)
ax.set_title("Age Group vs Heart Disease")
ax.legend(["No Disease","Heart Disease"], fontsize=8)

# 6 – Feature correlation bar
ax = axes[1,2]
colors = ["#55A868" if v>0 else "#C44E52" for v in corr.values]
ax.barh(corr.index[::-1], corr.values[::-1], color=colors[::-1], edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("New Feature Correlations\nwith HeartDisease")
ax.set_xlabel("Pearson r")

plt.tight_layout()
plt.savefig("../outputs/03_feature_engineering.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved -> ../outputs/03_feature_engineering.png")
print("  FEATURE ENGINEERING COMPLETE")
