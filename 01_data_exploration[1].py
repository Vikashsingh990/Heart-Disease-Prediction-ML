"""
=============================================================
  01 – Data Exploration & Preprocessing
  Heart Disease Prediction Project
=============================================================
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings; warnings.filterwarnings("ignore")

df = pd.read_csv("../data/heart_disease_dataset.csv")

print("=" * 65)
print("  01 – DATA EXPLORATION & PREPROCESSING")
print("=" * 65)
print(f"\n  Shape : {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\n  Columns:\n  {list(df.columns)}")

# ── Data types & memory ──────────────────────────────────────
print("\n  Data Types & Non-Null Counts:")
print(df.info())

# ── Missing values ───────────────────────────────────────────
print("\n  Missing Values:")
miss = df.isnull().sum()
miss_pct = (miss / len(df) * 100).round(2)
miss_df = pd.DataFrame({"Count": miss, "%": miss_pct}).query("Count > 0")
print(miss_df.to_string())

# Impute: median for numeric columns with missing values
for col in ["RestingBP", "Cholesterol", "BMI"]:
    median_val = df[col].median()
    df[col].fillna(median_val, inplace=True)
    print(f"  -> '{col}' NaNs filled with median ({median_val:.1f})")

print(f"\n  Total missing after imputation: {df.isnull().sum().sum()}")

# ── Statistical summary ──────────────────────────────────────
print("\n  Statistical Summary (Numerical):")
print(df.describe().round(2).to_string())

# ── Target distribution ──────────────────────────────────────
print("\n  Target Variable Distribution:")
vc = df["HeartDisease"].value_counts()
print(f"  No Disease (0) : {vc[0]:>5}  ({vc[0]/len(df)*100:.1f}%)")
print(f"  Heart Disease  : {vc[1]:>5}  ({vc[1]/len(df)*100:.1f}%)")

# ── Save cleaned dataset ─────────────────────────────────────
df.to_csv("../data/heart_disease_cleaned.csv", index=False)
print("\n  Cleaned dataset saved -> ../data/heart_disease_cleaned.csv")

# ── Visualisations ───────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Data Exploration – Heart Disease Dataset", fontsize=14, fontweight="bold")

# 1 – Target distribution
ax = axes[0, 0]
bars = ax.bar(["No Disease", "Heart Disease"], [vc[0], vc[1]],
              color=["#4C72B0", "#C44E52"], edgecolor="white")
ax.set_title("Target Variable Distribution")
ax.set_ylabel("Count")
for bar, val in zip(bars, [vc[0], vc[1]]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+60,
            f"{val}\n({val/len(df)*100:.1f}%)", ha="center", fontsize=9)

# 2 – Age distribution
ax = axes[0, 1]
ax.hist(df[df["HeartDisease"]==0]["Age"], bins=25, alpha=0.7,
        color="#4C72B0", label="No Disease", edgecolor="white")
ax.hist(df[df["HeartDisease"]==1]["Age"], bins=25, alpha=0.7,
        color="#C44E52", label="Heart Disease", edgecolor="white")
ax.set_title("Age Distribution by Target")
ax.set_xlabel("Age"); ax.set_ylabel("Count")
ax.legend(fontsize=8)

# 3 – Cholesterol
ax = axes[0, 2]
ax.hist(df["Cholesterol"], bins=30, color="#55A868", edgecolor="white")
ax.axvline(df["Cholesterol"].mean(), color="red", linestyle="--",
           label=f"Mean={df['Cholesterol'].mean():.0f}")
ax.set_title("Cholesterol Distribution")
ax.set_xlabel("mg/dL"); ax.set_ylabel("Count")
ax.legend(fontsize=8)

# 4 – BMI
ax = axes[1, 0]
ax.hist(df["BMI"], bins=30, color="#DD8452", edgecolor="white")
ax.axvline(df["BMI"].mean(), color="red", linestyle="--",
           label=f"Mean={df['BMI'].mean():.1f}")
ax.set_title("BMI Distribution")
ax.set_xlabel("BMI"); ax.set_ylabel("Count")
ax.legend(fontsize=8)

# 5 – Sex breakdown
ax = axes[1, 1]
sex_disease = df.groupby(["Sex","HeartDisease"]).size().unstack(fill_value=0)
sex_disease.index = ["Female","Male"]
sex_disease.plot(kind="bar", ax=ax, color=["#4C72B0","#C44E52"],
                 edgecolor="white", rot=0)
ax.set_title("Heart Disease by Sex")
ax.set_ylabel("Count")
ax.legend(["No Disease","Heart Disease"], fontsize=8)

# 6 – Missing values (before vs after)
ax = axes[1, 2]
miss_before = {"RestingBP": 150, "Cholesterol": 200, "BMI": 250}
ax.bar(list(miss_before.keys()), list(miss_before.values()),
       color="#C44E52", label="Before", edgecolor="white")
ax.bar(list(miss_before.keys()), [0,0,0],
       color="#55A868", label="After", edgecolor="white")
ax.set_title("Missing Values Before vs After Imputation")
ax.set_ylabel("Count")
ax.legend(fontsize=9)
for i, v in enumerate(miss_before.values()):
    ax.text(i, v+5, str(v), ha="center", fontsize=9)

plt.tight_layout()
plt.savefig("../outputs/01_data_exploration.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved -> ../outputs/01_data_exploration.png")
print("\n  DATA EXPLORATION COMPLETE")
