"""
=============================================================
  02 – Descriptive Analysis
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
print("  02 – DESCRIPTIVE ANALYSIS")
print("=" * 65)

num_cols = ["Age","RestingBP","Cholesterol","MaxHR","Oldpeak","BMI"]
cat_cols = ["Sex","ChestPainType","FastingBS","RestingECG",
            "ExerciseAngina","ST_Slope","CA","Thal",
            "Smoking","Diabetes","BP_Medication","FamilyHistory"]

# ── Numerical stats ──────────────────────────────────────────
print("\n  NUMERICAL FEATURES – Extended Statistics:\n")
stats = []
for col in num_cols:
    s = df[col]
    stats.append({
        "Feature": col, "Mean": s.mean(), "Median": s.median(),
        "Std": s.std(), "Min": s.min(), "Max": s.max(),
        "Skew": s.skew(), "Kurt": s.kurt(),
        "IQR": s.quantile(0.75)-s.quantile(0.25)
    })
stats_df = pd.DataFrame(stats).set_index("Feature").round(2)
print(stats_df.to_string())

# ── Categorical distributions ────────────────────────────────
print("\n  CATEGORICAL FEATURES – Value Counts:\n")
cat_labels = {
    "Sex":           {0:"Female", 1:"Male"},
    "ChestPainType": {0:"Typical Angina",1:"Atypical Angina",2:"Non-Anginal",3:"Asymptomatic"},
    "ExerciseAngina":{0:"No",1:"Yes"},
    "ST_Slope":      {0:"Down",1:"Flat",2:"Up"},
    "FastingBS":     {0:"Normal",1:">120 mg/dL"},
    "RestingECG":    {0:"Normal",1:"ST-T Abnormality",2:"LVH"},
    "Smoking":       {0:"Non-Smoker",1:"Smoker"},
    "Diabetes":      {0:"No",1:"Yes"},
    "BP_Medication": {0:"No",1:"Yes"},
    "FamilyHistory": {0:"No",1:"Yes"},
}
for col in cat_cols[:8]:
    vc = df[col].value_counts().sort_index()
    label_map = cat_labels.get(col, {})
    print(f"  {col}:")
    for k, v in vc.items():
        lbl = label_map.get(k, str(k))
        bar = "█" * int(v/100)
        print(f"    {lbl:<22} {v:>6}  ({v/len(df)*100:5.1f}%)  {bar}")
    print()

# ── Group stats by target ────────────────────────────────────
print("  MEAN VALUES GROUPED BY HEART DISEASE:\n")
grp = df.groupby("HeartDisease")[num_cols].mean().round(2)
grp.index = ["No Disease","Heart Disease"]
print(grp.T.to_string())

# ── Correlation ──────────────────────────────────────────────
print("\n  TOP CORRELATIONS WITH HeartDisease:\n")
corr = df.corr()["HeartDisease"].drop("HeartDisease").sort_values(ascending=False)
for feat, val in corr.items():
    direction = "+" if val > 0 else "-"
    bar = "█" * int(abs(val)*20)
    print(f"  {feat:<20}  {val:+.4f}  {bar}")

# ── Visualisations ───────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle("Descriptive Analysis – Heart Disease Dataset", fontsize=14, fontweight="bold")
pal = {"No Disease":"#4C72B0","Heart Disease":"#C44E52"}
df["Target_Label"] = df["HeartDisease"].map({0:"No Disease",1:"Heart Disease"})

# 1 – Box: Age by target
sns.boxplot(data=df, x="Target_Label", y="Age",
            palette=list(pal.values()), ax=axes[0,0])
axes[0,0].set_title("Age by Heart Disease Status")
axes[0,0].set_xlabel("")

# 2 – Box: Cholesterol
sns.boxplot(data=df, x="Target_Label", y="Cholesterol",
            palette=list(pal.values()), ax=axes[0,1])
axes[0,1].set_title("Cholesterol by Heart Disease Status")
axes[0,1].set_xlabel("")

# 3 – Box: MaxHR
sns.boxplot(data=df, x="Target_Label", y="MaxHR",
            palette=list(pal.values()), ax=axes[0,2])
axes[0,2].set_title("Max Heart Rate by Target")
axes[0,2].set_xlabel("")

# 4 – Correlation heatmap (numerical)
corr_mat = df[num_cols + ["HeartDisease"]].corr()
mask = np.triu(np.ones_like(corr_mat, dtype=bool))
sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=axes[1,0], annot_kws={"size":7},
            linewidths=0.5, linecolor="white")
axes[1,0].set_title("Correlation Heatmap")

# 5 – Chest Pain Type vs Target
cp_tgt = df.groupby(["ChestPainType","HeartDisease"]).size().unstack(fill_value=0)
cp_tgt.index = ["Typical\nAngina","Atypical\nAngina","Non-Anginal","Asymptomatic"]
cp_tgt.plot(kind="bar", ax=axes[1,1], color=["#4C72B0","#C44E52"],
            edgecolor="white", rot=15)
axes[1,1].set_title("Chest Pain Type vs Heart Disease")
axes[1,1].legend(["No Disease","Heart Disease"], fontsize=8)
axes[1,1].set_ylabel("Count")

# 6 – BMI vs MaxHR scatter
axes[1,2].scatter(df[df["HeartDisease"]==0]["BMI"],
                  df[df["HeartDisease"]==0]["MaxHR"],
                  alpha=0.25, s=8, color="#4C72B0", label="No Disease")
axes[1,2].scatter(df[df["HeartDisease"]==1]["BMI"],
                  df[df["HeartDisease"]==1]["MaxHR"],
                  alpha=0.25, s=8, color="#C44E52", label="Heart Disease")
axes[1,2].set_title("BMI vs Max Heart Rate")
axes[1,2].set_xlabel("BMI"); axes[1,2].set_ylabel("MaxHR")
axes[1,2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("../outputs/02_descriptive_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Plot saved -> ../outputs/02_descriptive_analysis.png")
print("  DESCRIPTIVE ANALYSIS COMPLETE")
