"""
=============================================================
  04 – Model Building
  Heart Disease Prediction Project
  Models: Logistic Regression | Random Forest | SVM | KNN
=============================================================
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
import warnings; warnings.filterwarnings("ignore")
import joblib, os

df = pd.read_csv("../data/heart_disease_engineered.csv")
print("=" * 65)
print("  04 – MODEL BUILDING")
print("=" * 65)

drop_cols = ["HeartDisease"] + (["Target_Label"] if "Target_Label" in df.columns else [])
X = df.drop(columns=drop_cols)
y = df["HeartDisease"]

# Impute any remaining NaN
imputer = SimpleImputer(strategy="median")
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_imp, y, test_size=0.2, random_state=42, stratify=y)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n  Train set : {X_train.shape[0]} samples")
print(f"  Test  set : {X_test.shape[0]} samples")
print(f"  Features  : {X_train.shape[1]}")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "SVM":                 SVC(probability=True, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=11),
}
results = {}

print("\n  Training & Evaluating Models...\n")
for name, model in models.items():
    X_tr = X_train_sc if name in ["Logistic Regression","SVM","KNN"] else X_train
    X_te = X_test_sc  if name in ["Logistic Regression","SVM","KNN"] else X_test
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:,1]
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    cv  = cross_val_score(model, X_tr, y_train, cv=5, scoring="roc_auc").mean()
    results[name] = {"Accuracy":acc,"ROC-AUC":roc,"CV-AUC":cv,
                     "y_pred":y_pred,"y_prob":y_prob,"model":model}
    print(f"  {name:<22}  Acc={acc:.4f}  AUC={roc:.4f}  CV-AUC={cv:.4f}")

best_name = max(results, key=lambda k: results[k]["ROC-AUC"])
print(f"\n  Best Model : {best_name}  (AUC={results[best_name]['ROC-AUC']:.4f})")
print(f"\n  Classification Report – {best_name}:\n")
print(classification_report(y_test, results[best_name]["y_pred"],
                             target_names=["No Disease","Heart Disease"]))

os.makedirs("../outputs", exist_ok=True)
joblib.dump(results[best_name]["model"], "../outputs/best_model.pkl")
joblib.dump(scaler, "../outputs/scaler.pkl")
print(f"  Model saved -> ../outputs/best_model.pkl")

# Visualisations
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Model Building – Heart Disease Prediction", fontsize=14, fontweight="bold")
COLORS = ["#4C72B0","#55A868","#DD8452","#C44E52"]
names = list(results.keys())
accs  = [results[n]["Accuracy"] for n in names]
aucs  = [results[n]["ROC-AUC"]  for n in names]
cvs   = [results[n]["CV-AUC"]   for n in names]

ax = axes[0,0]
x = np.arange(len(names)); w = 0.35
b1 = ax.bar(x-w/2, accs, w, color=COLORS, edgecolor="white", label="Accuracy")
b2 = ax.bar(x+w/2, aucs, w, color=[c+"99" for c in COLORS], edgecolor="white", label="ROC-AUC")
ax.set_xticks(x)
ax.set_xticklabels([n.replace(" ","\n") for n in names], fontsize=9)
ax.set_ylim(0.7,1.0); ax.set_ylabel("Score")
ax.set_title("Model Comparison: Accuracy & ROC-AUC")
ax.legend(fontsize=8)
for xi,(a,r) in zip(x,zip(accs,aucs)):
    ax.text(xi-w/2, a+0.003, f"{a:.3f}", ha="center", fontsize=7.5)
    ax.text(xi+w/2, r+0.003, f"{r:.3f}", ha="center", fontsize=7.5)

ax = axes[0,1]
for (name,res),color in zip(results.items(), COLORS):
    fpr,tpr,_ = roc_curve(y_test, res["y_prob"])
    ax.plot(fpr,tpr, color=color, lw=1.8, label=f"{name} ({res['ROC-AUC']:.3f})")
ax.plot([0,1],[0,1],"k--",lw=1,label="Random")
ax.set_title("ROC Curves – All Models")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.legend(fontsize=7.5, loc="lower right")

ax = axes[1,0]
cm = confusion_matrix(y_test, results[best_name]["y_pred"])
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        c = "white" if cm[i,j]>cm.max()/2 else "black"
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=16,color=c,fontweight="bold")
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["No Disease","Heart Disease"])
ax.set_yticklabels(["No Disease","Heart Disease"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix – {best_name}")

ax = axes[1,1]
bars = ax.bar([n.replace(" ","\n") for n in names], cvs, color=COLORS, edgecolor="white")
ax.set_title("5-Fold CV ROC-AUC Scores")
ax.set_ylabel("CV AUC"); ax.set_ylim(0.7,1.0)
for bar,v in zip(bars,cvs):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.003, f"{v:.3f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig("../outputs/04_model_building.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Plot saved -> ../outputs/04_model_building.png")
print("  MODEL BUILDING COMPLETE")
