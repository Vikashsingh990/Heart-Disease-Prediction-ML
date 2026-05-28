"""
=============================================================
  05 – Model Evaluation & Feature Importance
  Heart Disease Prediction Project
=============================================================
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_curve,
                             average_precision_score)
import warnings; warnings.filterwarnings("ignore")

df = pd.read_csv("../data/heart_disease_engineered.csv")
print("=" * 65)
print("  05 – MODEL EVALUATION & FEATURE IMPORTANCE")
print("=" * 65)

drop_cols = ["HeartDisease"] + (["Target_Label"] if "Target_Label" in df.columns else [])
X = df.drop(columns=drop_cols)
y = df["HeartDisease"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Train Random Forest (best model from 04)
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:,1]

# ── Full evaluation report ───────────────────────────────────
print(f"""
  RANDOM FOREST – Full Evaluation Report
  ─────────────────────────────────────────────────────
  Accuracy          : {accuracy_score(y_test, y_pred):.4f}
  Precision         : {precision_score(y_test, y_pred):.4f}
  Recall            : {recall_score(y_test, y_pred):.4f}
  F1-Score          : {f1_score(y_test, y_pred):.4f}
  ROC-AUC           : {roc_auc_score(y_test, y_prob):.4f}
  Avg Precision     : {average_precision_score(y_test, y_prob):.4f}
  ─────────────────────────────────────────────────────
""")

# ── Feature importances ──────────────────────────────────────
fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("  Top 15 Feature Importances:\n")
for feat, imp in fi.head(15).items():
    bar = "█" * int(imp * 200)
    print(f"  {feat:<28}  {imp:.4f}  {bar}")

# ── Threshold sensitivity ────────────────────────────────────
print("\n  Metrics at Different Decision Thresholds:\n")
print(f"  {'Threshold':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("  " + "-" * 44)
for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
    y_t = (y_prob >= thresh).astype(int)
    p = precision_score(y_test, y_t, zero_division=0)
    r = recall_score(y_test, y_t, zero_division=0)
    f = f1_score(y_test, y_t, zero_division=0)
    marker = " <-- default" if thresh == 0.5 else ""
    print(f"  {thresh:<12.1f} {p:>10.4f} {r:>10.4f} {f:>10.4f}{marker}")

# ── Visualisations ───────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(17, 11))
fig.suptitle("Model Evaluation – Heart Disease Prediction", fontsize=14, fontweight="bold")

# 1 – Feature importance (top 15)
ax = axes[0,0]
top_fi = fi.head(15)
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, 15))
ax.barh(top_fi.index[::-1], top_fi.values[::-1],
        color=colors[::-1], edgecolor="white")
ax.set_title("Top 15 Feature Importances\n(Random Forest)")
ax.set_xlabel("Importance")

# 2 – Precision-Recall curve
ax = axes[0,1]
prec, rec, thresh_pr = precision_recall_curve(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)
ax.plot(rec, prec, color="#4C72B0", lw=2, label=f"AP={ap:.3f}")
ax.axhline(y_test.mean(), color="red", linestyle="--", lw=1.2, label="Baseline")
ax.set_title("Precision-Recall Curve")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.legend(fontsize=9); ax.set_xlim(0,1); ax.set_ylim(0,1)

# 3 – Confusion matrix heatmap
ax = axes[0,2]
cm = confusion_matrix(y_test, y_pred)
labels = np.array([["TN","FP"],["FN","TP"]])
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        color = "white" if cm[i,j] > cm.max()/2 else "black"
        ax.text(j, i, f"{labels[i,j]}\n{cm[i,j]}", ha="center", va="center",
                fontsize=13, color=color, fontweight="bold")
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["No Disease","Heart Disease"])
ax.set_yticklabels(["No Disease","Heart Disease"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix (RF)")

# 4 – Learning curve
ax = axes[1,0]
train_sizes, train_scores, val_scores = learning_curve(
    rf, X_train, y_train, cv=5, scoring="roc_auc",
    train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1)
ax.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#4C72B0", label="Train AUC")
ax.fill_between(train_sizes,
                train_scores.mean(1)-train_scores.std(1),
                train_scores.mean(1)+train_scores.std(1), alpha=0.15, color="#4C72B0")
ax.plot(train_sizes, val_scores.mean(axis=1), "o-", color="#C44E52", label="CV AUC")
ax.fill_between(train_sizes,
                val_scores.mean(1)-val_scores.std(1),
                val_scores.mean(1)+val_scores.std(1), alpha=0.15, color="#C44E52")
ax.set_title("Learning Curve (Random Forest)")
ax.set_xlabel("Training Samples"); ax.set_ylabel("ROC-AUC")
ax.legend(fontsize=9); ax.set_ylim(0.7, 1.01)

# 5 – Threshold vs F1/Precision/Recall
ax = axes[1,1]
thresholds = np.arange(0.1, 0.91, 0.01)
f1s, precs, recs = [], [], []
for t in thresholds:
    yt = (y_prob >= t).astype(int)
    f1s.append(f1_score(y_test, yt, zero_division=0))
    precs.append(precision_score(y_test, yt, zero_division=0))
    recs.append(recall_score(y_test, yt, zero_division=0))
ax.plot(thresholds, f1s,   color="#4C72B0", lw=2, label="F1")
ax.plot(thresholds, precs, color="#55A868", lw=2, label="Precision")
ax.plot(thresholds, recs,  color="#C44E52", lw=2, label="Recall")
ax.axvline(0.5, color="black", linestyle="--", lw=1, label="Default (0.5)")
ax.set_title("Threshold Sensitivity Analysis")
ax.set_xlabel("Decision Threshold"); ax.set_ylabel("Score")
ax.legend(fontsize=8)

# 6 – Predicted probability distribution
ax = axes[1,2]
ax.hist(y_prob[y_test==0], bins=30, alpha=0.7, color="#4C72B0",
        label="No Disease", edgecolor="white")
ax.hist(y_prob[y_test==1], bins=30, alpha=0.7, color="#C44E52",
        label="Heart Disease", edgecolor="white")
ax.axvline(0.5, color="black", linestyle="--", lw=1.5, label="Threshold=0.5")
ax.set_title("Predicted Probability Distribution")
ax.set_xlabel("P(Heart Disease)"); ax.set_ylabel("Count")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("../outputs/05_model_evaluation.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Plot saved -> ../outputs/05_model_evaluation.png")
print("  MODEL EVALUATION COMPLETE")
