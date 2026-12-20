
import os
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    classification_report
)

os.makedirs("models", exist_ok=True)

# Load trained model and untouched test data
model = joblib.load("models/best_model.pkl")
test_data = joblib.load("models/test_data.pkl")

X_test = test_data["X_test"]
y_test = test_data["y_test"]

# Predict only on unseen test data
preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

# Calculate metrics
results = {
    "Accuracy": accuracy_score(y_test, preds),
    "Precision": precision_score(y_test, preds, zero_division=0),
    "Recall": recall_score(y_test, preds, zero_division=0),
    "F1-Score": f1_score(y_test, preds, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, probs)
}

# Confusion matrix
cm = confusion_matrix(y_test, preds)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Suitable", "Suitable"],
    yticklabels=["Not Suitable", "Suitable"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Test Set")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png", dpi=300)
plt.close()

# ROC curve
fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = roc_auc_score(y_test, probs)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Test Set")
plt.legend()
plt.tight_layout()
plt.savefig("models/roc_curve.png", dpi=300)
plt.close()

# Precision-recall curve
precision, recall, _ = precision_recall_curve(y_test, probs)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Test Set")
plt.tight_layout()
plt.savefig("models/precision_recall_curve.png", dpi=300)
plt.close()

# Performance comparison
plt.figure(figsize=(9, 5))
plt.bar(results.keys(), results.values())
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Model Performance - Test Set")
plt.xticks(rotation=30, ha="right")

for i, value in enumerate(results.values()):
    plt.text(i, value + 0.01, f"{value:.3f}", ha="center")

plt.tight_layout()
plt.savefig("models/metrics_comparison.png", dpi=300)
plt.close()

# Feature importance, if supported by the selected model
try:
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        preprocessor = model.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        importances = classifier.feature_importances_

        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 6))
        plt.barh(
            feature_names[indices],
            importances[indices]
        )
        plt.xlabel("Importance")
        plt.title("Feature Importance")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig("models/feature_importance.png", dpi=300)
        plt.close()

except (AttributeError, ValueError) as error:
    print("Feature importance unavailable:", error)

# Save test metrics
metrics_dict = {
    "accuracy": float(results["Accuracy"]),
    "precision": float(results["Precision"]),
    "recall": float(results["Recall"]),
    "f1_score": float(results["F1-Score"]),
    "roc_auc": float(results["ROC-AUC"]),
    "true_negatives": int(cm[0, 0]),
    "false_positives": int(cm[0, 1]),
    "false_negatives": int(cm[1, 0]),
    "true_positives": int(cm[1, 1]),
    "total_samples": int(len(y_test)),
    "evaluation_type": "unseen_test_set"
}

with open("models/metrics.json", "w") as file:
    json.dump(metrics_dict, file, indent=4)

# Print report
print("\nTEST SET CLASSIFICATION REPORT")
print("=" * 50)

print(classification_report(
    y_test,
    preds,
    target_names=["Not Suitable", "Suitable"],
    zero_division=0
))

print("\nTEST SET METRICS")

for metric, value in results.items():
    print(f"{metric:.<20} {value:.4f}")

print("\nEvaluation completed successfully!")
