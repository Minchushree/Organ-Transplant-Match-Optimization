
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor, prepare_features


# Create models directory
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("data/dataset.csv")

# Separate features and target
X, y = prepare_features(df)

# Split BEFORE fitting preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build preprocessing using training features
preprocessor = build_preprocessor(X_train)

# Define candidate models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),
    "SVM": SVC(probability=True, random_state=42)
}

results = {}
best_model = None
best_score = -1
best_name = None

# Train and compare models
for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results[name] = accuracy

    print(
        f"{name} -> Accuracy: {accuracy:.4f}, "
        f"F1-score: {f1:.4f}"
    )

    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_name = name

# Save best complete pipeline
joblib.dump(best_model, "models/best_model.pkl")

# Save test data for independent evaluation
joblib.dump(
    {"X_test": X_test, "y_test": y_test},
    "models/test_data.pkl"
)

# Save feature names
joblib.dump(
    X.columns.tolist(),
    "models/features.pkl"
)

# Plot model comparison
plt.figure(figsize=(10, 6))
plt.bar(results.keys(), results.values())
plt.ylabel("Accuracy")
plt.title("Model Comparison on Test Set")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("models/accuracy_comparison.png", dpi=300)
plt.close()

print("\nBest model:", best_name)
print(f"Best F1-score: {best_score:.4f}")
print("\nTraining completed successfully!")
