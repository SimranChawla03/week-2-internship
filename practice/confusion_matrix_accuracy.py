"""
Week 2 Practice Q2: Confusion Matrix and Accuracy Score
AI & Machine Learning Internship

Tasks covered:
1. Train Logistic Regression on the Titanic dataset.
2. Compute accuracy_score, confusion_matrix, and classification_report.
3. Explain True Positives, True Negatives, False Positives, and False Negatives.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from titanic_utils import prepare_titanic_data


def main():
    X_train, X_test, y_train, y_test, _ = prepare_titanic_data()

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("=" * 65)
    print("CONFUSION MATRIX & ACCURACY SCORE (TITANIC)")
    print("=" * 65)
    print(f"Test Accuracy Score: {acc:.4f} ({acc * 100:.2f}%)\n")

    cm_df = pd.DataFrame(
        cm,
        index=["Actual: Did Not Survive (0)", "Actual: Survived (1)"],
        columns=["Predicted: 0", "Predicted: 1"],
    )
    print("Confusion Matrix:")
    print(cm_df)
    print()

    print("Confusion Matrix Breakdown:")
    print(f"  - True Negatives  (TN): {tn}  (Correctly predicted Did Not Survive)")
    print(f"  - False Positives (FP): {fp}  (Predicted Survived, actually Did Not Survive)")
    print(f"  - False Negatives (FN): {fn}  (Predicted Did Not Survive, actually Survived)")
    print(f"  - True Positives  (TP): {tp}  (Correctly predicted Survived)")
    print(f"  - Verification: ({tn} + {tp}) / {cm.sum()} = {(tn + tp) / cm.sum():.4f}\n")

    print("=" * 65)
    print("CLASSIFICATION REPORT")
    print("=" * 65)
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))


if __name__ == "__main__":
    main()
