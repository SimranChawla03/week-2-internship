"""
Week 2 Assignment 2 & Practice Q1: Logistic Regression on Titanic Dataset
AI & Machine Learning Internship

Tasks covered:
1. Load and preprocess the Titanic dataset.
2. Train a Logistic Regression model for survival prediction.
3. Check training and testing accuracy and inspect sample predictions.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from titanic_utils import prepare_titanic_data


def main():
    X_train, X_test, y_train, y_test, feature_names = prepare_titanic_data()

    # Scale features so gradient-based optimization converges smoothly
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)
    test_proba = pipeline.predict_proba(X_test)[:, 1]

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print("=" * 65)
    print("LOGISTIC REGRESSION - TITANIC SURVIVAL PREDICTION")
    print("=" * 65)
    print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")
    print(f"Features ({len(feature_names)}): {feature_names}\n")
    print(f"Training Accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"Testing Accuracy:  {test_acc:.4f} ({test_acc * 100:.2f}%)\n")

    sample_results = pd.DataFrame({
        "Pclass": X_test["Pclass"].values[:10],
        "Sex (0=F,1=M)": X_test["Sex"].values[:10],
        "Age": X_test["Age"].values[:10],
        "Actual Survived": y_test.values[:10],
        "Predicted": test_pred[:10],
        "Survival Prob": test_proba[:10].round(3),
    })
    print("Sample Test Predictions (First 10 Passengers):")
    print(sample_results.to_string(index=False))


if __name__ == "__main__":
    main()
