"""
Week 2 Bonus Overview: Comparing Classification Algorithms (Including Random Forest)
AI & Machine Learning Internship

Compares the Week 2 classification models covered in Week_2_Overview.pdf and Practice_Set.pdf:
- Logistic Regression
- Decision Tree Classifier
- K-Nearest Neighbors (KNN)
- Random Forest Classifier
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from titanic_utils import prepare_titanic_data


def main():
    X_train, X_test, y_train, y_test, feature_names = prepare_titanic_data()

    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

    classifiers = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree (max_depth=4)": DecisionTreeClassifier(max_depth=4, random_state=42),
        "KNN (k=7, scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7)),
        ]),
        "Random Forest (100 trees, depth=5)": rf_model,
    }

    summary = []
    for name, model in classifiers.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        summary.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1 Score": round(f1_score(y_test, y_pred), 4),
        })

    summary_df = pd.DataFrame(summary).sort_values(by="Accuracy", ascending=False)

    print("=" * 72)
    print("WEEK 2 CLASSIFICATION MODELS BENCHMARK (TITANIC TEST SET)")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print()

    importances = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf_model.feature_importances_.round(4),
    }).sort_values(by="Importance", ascending=False)

    print("=" * 72)
    print("RANDOM FOREST FEATURE IMPORTANCES")
    print("=" * 72)
    print(importances.to_string(index=False))


if __name__ == "__main__":
    main()
