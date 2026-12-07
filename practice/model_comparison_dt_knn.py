"""
Week 2 Practice Q3: Compare DecisionTreeClassifier and KNeighborsClassifier
AI & Machine Learning Internship

Tasks covered:
1. Train a DecisionTreeClassifier and a KNeighborsClassifier on Titanic.
2. Compare test accuracy and confusion matrices side-by-side.
3. Explain why feature scaling is important for KNN.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from titanic_utils import prepare_titanic_data


def main():
    X_train, X_test, y_train, y_test, _ = prepare_titanic_data()

    # Decision Trees split on thresholds, so feature scaling is not required.
    # KNN computes Euclidean distances, so StandardScaler ensures large features
    # like Fare do not dominate small features like Pclass or Sex.
    models = {
        "Decision Tree (default)": DecisionTreeClassifier(random_state=42),
        "Decision Tree (max_depth=4)": DecisionTreeClassifier(max_depth=4, random_state=42),
        "KNN (k=5, scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "KNN (k=7, scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=7)),
        ]),
    }

    rows = []
    print("=" * 65)
    print("MODEL COMPARISON: DECISION TREE vs K-NEAREST NEIGHBORS")
    print("=" * 65)

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        y_pred = clf.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        rows.append({
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

    comparison_df = pd.DataFrame(rows)
    print(comparison_df.to_string(index=False))
    print()

    best_row = comparison_df.loc[comparison_df["Test Accuracy"].idxmax()]
    print(
        f"Best Test Accuracy: {best_row['Model']} "
        f"({best_row['Test Accuracy'] * 100:.2f}%)"
    )
    print(
        "\nKey Takeaways:\n"
        "- An unconstrained Decision Tree memorizes training data (high train accuracy,\n"
        "  lower test accuracy due to overfitting). Limiting max_depth improves generalization.\n"
        "- KNN relies on distance calculations, so StandardScaler prevents high-range\n"
        "  features like Fare from overpowering Age or Pclass."
    )


if __name__ == "__main__":
    main()
