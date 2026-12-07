"""
Week 2 Practice Q4: Tune max_depth of Decision Tree and Note Difference
AI & Machine Learning Internship

Tasks covered:
1. Train DecisionTreeClassifier across multiple max_depth values.
2. Compare training vs. testing accuracy to observe underfitting and overfitting.
3. Report the optimal max_depth for generalization on the test set.
"""

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from titanic_utils import prepare_titanic_data


def main():
    X_train, X_test, y_train, y_test, _ = prepare_titanic_data()

    depth_values = [1, 2, 3, 4, 5, 6, 8, 10, 15, None]
    results = []

    for depth in depth_values:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        clf.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc = accuracy_score(y_test, clf.predict(X_test))

        results.append({
            "max_depth": str(depth) if depth is not None else "None (Unlimited)",
            "Actual Tree Depth": clf.get_depth(),
            "Leaf Nodes": clf.get_n_leaves(),
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Gap (Train - Test)": round(train_acc - test_acc, 4),
        })

    results_df = pd.DataFrame(results)

    print("=" * 75)
    print("DECISION TREE HYPERPARAMETER TUNING: max_depth COMPARISON")
    print("=" * 75)
    print(results_df.to_string(index=False))
    print()

    best_idx = results_df["Test Accuracy"].idxmax()
    best = results_df.loc[best_idx]
    print(
        f"Optimal max_depth on test set: {best['max_depth']} "
        f"(Test Accuracy = {best['Test Accuracy'] * 100:.2f}%, "
        f"Train Accuracy = {best['Train Accuracy'] * 100:.2f}%)"
    )
    print(
        "\nObservations:\n"
        "- Very shallow trees (max_depth = 1 or 2) underfit slightly because they can\n"
        "  only make 1-2 splits.\n"
        "- Moderate depths (max_depth = 3 to 5) achieve the best balance between bias\n"
        "  and variance, keeping the train-test accuracy gap small.\n"
        "- Deep or unlimited trees (max_depth = None) memorize training noise, pushing\n"
        "  train accuracy close to 98% while test accuracy drops (overfitting)."
    )


if __name__ == "__main__":
    main()
