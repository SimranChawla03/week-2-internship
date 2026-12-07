"""
Week 2 Assignment 1: Linear Regression on Housing Dataset
AI & Machine Learning Internship

Tasks covered:
1. Load the Kaggle Housing Prices dataset (housing.csv).
2. Encode binary ('yes'/'no') and categorical ('furnishingstatus') columns.
3. Split data into training and testing sets.
4. Train a Linear Regression model to predict house prices.
5. Evaluate with MSE, RMSE, MAE, and R2 score.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def preprocess_housing_data(df: pd.DataFrame) -> pd.DataFrame:
    """Convert binary yes/no columns and furnishingstatus into numeric features."""
    processed = df.copy()

    binary_cols = [
        "mainroad",
        "guestroom",
        "basement",
        "hotwaterheating",
        "airconditioning",
        "prefarea",
    ]
    for col in binary_cols:
        processed[col] = processed[col].map({"yes": 1, "no": 0})

    # One-hot encode furnishingstatus (drop='first' avoids multicollinearity)
    ohe = OneHotEncoder(drop="first", sparse_output=False)
    furnish_arr = ohe.fit_transform(processed[["furnishingstatus"]])
    furnish_cols = ohe.get_feature_names_out(["furnishingstatus"])
    furnish_df = pd.DataFrame(
        furnish_arr, columns=furnish_cols, index=processed.index, dtype=int
    )
    processed = pd.concat([processed.drop(columns=["furnishingstatus"]), furnish_df], axis=1)
    return processed


def main():
    data_path = Path(__file__).resolve().parent / "data" / "housing.csv"
    raw_df = pd.read_csv(data_path)
    df = preprocess_housing_data(raw_df)

    X = df.drop(columns=["price"])
    y = df["price"]

    # 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("=" * 65)
    print("LINEAR REGRESSION - KAGGLE HOUSING DATASET")
    print("=" * 65)
    print(f"Dataset shape: {raw_df.shape} | Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    print(f"Intercept: {model.intercept_:,.2f}\n")

    coef_df = pd.DataFrame({"Feature": X.columns, "Coefficient": model.coef_})
    coef_df = coef_df.sort_values(by="Coefficient", key=abs, ascending=False)
    print("Feature Coefficients (sorted by magnitude):")
    print(coef_df.to_string(index=False))
    print()

    print("=" * 65)
    print("REGRESSION EVALUATION METRICS (TEST SET)")
    print("=" * 65)
    print(f"Mean Absolute Error (MAE):  {mae:,.2f}")
    print(f"Mean Squared Error (MSE):   {mse:,.2f}")
    print(f"Root Mean Squared Error:    {rmse:,.2f}")
    print(f"R-squared (R2 Score):       {r2:.4f} ({r2 * 100:.2f}% variance explained)\n")

    preview = pd.DataFrame({
        "Area (sq ft)": X_test["area"].values[:8],
        "Actual Price": y_test.values[:8],
        "Predicted Price": np.round(y_pred[:8], 2),
    })
    print("Sample Test Predictions (First 8 Houses):")
    print(preview.to_string(index=False))


if __name__ == "__main__":
    main()
