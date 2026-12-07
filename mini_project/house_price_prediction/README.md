# Mini Project 2: House Price Prediction Model

## Overview
This mini-project implements a **Linear Regression** model to predict residential property prices using the **Kaggle House Prices Dataset** (`data/housing.csv`), completing the Week 2 AI & ML Internship Mini Project requirements.

## Dataset Information
- **Source**: Kaggle – House Prices Dataset ([yasserh/housing-prices-dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset))
- **Raw File**: `data/housing.csv` *(545 rows, 13 columns, 0 missing values)*
- **Target**: `price`
- **Features**: `area`, `bedrooms`, `bathrooms`, `stories`, `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `parking`, `prefarea`, `furnishingstatus`

## Workflow (`house_price_prediction.ipynb`)
1. **Data Exploration**: Inspected dataset shape, data types, summary statistics, and missing values.
2. **Exploratory Visualization**: Plotted price distribution and area-vs-price scatter plots (`outputs/price_and_area_eda.png`).
3. **Feature Encoding**: Mapped `yes`/`no` columns to `1`/`0` and one-hot encoded `furnishingstatus` (`drop='first'`).
4. **Train-Test Split & Modeling**: Split `80/20` (`random_state=42`) and trained Scikit-learn's `LinearRegression`.
5. **Evaluation & Visualization**: Evaluated $R^2$, MAE, MSE, and RMSE on unseen test houses; plotted **Predicted vs. Actual** prices and residuals (`outputs/predicted_vs_actual.png`).
6. **Export**: Saved test predictions to `outputs/house_price_predictions.csv`.

## How to Run
```bash
cd mini_project/house_price_prediction
jupyter notebook house_price_prediction.ipynb
```
Or execute non-interactively:
```bash
jupyter nbconvert --to notebook --execute --inplace house_price_prediction.ipynb
```
