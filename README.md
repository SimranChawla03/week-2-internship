# Week 2 – AI & Machine Learning Internship

A complete, beginner-friendly, and verified implementation of **Week 2** of the **AI & Machine Learning Internship**, focusing on **Supervised Learning (Regression & Classification)**, model training, hyperparameter tuning, evaluation metrics, and **Mini Project 2: House Price Prediction Model**.

---

## 1. Internship Week 2 Overview

Week 2 builds on Week 1's data preprocessing foundations by moving into **building, training, tuning, and evaluating supervised machine learning models**. Every assignment, practice question, and the Kaggle House Price Prediction mini-project from the Week 2 curriculum is implemented and verified below.

---

## 2. Learning Objectives

- Build and evaluate **Linear Regression** models for continuous price prediction using **MSE**, **RMSE**, **MAE**, and **$R^2$ Score**.
- Train **Logistic Regression** for binary classification on the Titanic dataset and interpret survival probabilities.
- Evaluate classifiers with **Confusion Matrices** (`TN`, `FP`, `FN`, `TP`), **Accuracy**, **Precision**, **Recall**, and **F1-Score**.
- Compare **Decision Tree**, **K-Nearest Neighbors (KNN)**, **Logistic Regression**, and **Random Forest** classifiers on the same test split.
- Tune `max_depth` on a **Decision Tree** to observe **underfitting**, **optimal generalization**, and **overfitting**.

---

## 3. Topics Covered

Based on the Week 2 curriculum (`notes/Week_2_Overview.pdf` and `notes/Practice_Set.pdf`):

- **Linear Regression** – Encoding categorical amenities, fitting OLS regression, and interpreting feature coefficients.
- **Logistic Regression** – Feature scaling (`StandardScaler`), sigmoid probability predictions, and binary classification.
- **Decision Tree & Random Forest** – Threshold-based splitting, `max_depth` tuning, ensemble averaging, and feature importances.
- **K-Nearest Neighbors (KNN)** – Distance-based classification and why feature scaling is required.
- **Accuracy & Error Metrics** – `MSE`, `RMSE`, `MAE`, `R²`, `accuracy_score`, `confusion_matrix`, and `classification_report`.

---

## 4. Technologies and Libraries Used

- **Python 3.13**
- **Pandas & NumPy** – Data loading, cleaning, encoding, and numerical calculations
- **Scikit-learn** – `LinearRegression`, `LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`, `RandomForestClassifier`, `StandardScaler`, `Pipeline`, `OneHotEncoder`, `LabelEncoder`, `train_test_split`, and evaluation metrics
- **Matplotlib & Seaborn** – Exploratory plots, Predicted vs. Actual scatter plots, and residual distributions
- **Jupyter Notebook (`nbconvert` / `ipykernel`)** – Interactive Mini Project 2 walkthrough

---

## 5. Repository Structure

```text
Week-2-ML-Internship/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notes/
│   ├── Practice_Set.pdf
│   └── Week_2_Overview.pdf
│
├── practice/
│   ├── data/
│   │   ├── housing.csv
│   │   └── titanic.csv
│   ├── titanic_utils.py
│   ├── linear_regression_housing.py
│   ├── titanic_logistic_regression.py
│   ├── confusion_matrix_accuracy.py
│   ├── model_comparison_dt_knn.py
│   ├── decision_tree_tuning.py
│   └── random_forest_comparison.py
│
└── mini_project/
    └── house_price_prediction/
        ├── README.md
        ├── house_price_prediction.ipynb
        ├── data/
        │   └── housing.csv
        └── outputs/
            ├── house_price_predictions.csv
            ├── predicted_vs_actual.png
            └── price_and_area_eda.png
```

---

## 6. Practical Assignments & Practice Questions

### Assignment 1: Linear Regression on Housing Dataset ([practice/linear_regression_housing.py](practice/linear_regression_housing.py))
- Loads `practice/data/housing.csv` (545 houses, 13 columns).
- Encodes binary `yes`/`no` columns (`1`/`0`) and `furnishingstatus` (`OneHotEncoder(drop='first')`).
- Trains `LinearRegression` on an 80/20 split (`436` train / `109` test):
  - **MAE**: `970,043.40`
  - **RMSE**: `1,324,506.96`
  - **MSE**: `1,754,318,687,330.66`
  - **$R^2$ Score**: `0.6529` (`65.29%` variance explained)

### Assignment 2 & Practice Q1: Logistic Regression on Titanic ([practice/titanic_logistic_regression.py](practice/titanic_logistic_regression.py))
- Uses shared preprocessing helper [practice/titanic_utils.py](practice/titanic_utils.py) (grouped median `Age` imputation, mode `Embarked` imputation, `Has_Cabin`, `FamilySize`, `IsAlone`, `LabelEncoder` on `Sex`, `OneHotEncoder` on `Embarked`, stratified `80/20` split: `712` train / `179` test).
- Trains `StandardScaler` + `LogisticRegression`:
  - **Training Accuracy**: `81.18%` (`0.8118`)
  - **Testing Accuracy**: `81.01%` (`0.8101`)
- Prints sample survival predictions and predicted probabilities.

### Practice Q2: Confusion Matrix & Accuracy Score ([practice/confusion_matrix_accuracy.py](practice/confusion_matrix_accuracy.py))
- Evaluates Logistic Regression on the 179-passenger Titanic test set:
  - **Test Accuracy**: `81.01%` (`0.8101`)
  - **Confusion Matrix**: `TN = 96`, `FP = 14`, `FN = 20`, `TP = 49`
  - Includes full Precision / Recall / F1 classification report (`0.85` F1 for class `0`, `0.74` F1 for class `1`).

### Practice Q3: DecisionTreeClassifier vs. KNeighborsClassifier ([practice/model_comparison_dt_knn.py](practice/model_comparison_dt_knn.py))
- Compares default & depth-limited Decision Trees against scaled KNN classifiers on Titanic:
  - `Decision Tree (default)`: Train `98.60%` vs. Test `72.07%` *(clear overfitting)*
  - `Decision Tree (max_depth=4)`: Train `84.27%` vs. Test `79.89%`
  - `KNN (k=5, scaled)`: Train `85.11%` vs. Test `78.21%`
  - `KNN (k=7, scaled)`: Train `84.97%` vs. Test `77.09%`

### Practice Q4: Decision Tree `max_depth` Tuning ([practice/decision_tree_tuning.py](practice/decision_tree_tuning.py))
- Evaluates `max_depth` across `[1, 2, 3, 4, 5, 6, 8, 10, 15, None]`:
  - `max_depth=1`: Train `78.93%`, Test `77.65%` *(slight underfitting)*
  - **`max_depth=3` (Optimal)**: Train `82.87%`, Test **`80.45%`** *(smallest generalization gap among top performers: `0.0242`)*
  - `max_depth=None` (depth 18, 164 leaves): Train `98.60%`, Test `72.07%` *(severe overfitting, gap `0.2653`)*

### Bonus Overview: Classification Benchmark with Random Forest ([practice/random_forest_comparison.py](practice/random_forest_comparison.py))
- Benchmarks `Logistic Regression` (`81.01%`), `Decision Tree (max_depth=4)` (`79.89%`), `Random Forest (100 trees, depth=5)` (`78.77%`), and `KNN (k=7, scaled)` (`77.09%`) on the Titanic test set and prints Random Forest feature importances (`Sex`: `0.4037`, `Fare`: `0.1628`, `Age`: `0.1053`).

---

## 7. Mini Project 2 – House Price Prediction Model

Located in [mini_project/house_price_prediction/](mini_project/house_price_prediction/README.md) with full notebook walkthrough in [house_price_prediction.ipynb](mini_project/house_price_prediction/house_price_prediction.ipynb):

1. **Exploration**: Loaded the 545-row, 13-column Kaggle House Prices dataset (`data/housing.csv`), verified `0` missing values, and visualized price distribution and area-vs-price scatter plots (`outputs/price_and_area_eda.png`).
2. **Preprocessing**: Mapped binary `yes`/`no` features to `1`/`0` and one-hot encoded `furnishingstatus` (`drop='first'`).
3. **Training & Evaluation**: Split `80/20` (`436` train / `109` test) and trained `LinearRegression`, achieving **$R^2 = 0.6529$**, **MAE = `970,043.40`**, and **RMSE = `1,324,506.96`**.
4. **Visualization**: Plotted **Predicted vs. Actual House Prices** against the ideal $y = x$ line alongside the test residuals histogram (`outputs/predicted_vs_actual.png`).
5. **Export**: Saved all 109 test predictions to `outputs/house_price_predictions.csv` and demonstrated predicting a custom property (`6,561,252.59`).

---

## 8. Dataset Information

| Dataset | Location | Source |
| :--- | :--- | :--- |
| **House Prices Dataset** | `mini_project/house_price_prediction/data/housing.csv` & `practice/data/housing.csv` | [Kaggle House Prices Dataset (`yasserh/housing-prices-dataset`)](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) (545 rows × 13 columns) |
| **Titanic Dataset** | `practice/data/titanic.csv` | [Kaggle Titanic Dataset (`yasserh/titanic-dataset`)](https://www.kaggle.com/datasets/yasserh/titanic-dataset) (891 rows × 12 columns) |

---

## 9. Installation & Running the Programs

```bash
pip install -r requirements.txt
```

Run any Week 2 practice script from the repository root:

```bash
python practice/linear_regression_housing.py
python practice/titanic_logistic_regression.py
python practice/confusion_matrix_accuracy.py
python practice/model_comparison_dt_knn.py
python practice/decision_tree_tuning.py
python practice/random_forest_comparison.py
```

Run the Mini Project 2 Jupyter notebook:

```bash
cd mini_project/house_price_prediction
jupyter notebook house_price_prediction.ipynb
```

---

## 10. Key Learnings

- **Bias–Variance Trade-off in Action**: Tuning `max_depth` on a Decision Tree clearly demonstrates how unconstrained trees memorize training noise (`98.60%` train vs. `72.07%` test), while pruning at `max_depth=3` achieves `80.45%` test accuracy.
- **Why Feature Scaling Matters**: Distance-based models like KNN and gradient-based models like Logistic Regression benefit directly from `StandardScaler`, whereas tree-based models are invariant to monotonic scaling.
- **Evaluating Beyond One Metric**: Using $R^2$, RMSE, and MAE together on housing prices—and Confusion Matrices alongside Precision, Recall, and F1 on Titanic—provides a much clearer picture than a single score alone.
