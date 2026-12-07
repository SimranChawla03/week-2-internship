"""
Shared preprocessing helper for Week 2 Titanic classification scripts.
Loads raw Titanic data, cleans missing values, engineers basic features,
encodes categorical columns, and returns a stratified train-test split.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


def prepare_titanic_data(test_size: float = 0.2, random_state: int = 42):
    """Load, preprocess, and split the Titanic dataset for classification."""
    data_path = Path(__file__).resolve().parent / "data" / "titanic.csv"
    df = pd.read_csv(data_path)

    # Engineer simple domain features before dropping raw columns
    df["Has_Cabin"] = df["Cabin"].notnull().astype(int)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Impute missing Age with grouped median by (Pclass, Sex), fallback to overall median
    group_medians = df.groupby(["Pclass", "Sex"])["Age"].transform("median")
    df["Age"] = df["Age"].fillna(group_medians).fillna(df["Age"].median())

    # Impute missing Embarked with mode ('S')
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Drop sparse/identifier text columns
    df = df.drop(columns=["Cabin", "PassengerId", "Name", "Ticket"])

    # Encode binary Sex column (female -> 0, male -> 1)
    df["Sex"] = LabelEncoder().fit_transform(df["Sex"])

    # One-hot encode nominal Embarked column (C, Q, S)
    ohe = OneHotEncoder(sparse_output=False)
    embarked_arr = ohe.fit_transform(df[["Embarked"]])
    embarked_cols = ohe.get_feature_names_out(["Embarked"])
    embarked_df = pd.DataFrame(embarked_arr, columns=embarked_cols, index=df.index, dtype=int)
    df = pd.concat([df.drop(columns=["Embarked"]), embarked_df], axis=1)

    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, list(X.columns)
