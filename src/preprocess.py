"""
preprocess.py
Time-aware train/val/test split and preprocessing pipeline builder.
"""

from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def temporal_train_val_test_split(df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    n_test = int(np.ceil(n * test_size))
    n_val = int(np.ceil(n * val_size))
    n_train = n - n_val - n_test
    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train:n_train + n_val].copy()
    test = df.iloc[n_train + n_val:].copy()
    return train, val, test


def build_preprocessor(feature_cols: List[str], categorical: List[str], numeric: List[str]):
    """
    Build ColumnTransformer with numeric imputer+scaler and categorical imputer+one-hot.
    Use sparse_output=False for compatibility with sklearn >=1.4.
    """
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scale", StandardScaler())
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical)
    ], remainder="drop", verbose_feature_names_out=False)
    return preprocessor
