"""
baselines.py
Naive lag baseline and Ridge baseline.
"""

from typing import Dict
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def _rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def naive_lag_predict(train_y: pd.Series, val_y: pd.Series, horizon: int = 1) -> Dict[str, float]:
    """
    Predict each val point using the (train+val).shift(horizon) value.
    Fill initial NaNs with train mean.
    """
    all_y = pd.concat([train_y, val_y])
    preds = all_y.shift(horizon).loc[val_y.index]
    if preds.isnull().any():
        preds = preds.fillna(train_y.mean())
    mae = float(mean_absolute_error(val_y, preds))
    rmse = _rmse(val_y, preds)
    r2 = float(r2_score(val_y, preds))
    return {"mae": mae, "rmse": rmse, "r2": r2, "preds": preds}


def ridge_baseline(X_train, y_train, X_val, y_val, alpha: float = 1.0):
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    mae = float(mean_absolute_error(y_val, preds))
    rmse = _rmse(y_val, preds)
    r2 = float(r2_score(y_val, preds))
    return {"mae": mae, "rmse": rmse, "r2": r2, "model": model, "preds": preds}
