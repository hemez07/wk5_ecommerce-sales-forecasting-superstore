"""
evaluate.py
Regression metrics and plotting utilities. Plots call plt.show().
"""

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd


def regression_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    # MAPE safe: ignore zero true values
    y_true_nonzero = y_true.replace(0, np.nan)
    mape = float((np.abs((y_true - y_pred) / y_true_nonzero).dropna().mean()) * 100)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE(%)": mape}


def plot_pred_vs_actual(y_true: pd.Series, y_pred: pd.Series, out_path="figures/pred_vs_actual.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(y_true.index, y_true.values, label="Actual", linewidth=2)
    plt.plot(y_pred.index, y_pred.values, label="Predicted", alpha=0.9)
    plt.legend()
    plt.title("Predicted vs Actual - Test Period")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


def plot_residuals_hist(y_true: pd.Series, y_pred: pd.Series, out_path="figures/residuals_hist.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    residuals = y_true.values - y_pred.values
    plt.figure(figsize=(8, 4))
    plt.hist(residuals, bins=40)
    plt.title("Residual Distribution")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


def plot_residuals_vs_pred(y_true: pd.Series, y_pred: pd.Series, out_path="figures/res_vs_pred.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    residuals = y_true.values - y_pred.values
    plt.figure(figsize=(8, 4))
    plt.scatter(y_pred.values, residuals, alpha=0.5)
    plt.axhline(0, color="k", linestyle="--")
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    plt.title("Residuals vs Predicted")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()
