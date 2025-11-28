"""
eda.py
Exploratory Data Analysis utilities (saves figures and calls plt.show()).
"""

import matplotlib.pyplot as plt
import os
import pandas as pd


def _ensure_dir(path: str):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def plot_series(df: pd.DataFrame, target_col: str = "Sales", out_path: str = "figures/eda_trend.png"):
    if target_col not in df.columns:
        print(f"[WARN] {target_col} not in dataframe; skipping series plot.")
        return
    _ensure_dir(out_path)
    plt.figure(figsize=(12, 4))
    plt.plot(df.index, df[target_col], label=target_col)
    plt.title(f"{target_col} over time")
    plt.xlabel("Date")
    plt.ylabel(target_col)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


def plot_histograms(df: pd.DataFrame, numeric_cols: list, out_path: str = "figures/eda_histograms.png"):
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    if len(numeric_cols) == 0:
        print("[WARN] No numeric columns for histograms.")
        return
    _ensure_dir(out_path)
    n = len(numeric_cols)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    plt.figure(figsize=(4 * cols, 3 * rows))
    for i, c in enumerate(numeric_cols, 1):
        plt.subplot(rows, cols, i)
        df[c].dropna().hist(bins=40)
        plt.title(c)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


def run_eda(df: pd.DataFrame, target_col: str = "Sales", numeric_cols: list = None):
    print("Running EDA...")
    if numeric_cols is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    plot_series(df, target_col)
    plot_histograms(df, numeric_cols)
    _ensure_dir("figures/eda_summary.csv")
    df.describe(include="all").to_csv("figures/eda_summary.csv")
    print("EDA completed. Figures & summary saved to figures/")
