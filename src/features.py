"""
features.py
Calendar, lag and rolling features for daily sales series.
"""

from typing import List
import pandas as pd
import numpy as np


def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = df.index
    df["day_of_week"] = idx.dayofweek
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    df["month"] = idx.month
    # pandas 2.0+ provides isocalendar()
    df["week_of_year"] = idx.isocalendar().week.astype(int)
    df["is_month_start"] = idx.is_month_start.astype(int)
    df["is_month_end"] = idx.is_month_end.astype(int)
    return df


def create_lag_features(df: pd.DataFrame, target_col: str = "Sales", lags: List[int] = [1, 7, 14]) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    return df


def create_rolling_features(df: pd.DataFrame, target_col: str = "Sales", windows: List[int] = [7, 14, 28]) -> pd.DataFrame:
    df = df.copy()
    shifted = df[target_col].shift(1)  # use past values only
    for w in windows:
        df[f"{target_col}_roll_mean_{w}"] = shifted.rolling(window=w, min_periods=1).mean()
        df[f"{target_col}_roll_std_{w}"] = shifted.rolling(window=w, min_periods=1).std().fillna(0)
        df[f"{target_col}_roll_median_{w}"] = shifted.rolling(window=w, min_periods=1).median()
    return df


def build_features(df: pd.DataFrame,
                   target_col: str = "Sales",
                   lags: List[int] = [1, 7, 14],
                   windows: List[int] = [7, 14, 28]) -> pd.DataFrame:
    df = create_calendar_features(df)
    df = create_lag_features(df, target_col=target_col, lags=lags)
    df = create_rolling_features(df, target_col=target_col, windows=windows)
    return df


def drop_initial_na_rows(df: pd.DataFrame, required_features: List[str]) -> pd.DataFrame:
    return df.dropna(subset=required_features)
