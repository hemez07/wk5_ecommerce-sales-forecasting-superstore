"""
data_load.py

Load Superstore order CSV and aggregate to daily sales time series.
"""

from typing import Optional
import pandas as pd
import os


def load_sales_csv(path: str,
                   date_col: str = "Order Date",
                   target_col: str = "Sales",
                   freq: str = "D",
                   dayfirst: bool = False,
                   subset_filter: Optional[dict] = None) -> pd.DataFrame:
    """
    Load an order-level CSV (Superstore-style) and return a DataFrame indexed by date
    with aggregated daily sales and several safe aggregated covariates.

    Fixes included:
    - Handles missing dates (reindexed)
    - Fills NaN in Sales, Orders, Avg_Sales_Per_Order
    - Prevents downstream NaN errors in baselines and model training
    """

    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")

    # Load
    df = pd.read_csv(path, parse_dates=[date_col], dayfirst=dayfirst)
    df = df.dropna(subset=[date_col])  # remove rows with no date

    # Optional filtering (City, Segment, etc.)
    if subset_filter:
        for k, v in subset_filter.items():
            if k not in df.columns:
                raise ValueError(f"Filter column {k} not in data")
            df = df[df[k] == v].copy()

    # Ensure datetime format
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=dayfirst, errors="coerce")
    df = df.dropna(subset=[date_col])

    # Sort by date
    df = df.sort_values(date_col).reset_index(drop=True)

    # Normalize to pure date (no time)
    df["order_date"] = df[date_col].dt.normalize()

    # ---- DAILY AGGREGATION ----
    agg = df.groupby("order_date").agg(
        Sales=(target_col, "sum"),
        Orders=("Order ID", "nunique"),
        Avg_Sales_Per_Order=(target_col, "mean"),
    )

    # Index as DatetimeIndex
    agg.index = pd.DatetimeIndex(agg.index)

    # ---- FIX: REINDEX FULL DATE RANGE ----
    full_range = pd.date_range(start=agg.index.min(), end=agg.index.max(), freq=freq)
    agg = agg.reindex(full_range)

    # ---- FIX: FILL NANS ----
    # Sales missing (days with no orders)
    agg["Sales"] = agg["Sales"].fillna(agg["Sales"].median())

    # Orders missing → 0 orders that day
    agg["Orders"] = agg["Orders"].fillna(0)

    # Avg_Sales_Per_Order:
    # If no orders → define as 0 (or median). We choose 0.
    agg["Avg_Sales_Per_Order"] = agg["Avg_Sales_Per_Order"].fillna(0)

    # Rename index to date
    agg.index.name = date_col

    return agg
