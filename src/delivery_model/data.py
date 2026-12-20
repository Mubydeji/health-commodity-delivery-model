"""Load the order file, define the target, and build features known when an order is entered."""

from __future__ import annotations

import pandas as pd

DATE_FORMAT = "%A, %B %d, %Y"

# Columns the model may use. All are set when the order is entered or agreed.
CATEGORICAL = [
    "Task Order",
    "Country",
    "Order Type",
    "Fulfillment Method",
    "Transportation Mode",
    "Item Tracer Category",
    "Product Category",
    "UOM",
    "Framework Contract",
    "D365 Health Element",
    "D365 Funding Source",
    "Vendor Incoterm",
    "Destination Incoterm",
]
NUMERIC = [
    "Base Unit Multiplier",
    "Estimated Lead Time in Days",
    "Illustrative Price",
    "Ordered Quantity",
    "requested_gap_days",
    "agreed_gap_days",
    "order_month",
]
FEATURES = CATEGORICAL + NUMERIC

# Columns that describe what happened after the order. They must never be features.
FORBIDDEN = ["Latest Actual Delivery Date", "Line Delivery Status", "Status Name"]

LATE = "Delivered - Late"
FINISHED = {"Delivered - Late", "Delivered - On Time", "Delivered - Early"}


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    for col in ["Order Entry Date", "Requested Delivery Date", "Agreed Delivery Date"]:
        df[col] = pd.to_datetime(df[col], format=DATE_FORMAT, errors="coerce")
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Keep finished lines only. late = 1 when the line status is 'Delivered - Late'."""
    out = df[df["Line Delivery Status"].isin(FINISHED)].copy()
    out["late"] = (out["Line Delivery Status"] == LATE).astype(int)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    entry = out["Order Entry Date"]
    out["requested_gap_days"] = (out["Requested Delivery Date"] - entry).dt.days
    out["agreed_gap_days"] = (out["Agreed Delivery Date"] - entry).dt.days
    out["order_month"] = entry.dt.month
    out["order_year"] = entry.dt.year
    for col in CATEGORICAL:
        out[col] = out[col].astype("string").fillna("missing")
    return out


def split(df: pd.DataFrame, train_start: int = 2016) -> dict[str, pd.DataFrame]:
    """Split by order year. 2024 is left out: only orders already delivered are in the file."""
    y = df["order_year"]
    return {
        "train": df[(y >= train_start) & (y <= 2020)],
        "valid": df[y == 2021],
        "test": df[(y >= 2022) & (y <= 2023)],
        "censored_2024": df[y == 2024],
    }
