"""Load the order file, define the target, and build features known when an order is entered."""

from __future__ import annotations

import numpy as np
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

# Recent-history features (see add_history). Each uses only lines delivered before the order date.
HISTORY_SPECS = [
    # (name, group columns, window in days)
    ("hist_all_90", [], 90),
    ("hist_country_180", ["Country"], 180),
    ("hist_country_mode_180", ["Country", "Transportation Mode"], 180),
    ("hist_prodcat_180", ["Product Category"], 180),
    ("hist_product_365", ["Product ID"], 365),
]
MIN_HISTORY = 10
HISTORY = [f"{n}{suffix}" for n, _, _ in HISTORY_SPECS for suffix in ("", "_n")]
FEATURES_V2 = FEATURES + HISTORY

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
    out["done_date"] = pd.to_datetime(out["Latest Actual Delivery Date"], format=DATE_FORMAT, errors="coerce")
    days = (out["done_date"] - out["Agreed Delivery Date"]).dt.days
    # Severe: marked late and more than 30 days after the agreed date.
    out["late_severe"] = ((out["late"] == 1) & (days > 30)).astype(int)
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


def _tuple(key):
    return key if isinstance(key, tuple) else (key,)


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add trailing late rates that use only lines already delivered before each order's entry date.

    For an order entered on day t, a line counts only if its actual delivery date is before t,
    so its outcome was known on day t. Rates are left empty when fewer than MIN_HISTORY lines count.
    """
    out = df.copy()
    keys = [c for c in {k for _, cols, _ in HISTORY_SPECS for k in cols}]
    pool = out[["done_date", "late", *keys]].dropna(subset=["done_date"])
    for name, cols, window in HISTORY_SPECS:
        rate = np.full(len(out), np.nan)
        count = np.zeros(len(out))
        pool_groups = {_tuple(k): g.sort_values("done_date") for k, g in (pool.groupby(cols) if cols else [((), pool)])}
        order_groups = out.groupby(cols).indices if cols else {(): np.arange(len(out))}
        for key, idx in order_groups.items():
            g = pool_groups.get(_tuple(key))
            if g is None:
                continue
            dates = g["done_date"].to_numpy()
            cum = np.concatenate([[0], np.cumsum(g["late"].to_numpy())])
            entry = out["Order Entry Date"].to_numpy()[idx]
            hi = np.searchsorted(dates, entry, side="left")  # delivered strictly before entry
            lo = np.searchsorted(dates, entry - np.timedelta64(window, "D"), side="left")
            n = hi - lo
            late = cum[hi] - cum[lo]
            ok = n >= MIN_HISTORY
            r = np.full(len(idx), np.nan)
            r[ok] = late[ok] / n[ok]
            rate[idx] = r
            count[idx] = n
        out[name] = rate
        out[f"{name}_n"] = count
    return out
