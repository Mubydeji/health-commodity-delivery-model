"""Baseline and gradient boosting model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .data import CATEGORICAL, FEATURES

SEED = 20260101


class RateBaseline:
    """Late rate by country and product category, with fallbacks to country, then to all orders.

    Each group rate is pulled toward its parent rate by `k` pseudo-orders, so small groups
    do not give extreme values.
    """

    def __init__(self, k: float = 10.0):
        self.k = k

    def fit(self, df: pd.DataFrame) -> RateBaseline:
        self.overall = df["late"].mean()
        self.country = self._rates(df, ["Country"], {}, self.overall)
        self.pair = self._rates(df, ["Country", "Product Category"], self.country, self.overall)
        return self

    def _rates(self, df, keys, parent, fallback):
        g = df.groupby(keys)["late"].agg(["sum", "count"])
        rates = {}
        for idx, row in g.iterrows():
            p = parent.get(idx[0] if isinstance(idx, tuple) else idx, fallback) if parent else fallback
            rates[idx] = (row["sum"] + self.k * p) / (row["count"] + self.k)
        return rates

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        out = []
        for c, p in zip(df["Country"], df["Product Category"], strict=True):
            fallback = self.country.get(c, self.overall)
            out.append(self.pair.get((c, p), fallback))
        return np.array(out)


def make_gbm(**params) -> HistGradientBoostingClassifier:
    cat_mask = [c in CATEGORICAL for c in FEATURES]
    return HistGradientBoostingClassifier(
        categorical_features=cat_mask, random_state=SEED, early_stopping=False, **params
    )


def encode(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURES].copy()
    for c in CATEGORICAL:
        x[c] = x[c].astype("category")
    return x


MAX_LEVELS = 50


def categories_from(train: pd.DataFrame) -> dict[str, list[str]]:
    """The most common values in each column. Everything else becomes 'other'."""
    cats = {}
    for c in CATEGORICAL:
        top = train[c].value_counts().head(MAX_LEVELS).index.tolist()
        cats[c] = sorted({*top, "other"})
    return cats


def encode_with(df: pd.DataFrame, cats: dict[str, list[str]]) -> pd.DataFrame:
    """Use the training categories. Values not seen in training become "other", as in real use."""
    x = df[FEATURES].copy()
    for c in CATEGORICAL:
        known = set(cats[c])
        x[c] = pd.Categorical(x[c].where(x[c].isin(known), "other"), categories=cats[c])
    return x


def scores(y, p) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "base_rate": float(np.mean(y)),
    }


def calibration_points(y, p, bins: int = 8):
    frac, mean = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return mean, frac
