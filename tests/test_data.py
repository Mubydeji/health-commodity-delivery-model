import hashlib
from pathlib import Path

import pandas as pd
import pytest

from delivery_model import data, model

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def df():
    return data.add_features(data.add_target(data.load(str(ROOT / "data/raw/orders.csv.gz"))))


def test_file_is_the_one_checked_in_the_fetch_step():
    raw = data.load(str(ROOT / "data/raw/orders.csv.gz"))
    assert len(raw) == 43396
    assert raw["Order Entry Date"].notna().all()


def test_target_counts(df):
    assert len(df) == 43379  # 17 lines have no delivery status yet
    assert int(df["late"].sum()) == 7864
    assert (df["late_severe"] <= df["late"]).all()
    assert 0 < df["late_severe"].sum() < df["late"].sum()


def test_early_delivery_is_not_late(df):
    early = df[df["Line Delivery Status"] == "Delivered - Early"]
    assert len(early) > 0
    assert early["late"].eq(0).all()


def test_no_forbidden_column_is_a_feature():
    assert not set(data.FEATURES_V2) & set(data.FORBIDDEN)
    assert "done_date" not in data.FEATURES_V2
    assert "late_severe" not in data.FEATURES_V2
    assert "late" not in data.FEATURES
    assert "order_year" not in data.FEATURES


def test_features_ignore_post_order_columns(df):
    """Scramble every after-the-order column. The feature table must not change."""
    raw = df.drop(columns=["late", "order_year"]).copy()
    shuffled = raw.copy()
    shuffled["Latest Actual Delivery Date"] = pd.Timestamp("2030-01-01")
    shuffled["Line Delivery Status"] = "Delivered - Late"
    shuffled["Status Name"] = "x"
    a = data.add_features(raw)[data.FEATURES]
    b = data.add_features(shuffled)[data.FEATURES]
    pd.testing.assert_frame_equal(a, b)


def test_split_is_in_time_order_and_does_not_overlap(df):
    parts = data.split(df)
    train, valid, test = parts["train"], parts["valid"], parts["test"]
    assert train["Order Entry Date"].max() < valid["Order Entry Date"].min()
    assert valid["Order Entry Date"].max() < test["Order Entry Date"].min()
    assert not (set(train.index) & set(valid.index)) and not (set(valid.index) & set(test.index))
    assert test["order_year"].between(2022, 2023).all()


def test_2024_is_kept_out_of_evaluation(df):
    parts = data.split(df)
    assert (parts["censored_2024"]["order_year"] == 2024).all()
    for name in ("train", "valid", "test"):
        assert (parts[name]["order_year"] != 2024).all()


def test_baseline_falls_back_for_unseen_country(df):
    train = data.split(df)["train"]
    base = model.RateBaseline().fit(train)
    probe = train.head(2).copy()
    probe["Country"] = "Atlantis"
    assert base.predict_proba(probe) == pytest.approx([base.overall] * 2)


def test_baseline_rates_are_probabilities(df):
    train = data.split(df)["train"]
    p = model.RateBaseline().fit(train).predict_proba(data.split(df)["test"])
    assert ((p >= 0) & (p <= 1)).all()


def test_unseen_categories_become_other(df):
    train = data.split(df)["train"]
    cats = model.categories_from(train)
    probe = df.head(3).copy()
    probe["Country"] = "Atlantis"
    x = model.encode_with(probe, cats)
    assert (x["Country"].astype(str) == "other").all()


def test_model_is_repeatable(df):
    parts = data.split(df)
    train, test = parts["train"].head(3000), parts["valid"].head(500)
    cats = model.categories_from(train)
    runs = []
    for _ in range(2):
        gbm = model.make_gbm(max_iter=30, max_depth=3).fit(model.encode_with(train, cats), train["late"])
        runs.append(gbm.predict_proba(model.encode_with(test, cats))[:, 1])
    assert (runs[0] == runs[1]).all()


def test_trimmed_file_is_unchanged():
    digest = hashlib.sha256((ROOT / "data/raw/orders.csv.gz").read_bytes()).hexdigest()
    assert digest == "8b2b7c8cf46f3fcc1fe64fdf967ef7b5d9c37704adbb87e8d11ff7fa6908c739"
