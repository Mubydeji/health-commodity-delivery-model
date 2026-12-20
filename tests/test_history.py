import numpy as np
import pandas as pd

from delivery_model import data


def frame(rows):
    df = pd.DataFrame(rows, columns=["Order Entry Date", "done_date", "late"])
    for col in ["Order Entry Date", "done_date"]:
        df[col] = pd.to_datetime(df[col])
    df["Country"] = "A"
    df["Transportation Mode"] = "Air"
    df["Product Category"] = "P"
    df["Product ID"] = 1
    return df


def history(df):
    return data.add_history(df)


def test_only_lines_delivered_before_entry_count(monkeypatch):
    monkeypatch.setattr(data, "MIN_HISTORY", 2)
    rows = [("2020-01-01", f"2020-01-{d:02d}", d % 2) for d in range(2, 12)]  # deliveries 2 to 11 Jan
    rows.append(("2020-01-06", "2020-02-01", 1))  # the order under test
    out = history(frame(rows))
    probe = out.iloc[-1]
    # Lines delivered 2, 3, 4, 5 Jan are before 6 Jan. Their late flags are 0, 1, 0, 1.
    assert probe["hist_country_180_n"] == 4
    assert probe["hist_country_180"] == 0.5


def test_line_delivered_on_entry_day_is_excluded(monkeypatch):
    monkeypatch.setattr(data, "MIN_HISTORY", 1)
    rows = [("2020-01-01", "2020-01-10", 1), ("2020-01-10", "2020-03-01", 0)]
    out = history(frame(rows))
    assert out.iloc[1]["hist_country_180_n"] == 0


def test_future_outcomes_do_not_change_history(monkeypatch):
    """Flip the outcome of every line delivered after an order's entry date. Its history must not change."""
    monkeypatch.setattr(data, "MIN_HISTORY", 3)
    rng = np.random.default_rng(1)
    n = 300
    entry = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 400, n), unit="D")
    done = entry + pd.to_timedelta(rng.integers(5, 120, n), unit="D")
    df = frame(list(zip(entry, done, rng.integers(0, 2, n), strict=True)))
    base = history(df)
    cutoff = pd.Timestamp("2020-09-01")
    changed = df.copy()
    after = changed["done_date"] >= cutoff
    changed.loc[after, "late"] = 1 - changed.loc[after, "late"]
    new = history(changed)
    early_orders = df["Order Entry Date"] < cutoff  # their history only sees lines done before the cutoff
    cols = [c for c in data.HISTORY]
    pd.testing.assert_frame_equal(base.loc[early_orders, cols], new.loc[early_orders, cols])


def test_window_drops_old_lines(monkeypatch):
    monkeypatch.setattr(data, "MIN_HISTORY", 1)
    rows = [("2019-01-01", "2019-01-05", 1), ("2020-06-01", "2020-12-01", 0)]
    out = history(frame(rows))
    assert out.iloc[1]["hist_country_180_n"] == 0  # the 2019 line is far outside 180 days


def test_rate_is_empty_below_minimum():
    rows = [("2020-01-01", "2020-01-05", 1), ("2020-02-01", "2020-03-01", 0)]
    out = history(frame(rows))
    assert np.isnan(out.iloc[1]["hist_country_180"])
    assert out.iloc[1]["hist_country_180_n"] == 1
