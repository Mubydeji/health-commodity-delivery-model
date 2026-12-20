"""Train, tune on 2021, test on 2022 to 2023, and write outputs/."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from delivery_model import data, model  # noqa: E402

GRID = {
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 6],
    "max_iter": [100, 300],
    "min_samples_leaf": [20, 100],
}


def fit_predict(train, valid_or_test, params):
    cats = model.categories_from(train)
    gbm = model.make_gbm(**params).fit(model.encode_with(train, cats), train["late"])
    return gbm, gbm.predict_proba(model.encode_with(valid_or_test, cats))[:, 1]


def run(train_start: int, df):
    parts = data.split(df, train_start)
    train, valid, test = parts["train"], parts["valid"], parts["test"]

    base = model.RateBaseline().fit(train)
    best, best_score = None, -1.0
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values, strict=True))
        _, p = fit_predict(train, valid, params)
        s = model.scores(valid["late"], p)["pr_auc"]
        if s > best_score:
            best, best_score = params, s

    # Refit on train plus validation years, then score the untouched test years.
    full = df.loc[train.index.union(valid.index)]
    gbm_full, p_gbm = fit_predict(full, test, best)
    base_full = model.RateBaseline().fit(full)
    p_base = base_full.predict_proba(test)
    p_flat = [full["late"].mean()] * len(test)

    result = {
        "train_start_year": train_start,
        "best_params": best,
        "valid_pr_auc_best": best_score,
        "valid_pr_auc_baseline": model.scores(valid["late"], base.predict_proba(valid))["pr_auc"],
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
        "test": {
            "model": model.scores(test["late"], p_gbm),
            "baseline": model.scores(test["late"], p_base),
            "flat_rate": {"brier": model.scores(test["late"], p_flat)["brier"]},
        },
        "by_year": {},
    }
    for year in (2022, 2023):
        m = test["order_year"] == year
        result["by_year"][str(year)] = {
            "n": int(m.sum()),
            "model": model.scores(test.loc[m, "late"], p_gbm[m.to_numpy()]),
            "baseline": model.scores(test.loc[m, "late"], p_base[m.to_numpy()]),
        }
    return result, test, p_gbm, p_base, full, gbm_full


def ablation(df):
    """Drop the agreed-date gap, in case that date is set after the order is entered."""
    keep = [f for f in data.FEATURES if f != "agreed_gap_days"]
    orig = list(data.FEATURES)
    model.FEATURES[:] = keep
    data.FEATURES[:] = keep
    try:
        res, *_ = run(2016, df)
    finally:
        model.FEATURES[:] = orig
        data.FEATURES[:] = orig
    return res["test"]["model"]


def main():
    df = data.add_features(data.add_target(data.load(str(ROOT / "data/raw/orders.csv.gz"))))
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)

    res16, test, p_gbm, p_base, _, _ = run(2016, df)
    res18, *_ = run(2018, df)
    res16["ablation_without_agreed_gap"] = ablation(df)
    res16["train_from_2018"] = res18["test"]
    res16["censored_2024_rate"] = float(df[df["order_year"] == 2024]["late"].mean())
    res16["late_rate_by_year"] = {
        str(y): round(float(v), 4) for y, v in df.groupby("order_year")["late"].mean().items()
    }
    (out / "metrics.json").write_text(json.dumps(res16, indent=2, sort_keys=True) + "\n")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 0.4], [0, 0.4], color="#888", lw=1, label="Perfect")
    for p, label, colour in ((p_gbm, "Gradient boosting", "#1f5fa8"), (p_base, "Rate baseline", "#c76b00")):
        x, y = model.calibration_points(test["late"], p)
        ax.plot(x, y, marker="o", color=colour, label=label)
    ax.set_xlabel("Predicted chance of late delivery")
    ax.set_ylabel("Share actually late")
    ax.set_title("Calibration on 2022 to 2023 orders")
    ax.legend(frameon=False)
    ax.set_xlim(0, 0.4)
    ax.set_ylim(0, 0.4)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=130, metadata={"Software": ""})
    print(json.dumps(res16, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
