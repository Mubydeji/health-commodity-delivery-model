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


def fit_predict(train, other, params, features, target):
    cats = model.categories_from(train)
    gbm = model.make_gbm(features, **params).fit(model.encode_with(train, cats, features), train[target])
    return gbm, gbm.predict_proba(model.encode_with(other, cats, features))[:, 1]


def run(df, target, features, train_start=2016):
    parts = data.split(df, train_start)
    train, valid, test = parts["train"], parts["valid"], parts["test"]
    best, best_score = None, -1.0
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values, strict=True))
        _, p = fit_predict(train, valid, params, features, target)
        score = model.scores(valid[target], p)["pr_auc"]
        if score > best_score:
            best, best_score = params, score

    # Refit on train plus validation years, then score the untouched test years.
    full = df.loc[train.index.union(valid.index)]
    _, p_gbm = fit_predict(full, test, best, features, target)
    p_base = model.RateBaseline(target=target).fit(full).predict_proba(test)
    p_flat = [full[target].mean()] * len(test)
    p_trail = model.trailing_rate(test)
    y = test[target]
    result = {
        "best_params": best,
        "n_train": len(train),
        "n_test": len(test),
        "test": {
            "model": model.scores(y, p_gbm),
            "country_product_baseline": model.scores(y, p_base),
            "trailing_country_rate": model.scores(y, p_trail),
            "flat_rate": {"brier": model.scores(y, p_flat)["brier"]},
        },
    }
    return result, test, {"model": p_gbm, "base": p_base, "trail": p_trail}


def main():
    raw = data.add_features(data.add_target(data.load(str(ROOT / "data/raw/orders.csv.gz"))))
    df = data.add_history(raw)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)

    v1, v2 = data.FEATURES, data.FEATURES_V2
    no_agreed = [f for f in v2 if f != "agreed_gap_days"]
    metrics = {
        "late_rate_by_year": {str(y): round(float(v), 4) for y, v in df.groupby("order_year")["late"].mean().items()},
        "censored_2024_late_rate": float(df[df["order_year"] == 2024]["late"].mean()),
    }
    preds = {}
    for target in ("late", "late_severe"):
        for label, feats in (("order_features", v1), ("with_history", v2)):
            res, test, p = run(df, target, feats)
            metrics[f"{target}/{label}"] = res
            preds[(target, label)] = (test, p)
    metrics["late/with_history_train_from_2018"] = run(df, "late", v2, 2018)[0]
    metrics["late/with_history_without_agreed_gap"] = run(df, "late", no_agreed)[0]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")

    test, p2 = preds[("late", "with_history")]
    _, p1 = preds[("late", "order_features")]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 0.4], [0, 0.4], color="#888", lw=1, label="Perfect")
    series = (
        (p1["model"], "Boosting, order facts only", "#7a9cc6"),
        (p2["model"], "Boosting, with recent history", "#1f5fa8"),
        (p2["trail"], "Trailing country rate", "#c76b00"),
    )
    for p, label, colour in series:
        x, y = model.calibration_points(test["late"], p)
        ax.plot(x, y, marker="o", color=colour, label=label)
    ax.set_xlabel("Predicted chance of late delivery")
    ax.set_ylabel("Share actually late")
    ax.set_title("Calibration on 2022 to 2023 orders")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlim(0, 0.4)
    ax.set_ylim(0, 0.4)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=130, metadata={"Software": ""})

    for key, val in metrics.items():
        if isinstance(val, dict) and "test" in val:
            t = val["test"]
            print(key, {k: {m: round(x, 4) for m, x in v.items()} for k, v in t.items()})


if __name__ == "__main__":
    main()
