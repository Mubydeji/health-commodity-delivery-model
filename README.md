# Health commodity delivery model

[![CI](https://github.com/Mubydeji/health-commodity-delivery-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Mubydeji/health-commodity-delivery-model/actions/workflows/ci.yml)

Can we estimate, when an order is entered, whether a health commodity shipment will arrive late?
This project tests that on 43,379 real order lines (2016 to 2024) from the USAID Global Health
Supply Chain program, using only facts known at order time and a split by order date.

**Result: a small gain in ranking, no reliable gain in calibrated probabilities.**
The model ranks late orders better than a country and product baseline, but the signal is weak
(ROC-AUC 0.60) and it does not beat a flat late rate from recent years on Brier score.

## Results (test: orders entered 2022 to 2023, 8,747 lines, 9.1% late)

| | PR-AUC | ROC-AUC | Brier (lower is better) |
|---|---|---|---|
| Gradient boosting | 0.133 | 0.596 | 0.0855 |
| Country and product rate baseline | 0.099 | 0.514 | 0.1013 |
| Same late rate for every order (2016 to 2021) | 0.091 | 0.500 | 0.0961 |

A model with no skill scores a PR-AUC equal to the late rate, 0.091.

Checks:

| Check | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Train from 2018 instead of 2016: model | 0.132 | 0.618 | 0.0874 |
| Train from 2018: baseline | 0.123 | 0.569 | 0.0858 |
| Train from 2018: same rate for every order | 0.091 | 0.500 | 0.0832 |
| Model without the agreed-date gap | 0.142 | 0.606 | 0.0847 |

What this says:

- The model finds some order-time signal. PR-AUC is about 46% above the late rate.
- The signal is small. ROC-AUC near 0.6 is not enough to act on one order.
- The late rate fell from 72% (2016) to 7 to 11% (2019 to 2023). A single late rate from 2018 on gives a lower Brier score than the model. The baseline improves a lot when training starts in 2018 (Brier 0.1013 to 0.0858), so the early years hurt it more than they hurt the model.
- The model predicts up to 28% for its riskiest orders, and about 14% of them are late (see `outputs/calibration.png`). It over-states risk at the top.
- Dropping the agreed-date gap does not hurt the score, so the result does not depend on that assumption.

![Calibration](outputs/calibration.png)

## Method

Full notes are in [docs/design.md](docs/design.md). In short:

- **Target:** the line is late (status "Delivered - Late"). The file's own on-time flag counts early deliveries as misses, so it is not used.
- **Features:** only values set when the order is entered or agreed. Stage durations, actual dates, revised dates and on-time flags are excluded, and a test scrambles them to prove the features do not change.
- **Split:** train 2016 to 2020, choose settings on 2021, test on 2022 to 2023. 2024 is left out: only orders already delivered are in the file, so its late rate (2.2%) is too low.
- **Baseline:** late rate by country and product category, with fallbacks.
- **Model:** scikit-learn gradient boosting, 16 settings tried on 2021.

## Data

USAID GHSC-PSM Health Commodity Delivery Dataset ([catalog entry](https://catalog.data.gov/dataset/usaid-ghsc-psm-health-commodity-delivery-dataset)).
The USAID data portal no longer resolves. This project uses the copy saved by the Internet Archive on
29 January 2025. The full file (43,396 rows, 104 columns) is checked against a fixed SHA-256 checksum by
`scripts/prepare_raw.py`, which keeps 25 columns and writes `data/raw/orders.csv.gz` (1.4 MB). The manual
workflow `Fetch data` does this on GitHub. I have not checked the dataset's licence terms; the catalog page
lists it as public data.

## Run it

```
make test         # lint and 12 tests
make experiment   # fits the models, writes outputs/metrics.json and outputs/calibration.png
```

Python 3.12 in CI. Versions are pinned in `requirements.lock`.

## Limits

- One dataset. Results may not hold for other programs or years.
- Order lines are not independent (one order can have many lines), so the test scores are less certain than the line count suggests. No confidence intervals are given.
- The agreed delivery date may be set after order entry. The file does not say. The check above shows the result does not rely on it.
- Settings were chosen on one year (2021). A different year could pick different settings.
- Metrics change a little between library versions and machines, so the CI run only checks that the experiment finishes.
- No feature importance or fairness analysis. Country is a feature, so the model may treat countries differently for reasons the data does not explain.
