# Will a medicine delivery arrive late?

[![CI](https://github.com/Mubydeji/health-commodity-delivery-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Mubydeji/health-commodity-delivery-model/actions/workflows/ci.yml)

Can we estimate, when an order is entered, whether a health commodity shipment will arrive late?
This project tests that on 43,379 real order lines (2016 to 2024) from the USAID Global Health
Supply Chain program, using only facts known at order time and a split by order date.

**Result: what is known when an order is placed says very little about whether it will be late.**
The best model ranks late orders a little better than chance (ROC-AUC about 0.6) and is slightly
better calibrated than a single late rate. Adding recent delivery history did not help ranking.
I do not expect this data to do much better than 0.6 before an order ships.

## Results (test: orders entered 2022 to 2023, 8,747 lines, 9.1% late)

| Late delivery | PR-AUC | ROC-AUC | Brier (lower is better) |
|---|---|---|---|
| Boosting, order facts only | 0.133 | 0.596 | 0.0855 |
| Boosting, order facts and recent history | 0.130 | 0.564 | 0.0846 |
| Trailing country late rate (last 180 days) | 0.112 | 0.532 | 0.0882 |
| Country and product rate baseline | 0.099 | 0.514 | 0.1013 |
| Same late rate for every order (2016 to 2021) | 0.091 | 0.500 | 0.0961 |

A model with no skill scores a PR-AUC equal to the late rate, 0.091.

Severe delay (late and more than 30 days after the agreed date, 5.0% of test lines):

| | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Boosting, order facts only | 0.067 | 0.578 | 0.0500 |
| Boosting, order facts and recent history | 0.074 | 0.546 | 0.0489 |
| Same rate for every order | 0.050 | 0.500 | 0.0530 |

Other checks (late delivery, with recent history):

| Check | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Train from 2018 instead of 2016 | 0.132 | 0.573 | 0.0850 |
| Same, but a single late rate from 2018 for every order | 0.091 | 0.500 | 0.0832 |
| Without the agreed-date gap | 0.131 | 0.571 | 0.0852 |

What this says:

- Order-time facts give a real but small signal. PR-AUC is about 46% above the late rate. ROC-AUC near 0.6 is too low to act on a single order.
- Recent history (trailing late rates by country, transport mode, product category and product) did not improve ranking. It lowered Brier score by 0.001.
- Severe delay is no easier to predict than late delivery.
- The late rate fell from 72% (2016) to 7 to 11% (2019 to 2023). When training starts in 2018, a single late rate for every order gives a lower Brier score (0.0832) than the model trained from 2018 (0.0850). In plain terms: for probabilities, a flat recent rate is hard to beat.
- The likely reason: lateness mostly comes from steps after the order is entered (approval, sourcing, manufacture, shipping), and those columns are excluded on purpose. This is a reading of the result, not something I tested.
- Dropping the agreed-date gap changes little, so the result does not depend on that assumption.

![Calibration](outputs/calibration.png)

## Method

Full notes are in [docs/design.md](docs/design.md). In short:

- **Target:** the line is late (status "Delivered - Late"). The file's own on-time flag counts early deliveries as misses, so it is not used.
- **Features:** only values set when the order is entered or agreed, plus trailing late rates built from lines already delivered before the order date (a test flips later outcomes and checks the history does not change). Stage durations, actual dates, revised dates and on-time flags are excluded, and a test scrambles them to prove the features do not change.
- **Split:** train 2016 to 2020, choose settings on 2021, test on 2022 to 2023. 2024 is left out: only orders already delivered are in the file, so its late rate (2.2%) is too low.
- **Baseline:** late rate by country and product category, with fallbacks.
- **Model:** scikit-learn gradient boosting, 16 settings tried on 2021. I ran the history version once and did not tune further against the test years.

## Dashboard

An interactive page shows the late rate by year, country, transport mode and product category, with filters.
It is built from counts only (4,078 summary rows), not individual orders.
Live at [mubydeji.github.io/delivery-dashboard](https://mubydeji.github.io/delivery-dashboard/).

```
python scripts/build_dashboard.py --out dashboard/index.html
```

Tests check that the summary adds up to the raw totals (43,379 order lines, 7,864 late) and that the page holds no order-level fields.
The page opens on 2019 to 2023 because the late rate fell from 72% in 2016 to a steadier 7 to 11% after 2018, and mixing the two periods misleads.

## Data

USAID GHSC-PSM Health Commodity Delivery Dataset ([catalog entry](https://catalog.data.gov/dataset/usaid-ghsc-psm-health-commodity-delivery-dataset)).
The USAID data portal no longer resolves. This project uses the copy saved by the Internet Archive on
29 January 2025. The full file (43,396 rows, 104 columns) is checked against a fixed SHA-256 checksum by
`scripts/prepare_raw.py`, which keeps 25 columns and writes `data/raw/orders.csv.gz` (1.4 MB). The manual
workflow `Fetch data` does this on GitHub. I have not checked the dataset's licence terms; the catalog page
lists it as public data.

## Run it

```
make test         # lint and 21 tests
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
