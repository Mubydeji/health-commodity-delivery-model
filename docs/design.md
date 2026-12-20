# Design notes

## Question
Can the chance that an order line arrives late be estimated when the order is entered?

## Target
`late = 1` when the line status is "Delivered - Late". Early and on-time lines are `0`.
The file's own on-time flag (`On Time (OTD)`) counts early deliveries as misses (9,320 lines),
so it is not used. 17 lines with no status yet are dropped. Result: 43,379 lines, 7,864 late.

## Features
Order facts: columns set when the order is entered or agreed: country, task order, product category,
transport mode, order type, fulfilment method, funding, framework contract, incoterms, unit of
measure, estimated lead time, price, quantity, and three date values (month of entry, days from
entry to requested date, days from entry to agreed date).

Left out on purpose: every stage duration, every actual date, revised dates, the on-time flags,
the delivery status and the shipment counts. They describe what happened after the order.

One assumption: the agreed delivery date is set at or near order entry. The file does not say.
The experiment is repeated without it (see `late/with_history_without_agreed_gap` in `outputs/metrics.json`).

## Recent history
For each order, the late rate of lines already delivered before the order date: all lines (90 days),
by country (180), country and transport mode (180), product category (180) and product (365). A rate
is empty when fewer than 10 lines count. The count is also a feature. Tests check that a line
delivered on or after the order date never counts, and that flipping later outcomes changes nothing.

## Severe delay
`late_severe = 1` when the line is marked late and arrived more than 30 days after the agreed date.
The file does not say which date its own status uses, and some agreed dates are clearly wrong
(differences of thousands of days), so no other delay measure is used.

## Split
| Part | Order years | Use |
|---|---|---|
| train | 2016 to 2020 | fit |
| validation | 2021 | pick settings |
| test | 2022 to 2023 | scored once, after refitting on 2016 to 2021 |
| left out | 2024 | only 371 lines, and only those already delivered (late rate 2.2%) |

The late rate is not steady over time (72% in 2016, 36% in 2017, 14% in 2018, then 7 to 11%),
so a random split would hide the problem. Training from 2018 is run as a second check.

## Baseline
Late rate by country and product category from the training years, pulled toward the country
rate (then the overall rate) by 10 pseudo-orders so small groups stay stable.

## Model
scikit-learn `HistGradientBoostingClassifier`, 16 settings tried on 2021 and chosen by PR-AUC. The history version uses the same grid.
Categories keep the 50 most common values per column; the rest become "other".

## Metrics
PR-AUC (compare with the late rate, 9.1% in test), ROC-AUC, Brier score (lower is better), and a
calibration plot.
