"""Build the dashboard page: sum the orders into a small table and write one HTML file.

The page holds only counts by year, country, transport mode and product category.
It never holds a single order line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from delivery_model import data  # noqa: E402

MARKER = "/*DATA*/null/*END*/"


def summary(df) -> dict:
    keys = ["order_year", "Country", "Transportation Mode", "Product Category"]
    grouped = df.groupby(keys)["late"].agg(["size", "sum"]).reset_index()
    dims = {
        "country": sorted(df["Country"].unique()),
        "mode": sorted(df["Transportation Mode"].unique()),
        "category": sorted(df["Product Category"].unique()),
    }
    index = {k: {v: i for i, v in enumerate(vals)} for k, vals in dims.items()}
    rows = [
        [
            int(r.order_year),
            index["country"][r.Country],
            index["mode"][r["Transportation Mode"]],
            index["category"][r["Product Category"]],
            int(r["size"]),
            int(r["sum"]),
        ]
        for _, r in grouped.iterrows()
    ]
    return {
        "dims": dims,
        "rows": rows,
        "totals": {"orders": int(len(df)), "late": int(df["late"].sum())},
    }


def build(raw_path: Path, template: Path, out: Path) -> dict:
    df = data.add_features(data.add_target(data.load(str(raw_path))))
    payload = summary(df)
    html = template.read_text(encoding="utf-8")
    if MARKER not in html:
        sys.exit("The template has no data marker.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace(MARKER, json.dumps(payload, separators=(",", ":"))), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/orders.csv.gz")
    parser.add_argument("--template", type=Path, default=ROOT / "dashboard/template.html")
    parser.add_argument("--out", type=Path, default=ROOT / "dashboard/index.html")
    args = parser.parse_args()
    payload = build(args.raw, args.template, args.out)
    print(f"Wrote {args.out}: {len(payload['rows'])} summary rows, {payload['totals']}")


if __name__ == "__main__":
    main()
