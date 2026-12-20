import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_dashboard  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("dash") / "index.html"
    payload = build_dashboard.build(ROOT / "data/raw/orders.csv.gz", ROOT / "dashboard/template.html", out)
    return payload, out.read_text(encoding="utf-8")


def test_summary_rows_add_up_to_the_raw_totals(built):
    payload, _ = built
    assert sum(r[4] for r in payload["rows"]) == 43379
    assert sum(r[5] for r in payload["rows"]) == 7864
    assert payload["totals"] == {"orders": 43379, "late": 7864}


def test_late_never_exceeds_orders_and_indexes_are_valid(built):
    payload, _ = built
    dims = payload["dims"]
    for year, c, m, g, n, late in payload["rows"]:
        assert 2016 <= year <= 2024
        assert 0 <= late <= n and n > 0
        assert c < len(dims["country"]) and m < len(dims["mode"]) and g < len(dims["category"])


def test_year_totals_match_the_late_rates_in_the_readme(built):
    payload, _ = built
    by_year = {}
    for year, _, _, _, n, late in payload["rows"]:
        a = by_year.setdefault(year, [0, 0])
        a[0] += n
        a[1] += late
    assert round(by_year[2016][1] / by_year[2016][0], 3) == 0.720
    assert round(by_year[2023][1] / by_year[2023][0], 3) == 0.078


def test_page_embeds_only_summary_data(built):
    _, html = built
    embedded = re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1)
    obj = json.loads(embedded)
    assert set(obj) == {"dims", "rows", "totals"}
    assert all(len(r) == 6 for r in obj["rows"])
    assert "ROPOLine" not in html and "Product ID" not in html
    assert "/*DATA*/" not in html
