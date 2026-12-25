"""Every number in the paper, compared with the results of this code after rounding.

A tolerance is given where the published interval came from recordings read in another order, which
changes the draws of the bootstrap but not the estimate.
"""

import csv
import json
import re

import pytest

from remnant import config

ROWS = [
    row
    for path in sorted((config.METADATA / "paper_values").glob("*.csv"))
    for row in csv.DictReader(open(path, newline=""))
]


def numbers(text):
    return re.findall(r"(?<![\d.])-?\d+(?:\.\d+)?", text)


def computed(row):
    path = config.RESULTS / f"{row['file']}.json"
    if not path.exists():
        pytest.skip(f"{path.name} has not been computed")
    result = json.loads(path.read_text())
    for key in row["entry"].split("/"):
        result = result[int(key)] if isinstance(result, list) else result[key]
    if isinstance(result, dict):
        return [result[key] for key in ("value", "low", "high") if key in result]
    return result if isinstance(result, list) else [result]


@pytest.mark.parametrize("row", ROWS, ids=lambda row: f"{row['id']} {row['quantity']}")
def test_matches_the_paper(row):
    reported = numbers(row["value"]) + numbers(row["interval"])
    values = computed(row)[: len(reported)]
    assert len(values) == len(reported)
    for text, value in zip(reported, values):
        decimals = len(text.partition(".")[2])
        limit = 0.501 * 10**-decimals + float(row.get("tolerance") or 0)
        assert abs(value - float(text)) <= limit, f"paper {text}, computed {value}"
