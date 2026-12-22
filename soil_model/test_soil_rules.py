import csv
from pathlib import Path

import pytest

from soil_rules import classify_nutrient, classify_ph, predict

GOOD = {"N": 35, "P": 12, "K": 180, "pH": 7.9, "soil_type": "sandy_loam", "crop": "طماطم", "season": "winter"}


@pytest.mark.parametrize("n,v,want", [
    ("N", 39.9, "low"), ("N", 40, "medium"), ("N", 80, "medium"), ("N", 80.1, "high"),
    ("P", 9.9, "low"), ("P", 10, "medium"), ("P", 15, "medium"), ("P", 15.1, "high"),
    ("K", 149, "low"), ("K", 150, "medium"), ("K", 250, "medium"), ("K", 251, "high")])
def test_limits(n, v, want):
    assert classify_nutrient(n, v) == want


@pytest.mark.parametrize("v,want", [
    (5.5, "strongly_acid"), (6.5, "acid"), (6.6, "neutral"), (7.3, "neutral"), (7.35, "slightly_alkaline"),
    (7.8, "slightly_alkaline"), (7.85, "moderately_alkaline"), (8.4, "moderately_alkaline"),
    (8.5, "strongly_alkaline"), (9.1, "very_strongly_alkaline")])
def test_ph(v, want):
    assert classify_ph(v)[0] == want


def test_report_keeps_input_numbers():
    r = predict(GOOD)
    assert r["status"] == "ok" and r["prediction"]["deficient"] == ["N"]
    for x in ("35 ppm", "12 ppm", "180 ppm", "7.9", "طماطم"):
        assert x in r["explanation"]


@pytest.mark.parametrize("bad", [
    {"N": None}, {"N": -1}, {"P": "abc"}, {"K": float("nan")}, {"pH": 15}, {"N": 9000},
    {"soil_type": "moon"}, {"season": ""}, {"crop": " "}])
def test_bad_input_is_refused(bad):
    r = predict({**GOOD, **bad})
    assert r["status"] == "data_check" and r["prediction"] is None and r["warnings"]


def test_arabic_input():
    r = predict({**GOOD, "pH": "٧٫٩", "N": "٣٥", "soil_type": "لومية رملية", "season": "شتوي"})
    assert r["prediction"] == predict(GOOD)["prediction"]


def test_examples_file():
    with open(Path(__file__).parent / "Data" / "examples.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    for row in rows:
        r = predict(row)
        got = " ".join(r["prediction"]["levels"].values()) if r["prediction"] else r["status"]
        assert got == row["expected"], row
