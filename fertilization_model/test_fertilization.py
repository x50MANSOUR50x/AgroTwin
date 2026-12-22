import pytest

from fertilization_predict import load, predict


def dose(crop, area=1, **levels):
    r = predict({"crop": crop, "area_feddan": area, "soil_levels": levels})
    assert r["status"] == "ok"
    return {f["nutrient"]: f for f in r["prediction"]["fertilizers"]}, r


def test_wheat_by_hand():
    d, _ = dose("wheat", 3)
    assert d["N"]["product_kg_per_feddan"] == 155.2      # 170 × 0.42 ÷ 0.46
    assert d["P"]["product_kg_per_feddan"] == 112.0      # 40 × 0.42 ÷ 0.15
    assert d["N"]["product_kg_total"] == 465.7 and d["N"]["bags_50kg_total"] == 9.3
    assert "K" not in d                                  # الجدول: صفر للقمح


def test_tomato_by_hand():
    d, _ = dose("طماطم")
    assert [d[x]["product_kg_per_feddan"] for x in "NPK"] == [273.9, 308.0, 100.6]


def test_soil_moves_dose_inside_ministry_range():
    low, mid, high = (dose("wheat", N=v)[0]["N"]["product_kg_per_feddan"] for v in ("low", "medium", "high"))
    assert (low, mid, high) == (164.3, 155.2, 146.1)     # 180 و170 و160 كجم/هكتار


def test_single_value_is_not_changed():
    a, _ = dose("tomato")
    b, r = dose("tomato", N="low")
    assert a == b and any("ما اتغيرتش" in w for w in r["warnings"])


def test_high_soil_gives_warning():
    assert any("عالية في البوتاسيوم" in w for w in dose("tomato", K="high")[1]["warnings"])


def test_all_crops_work_in_arabic_and_code():
    assert len(load()) == 46
    for key, row in load().items():
        assert dose(key)[0] == dose(row["crop_ar"])[0]
        assert all(float(row[f"{c}_min"]) <= float(row[f"{c}_max"]) for c in ("n", "p2o5", "k2o"))


@pytest.mark.parametrize("crop", ["citrus", "بصل", "موالح", "فاصوليا"])
def test_ambiguous_crop_asks(crop):
    r = predict({"crop": crop, "area_feddan": 1})
    assert r["status"] == "data_check" and "حدد" in r["explanation"]


@pytest.mark.parametrize("bad", [{"crop": "olive"}, {"crop": ""}, {"crop": None}, {"area_feddan": 0}, {"area_feddan": "x"},
                                 {"area_feddan": float("nan")}, {"soil_levels": {"N": "bad"}}])
def test_bad_input_is_refused(bad):
    r = predict({"crop": "wheat", "area_feddan": 1, **bad})
    assert r["status"] == "data_check" and r["prediction"] is None
