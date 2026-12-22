"""اختبارات الربط. محتاجة موديل الطقس متدرب وبياناته موجودة. صحة النبات متجربة بموديل وهمي."""
import sys
from types import SimpleNamespace

import pytest

import models
import pipeline
from pipeline import CROPS, EXAMPLE, run


def go(**change):
    return run({**EXAMPLE, **change})


def test_models_do_not_mix():
    seen = {n: models.get(n) for n in ("soil", "weather", "system", "fertilization", "irrigation")}
    assert seen["system"].tm is not seen["irrigation"].tm
    assert "irrigation_system" in seen["system"].tm.__file__ and "smart_irrigation" in seen["irrigation"].tm.__file__
    assert "train_model" not in sys.modules
    assert all(m.predict for m in seen.values())


def test_full_farm():
    r = go()
    assert r["status"] == "ok" and r["results"]["health"]["status"] == "skipped"
    for title in ("الري", "التسميد", "التربة", "الطقس", "تنبيهات"):
        assert title in r["report"]


def test_soil_result_reaches_fertilizer():
    low, high = (go(crop="wheat", N=n)["results"]["fertilization"]["prediction"]["fertilizers"][0]["product_kg_per_feddan"] for n in (20, 95))
    assert (low, high) == (164.3, 146.1)


def test_weather_starts_today_and_reaches_irrigation():
    r = go()["results"]
    days = [d["date"] for d in r["weather"]["prediction"]["daily"]]
    assert days == ["2025-07-15", "2025-07-16", "2025-07-17"] == [d["date"] for d in r["irrigation"]["prediction"]["days"]]
    summer = r["irrigation"]["prediction"]["days"][0]["etc_mm_day"]
    assert summer > go(date="2025-01-15")["results"]["irrigation"]["prediction"]["days"][0]["etc_mm_day"]


def test_irrigation_today_changes_tomorrow():
    d = go(soil_water_pct=30)["results"]["irrigation"]["prediction"]["days"]
    assert d[0]["irrigate"] and d[1]["soil_water_pct"] > d[0]["soil_water_pct"]
    assert d[1]["soil_water_pct"] == pytest.approx(100 * (1 - d[0]["etc_mm_day"] / 91), abs=0.2)     # TAW للطماطم هنا 91 مم


def test_more_days_means_drier_soil():
    water = [go(crop="cotton", days_since_irrigation=n)["results"]["irrigation"]["prediction"]["soil_water_pct"] for n in (0, 3, 8)]
    assert water[0] == 100 and water[0] > water[1] > water[2]


def test_existing_system_is_used_and_report_says_it():
    r = go(irrigation_system="surface", soil_water_pct=30)
    drip = go(irrigation_system="drip", soil_water_pct=30)
    a, b = (x["results"]["irrigation"]["prediction"]["days"][0]["water_m3"] for x in (r, drip))
    assert a == pytest.approx(b * 1.5, rel=0.01)
    assert "النظام الموجود غمر" in r["report"]


@pytest.mark.parametrize("crop", list(CROPS))
@pytest.mark.parametrize("soil", ["sandy", "sandy_loam", "loam", "clay_loam", "clay", "calcareous"])
def test_every_crop_and_soil_runs(crop, soil):
    r = go(crop=crop, soil_type=soil, irrigation_system="drip")
    assert r["status"] == "ok", r["problems"]
    _, system, fert, water, _ = CROPS[crop]
    for step, supported in (("system", system), ("fertilization", fert), ("irrigation", water)):
        assert r["results"][step]["status"] != "error"
        assert (r["results"][step]["prediction"] is not None) == (supported is not None)


def test_one_broken_model_does_not_stop_the_rest(monkeypatch):
    real = models.get

    def broken(name):
        if name == "fertilization":
            raise RuntimeError("عطل تجريبي")
        return real(name)
    monkeypatch.setattr(pipeline.models, "get", broken)
    r = go()
    assert r["status"] == "partial" and r["results"]["fertilization"]["status"] == "error"
    assert r["results"]["irrigation"]["prediction"] and "عطل تجريبي" in r["report"]


def test_date_outside_weather_data():
    r = go(date="2030-01-01")
    assert r["status"] == "partial" and r["results"]["irrigation"]["prediction"] is None
    assert r["results"]["soil"]["prediction"]


def test_leaf_image_goes_to_health(monkeypatch):
    real, sent = models.get, {}

    def fake_predict(d):
        sent.update(d)
        return {"model_name": "crop_health", "status": "ok", "confidence": 0.9, "explanation": "", "warnings": [],
                "prediction": {"healthy": False, "disease_ar": "اللفحة المبكرة"}}
    monkeypatch.setattr(pipeline.models, "get", lambda n: SimpleNamespace(predict=fake_predict) if n == "health" else real(n))
    r = go(leaf_image="leaf.jpg")
    assert sent["crop"] == "tomato" and "مرض محتمل: اللفحة المبكرة" in r["report"]
    assert "مش بيدعم قمح" in go(crop="wheat", leaf_image="leaf.jpg")["report"]


@pytest.mark.parametrize("bad", [{"crop": "banana"}, {"date": "abc"}, {"area_feddan": 0}, {"soil_type": "x"}, {"growth_stage": None},
                                 {"irrigation_system": "x"}, {"days_since_irrigation": None}])
def test_bad_farm_is_refused(bad):
    r = go(**bad)
    assert r["status"] == "data_check" and r["problems"]


def test_wrong_soil_number_only_stops_soil():
    r = go(pH=15)
    assert r["status"] == "partial" and r["results"]["soil"]["status"] == "data_check"
    assert r["results"]["fertilization"]["prediction"] and r["results"]["irrigation"]["prediction"]


def test_thirsty_crop_uses_less_water():
    assert pipeline.stress(20, 100, 40) == pipeline.stress(40, 100, 40) == 1       # قبل حد العطش
    assert pipeline.stress(70, 100, 40) == pytest.approx(0.5) and pipeline.stress(100, 100, 40) == 0
    water = [go(days_since_irrigation=d)["results"]["irrigation"]["prediction"]["soil_water_pct"] for d in (0, 3, 6, 12, 30)]
    assert water == sorted(water, reverse=True) and water[0] == 100 and water[3] > 0
    drops = [water[0] - water[1], water[1] - water[2]]
    assert drops[1] < drops[0]
