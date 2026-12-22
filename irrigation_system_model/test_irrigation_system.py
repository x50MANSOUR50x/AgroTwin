import pandas as pd
import pytest

import irrigation_system_predict as ip
import train_model as tm

GOOD = {"crop": "tomato", "soil_type": "sand", "water_source": "well", "wind_speed_m_s": 3, "area_feddan": 2}


@pytest.fixture(scope="session")
def metrics(tmp_path_factory):
    return tm.train(tmp_path_factory.mktemp("m") / "m.joblib")


def test_beats_baseline(metrics):
    assert metrics["test_f1_macro"] > 0.78 and metrics["test_f1_macro"] > metrics["baseline_f1_macro"] + 0.4
    assert abs(metrics["cv_f1_macro"] - metrics["test_f1_macro"]) < 0.08


@pytest.mark.parametrize("change,want", [
    ({}, "drip"), ({"crop": "olive"}, "drip"),
    ({"crop": "rice", "soil_type": "clay", "water_source": "canal"}, "surface"),
    ({"crop": "cotton", "soil_type": "clay", "water_source": "canal"}, "surface"),
    ({"crop": "wheat", "soil_type": "loam"}, "sprinkler")])
def test_clear_cases(change, want):
    r = ip.predict({**GOOD, **change})
    assert r["prediction"]["system"] == want and r["status"] == "ok"
    assert ip.SYSTEMS[want] in r["explanation"]


def test_strong_wind_lowers_sprinkler():
    p = [ip.predict({**GOOD, "crop": "wheat", "soil_type": "loam", "wind_speed_m_s": w})["prediction"]["probabilities"]["sprinkler"]
         for w in (2, 6, 10)]
    assert p[0] > p[1] > p[2]


def test_rice_never_gets_drip():
    for soil in ip.SOILS:
        for water in ip.WATER:
            for wind in (1, 5, 12):
                r = ip.predict({**GOOD, "crop": "rice", "soil_type": soil, "water_source": water, "wind_speed_m_s": wind})
                assert r["prediction"]["system"] != "drip"
                changed = max(r["prediction"]["probabilities"], key=r["prediction"]["probabilities"].get) == "drip"
                assert (r["confidence"] is None) == changed


def test_every_allowed_input_works():
    df = pd.read_csv(tm.DATA)
    for col, table in (("type_crop", ip.CROPS), ("type_soil", ip.SOILS), ("water_source", ip.WATER)):
        assert set(df[col]) == set(table)
    for crop in ip.CROPS.values():
        r = ip.predict({**GOOD, "crop": crop})
        assert sum(r["prediction"]["probabilities"].values()) == pytest.approx(1, abs=0.01)


def test_feddan_is_converted_and_arabic_works():
    r = ip.predict({"crop": "طماطم", "soil_type": "رملية", "water_source": "بئر", "wind_speed_m_s": 3, "area_feddan": 2})
    assert r["prediction"]["inputs"]["area_ha"] == pytest.approx(0.84)
    assert r["prediction"] == ip.predict(GOOD)["prediction"]


def test_soil_model_names():
    assert ip.predict({**GOOD, "soil_type": "sandy"})["prediction"]["inputs"]["type_soil"] == "sand"
    r = ip.predict({**GOOD, "soil_type": "لومية رملية"})
    assert r["prediction"]["inputs"]["type_soil"] == "loam" and len(r["warnings"]) == 2


@pytest.mark.parametrize("bad", [{"crop": "banana"}, {"soil_type": "calcareous"}, {"water_source": None}, {"wind_speed_m_s": -1},
                                 {"wind_speed_m_s": "x"}, {"area_feddan": 0}, {"area_feddan": float("nan")}])
def test_bad_input_is_refused(bad):
    r = ip.predict({**GOOD, **bad})
    assert r["status"] == "data_check" and r["prediction"] is None
