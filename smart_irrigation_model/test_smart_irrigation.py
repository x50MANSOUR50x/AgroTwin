import pytest

import smart_irrigation_predict as si
import train_model as tm
from et0 import et0, extraterrestrial

GOOD = {"crop": "tomato", "growth_stage": "mid_season", "soil_type": "sandy_loam", "irrigation_system": "drip",
        "area_feddan": 1, "soil_water_pct": 60, "et0_mm_day": 5}


def run(**change):
    return si.predict({**GOOD, **change})


def test_et0_matches_fao_example_18():
    assert extraterrestrial(50.8, 187) == pytest.approx(41.09, abs=0.05)
    assert et0(21.5, 12.3, 100 * 1.409 / 1.997, 2.078, 50.8, 187, 100, solar=22.07) == pytest.approx(3.88, abs=0.03)


def test_et0_matches_fao_example_20_without_solar():
    assert et0(26.6, 14.8, 100 * 1.68 / 2.58, 2, 45.72, 196, 200) == pytest.approx(4.56, abs=0.05)


def test_model_comparison_picks_decision_tree(tmp_path):
    best, results, avoid = tm.train(tmp_path / "m.joblib")
    assert best == "Decision Tree" and len(results) == 4
    assert results.set_index("model").loc[best, "test_F1"] > 0.95
    assert avoid == [10, 11, 12, 13, 14, 15]


WEATHER = {"temperature_max_c": 30, "temperature_min_c": 18, "humidity_pct": 50}


@pytest.mark.parametrize("crop,pct,want", [("wheat", 90, False), ("wheat", 30, True), ("cotton", 48, False), ("pepper", 60, True)])
def test_tree_decides_on_the_crop_scale(crop, pct, want):
    p = run(crop=crop, soil_type="loam", soil_water_pct=pct, **WEATHER)["prediction"]
    assert p["irrigate"] == want and p["decided_by"] == "Decision Tree"


def test_crop_scale():
    assert [si.crop_scale(x, 60) for x in (0, 60, 100)] == [0, 49, 100]


@pytest.mark.parametrize("crop", list(si.CROPS))
def test_tree_never_lets_the_crop_reach_stress(crop):
    for pct in range(0, 101, 2):
        p = run(crop=crop, soil_water_pct=pct, **WEATHER)["prediction"]
        if not p["irrigate"] and pct < 100:
            assert p["depletion_mm"] + p["etc_mm_day"] <= p["raw_mm"] + 0.2


def test_works_without_temperature():
    assert run()["prediction"]["decided_by"] == "threshold" and run()["status"] == "ok"


def test_tomato_by_hand():
    # TAW = 130×0.7 = 91، ETc = 1.15×5 = 5.75، p = 0.40 + 0.04(5-5.75) = 0.37، RAW = 33.67، الناقص = 36.4
    p = run()["prediction"]
    assert (p["taw_mm"], p["etc_mm_day"], p["raw_mm"], p["depletion_mm"]) == (91.0, 5.75, 33.7, 36.4)
    assert p["irrigate"] and p["water_m3"] == pytest.approx(36.4 / 0.9 * 4.2, abs=0.1)


def test_decision_and_waiting():
    wet, dry = run(soil_water_pct=95)["prediction"], run(soil_water_pct=30)["prediction"]
    assert not wet["irrigate"] and wet["water_m3"] == 0 and wet["days_to_next"] >= 1
    assert dry["irrigate"] and dry["stressed"]
    assert not run(soil_water_pct=100)["prediction"]["irrigate"]


def test_surface_needs_more_water_than_drip():
    a, b = run()["prediction"]["water_m3"], run(irrigation_system="surface")["prediction"]["water_m3"]
    assert b == pytest.approx(a * 1.5, abs=0.2)


def test_young_plants_get_less_water():
    assert run(growth_stage="initial", soil_water_pct=40)["prediction"]["net_mm"] < run(soil_water_pct=40)["prediction"]["net_mm"] / 2


def test_rain_alert_never_changes_the_decision():
    a, b = run(), run(rain_alert=True)
    assert a["prediction"] == b["prediction"] and len(b["warnings"]) == len(a["warnings"]) + 1


@pytest.mark.parametrize("crop", list(si.CROPS))
@pytest.mark.parametrize("soil", list(si.SOILS))
def test_60_days_without_stress_or_lost_water(crop, soil):
    for reference in (2, 5, 8):
        etc, taw, raw = si.water_limits(crop, "mid_season", soil, reference)
        depletion = applied = 0.0
        for _ in range(60):
            p = run(crop=crop, soil_type=soil, soil_water_pct=100 * (1 - depletion / taw), et0_mm_day=reference)["prediction"]
            net = depletion if p["irrigate"] else 0.0
            applied += net
            depletion = si.next_day(depletion, etc, taw, net)
            assert depletion <= max(raw, etc) + 1e-6
        assert applied + depletion == pytest.approx(60 * etc, abs=1e-6)     # كل الماء محسوب


def test_weather_input_arabic_and_dry_air():
    r = si.predict({"crop": "قمح", "growth_stage": "إزهار وإثمار", "soil_type": "طينية", "irrigation_system": "غمر",
                    "area_feddan": 3, "days_since_irrigation": 10, "date": "2025-03-01", "latitude": 24.09,
                    "temperature_max_c": 30, "temperature_min_c": 14, "humidity_pct": 15, "wind_speed_m_s": 3})
    assert r["status"] == "ok" and 4 < r["prediction"]["et0_mm_day"] < 8


def test_app_uses_days_unless_sensor_is_on():
    from app import run as ui
    args = ["طماطم", "إزهار وإثمار", "لومية رملية", "تنقيط", 1, 20, 5]
    weather = ["الفيوم", "2025-07-15", 37, 23, 45, 3]
    by_days, by_sensor = (ui(*args, on, 0, *weather)[1]["prediction"] for on in (False, True))
    assert by_days["depletion_mm"] == pytest.approx(5 * by_days["etc_mm_day"], abs=0.1)
    assert by_sensor["depletion_mm"] == by_sensor["taw_mm"]


def test_long_pumping_and_thirsty_sand_warn():
    assert any("قسّم" in w for w in run(area_feddan=10, pump_m3_h=20)["warnings"])
    assert any("أكتر من رية" in w for w in run(crop="potato", soil_type="sandy", et0_mm_day=8)["warnings"])


def test_nearest_soil_warns():
    assert run(soil_type="clay_loam")["warnings"] and run(soil_type="sand")["status"] == "ok"


@pytest.mark.parametrize("bad", [{"crop": "banana"}, {"crop": "rice"}, {"crop": "vegetables"}, {"soil_type": "xyz"}, {"growth_stage": None},
                                 {"irrigation_system": "x"}, {"area_feddan": 0}, {"soil_water_pct": 120}, {"soil_water_pct": None},
                                 {"pump_m3_h": 0}, {"et0_mm_day": None}, {"et0_mm_day": float("nan")}])
def test_bad_input_is_refused(bad):
    r = run(**bad)
    assert r["status"] == "data_check" and r["prediction"] is None
