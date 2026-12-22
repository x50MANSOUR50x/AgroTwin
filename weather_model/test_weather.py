"""اختبارات ببيانات صناعية: لا تحتاج إنترنت ولا موديل متدرب، ولا تقيس دقة الموديل الحقيقي."""
import joblib
import numpy as np
import pandas as pd
import pytest

import train_model as tm
import weather_features as wf
from weather_predict import forecast


def make_data(start="2019-01-01", end="2025-12-31", zones=("zone_delta_01", "zone_aswan_01")):
    rng, days, frames = np.random.default_rng(0), pd.date_range(start, end), []
    n = len(days)
    for i, z in enumerate(zones):
        noise = np.zeros(n)
        for t in range(1, n):
            noise[t] = 0.75 * noise[t - 1] + rng.normal(0, 1.2)
        temp = 22 + 3 * i - 8 * np.cos(2 * np.pi * (days.dayofyear - 15) / 365.25) + noise
        hum = np.clip(60 - 15 * i - 2 * noise + rng.normal(0, 4, n), 5, 100)
        wet = rng.random(n) < 1 / (1 + np.exp(-(np.r_[60, hum[:-1]] - 75) / 3))
        frames.append(pd.DataFrame({
            "zone_id": z, "timestamp": days, "T2M": temp, "T2M_MAX": temp + 6, "T2M_MIN": temp - 5, "RH2M": hum,
            "PRECTOTCORR": np.where(wet, rng.gamma(2, 3, n) + 1, 0), "WS2M": rng.gamma(9, 0.35, n),
            "ALLSKY_SFC_SW_DWN": 18.0 + rng.normal(0, 1, n), "PS": 101 + rng.normal(0, 0.3, n),
            "latitude": 30.79 - 6 * i, "longitude": 31.0}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    (d / "data").mkdir()
    for z, g in make_data().groupby("zone_id"):
        g.to_csv(d / "data" / f"{z}.csv", index=False)
    metrics = tm.train(d / "data", d / "models", horizon=2)
    return joblib.load(d / "models" / "weather_model.joblib"), wf.load_data(str(d / "data")), metrics


def test_features_never_use_the_future():
    df = make_data("2024-01-01", "2024-06-30", ("z",)).rename(columns=wf.RENAME)
    changed = df.copy()
    changed.loc[changed["timestamp"] > pd.Timestamp("2024-04-01"), wf.BASE_VARS] = 999.0
    cut = pd.Timestamp("2024-04-01")
    a, b = (f[f["timestamp"] <= cut] for f in map(wf.build_features, (df, changed)))
    assert len(a) == 92
    pd.testing.assert_frame_equal(a, b)


def test_target_is_the_right_day():
    df = make_data("2024-01-01", "2024-03-01", ("z",)).rename(columns=wf.RENAME)
    t = wf.build_targets(df, 2)
    assert t["y_temperature_c"][10] == df["temperature_c"][12]
    assert t["target_date"][10] == df["timestamp"][12]


def test_periods_do_not_overlap():
    made = pd.Series(pd.date_range("2021-12-01", "2024-02-01"))
    tr, va, te = tm.split_data(pd.DataFrame({"timestamp": made, "target_date": made + pd.Timedelta(days=3)}))
    assert tr["target_date"].max() <= tm.TRAIN_END < va["timestamp"].min()
    assert va["target_date"].max() <= tm.VAL_END < te["timestamp"].min()


def test_training_learns(trained):
    m = trained[2]
    assert m[(m["target"] == "temperature_c")]["beats_both"].astype(bool).all()
    rain = m[m["target"] == "rain_day"]
    assert ((rain["mean_probability"] - rain["real_rain_share"]).abs() < 0.05).all()


def test_forecast_format(trained):
    r = forecast(trained[0], trained[1], "zone_delta_01", "2025-01-15")
    days = r["prediction"]["daily"]
    assert r["status"] == "ok" and [d["date"] for d in days] == ["2025-01-16", "2025-01-17"]
    for d in days:
        assert d["temperature_min_c"] <= d["temperature_c"] <= d["temperature_max_c"]
        assert 0 <= d["humidity_pct"] <= 100
        assert d["date"] in r["explanation"]
    assert 0 <= days[0]["rain_probability"] <= 1
    assert days[1]["rain_probability"] is None and days[1]["rain_expected"] is None


def test_forecast_matches_training_features(trained):
    bundle, df, _ = trained
    full = wf.build_features(df)
    full = full[(full["zone_id"] == "zone_delta_01") & (full["timestamp"] == pd.Timestamp("2025-01-15"))]
    assert len(full) == 1
    want = bundle["models"][(1, "temperature_c")].predict(full[bundle["features"]])[0]
    got = forecast(bundle, df, "zone_delta_01", "2025-01-15")["prediction"]["daily"][0]["temperature_c"]
    assert got == pytest.approx(want, abs=0.051)


@pytest.mark.parametrize("zone,date", [("moon", "2025-01-15"), ("zone_delta_01", "abc"),
                                       ("zone_delta_01", "2019-01-10"), ("zone_delta_01", "2030-01-01")])
def test_bad_input_is_refused(trained, zone, date):
    r = forecast(trained[0], trained[1], zone, date)
    assert r["status"] == "data_check" and r["prediction"] is None


def test_missing_day_is_refused(trained):
    df = trained[1]
    gap = df[~((df["zone_id"] == "zone_delta_01") & (df["timestamp"] == pd.Timestamp("2025-01-10")))]
    assert forecast(trained[0], gap, "zone_delta_01", "2025-01-15")["status"] == "data_check"
