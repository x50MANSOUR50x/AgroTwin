"""اختبارات تحديث الطقس بردود وهمية من NASA وOpen-Meteo، من غير إنترنت."""
import numpy as np
import pandas as pd
import pytest
import requests

import live_weather as lw
import weather_predict as wp

TODAY = pd.Timestamp("2026-03-20")


class Reply:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def truth(day):
    """طقس حقيقي وهمي ليوم."""
    n = day.dayofyear
    return {"T2M": 15 + n / 20 + n % 5, "T2M_MAX": 22 + n / 20 + n % 5, "T2M_MIN": 8 + n / 20 + n % 5, "RH2M": 60 - n % 7,
            "PRECTOTCORR": 0.0, "WS2M": 2 + (n % 3) / 2, "ALLSKY_SFC_SW_DWN": 14 + n / 20, "PS": 100.5}


def fake_get(solar_delay=7, met_delay=3, meteo=True, nasa=True, hole=None):
    """Open-Meteo هنا أسخن درجتين ورياحه أقوى 20% من NASA."""
    def get(url, params, timeout):
        if "nasa" in url:
            if not nasa:
                raise requests.ConnectionError("x")
            days = pd.date_range(params["start"], params["end"])
            out = {v: {} for v in lw.VARS}
            for d in days:
                for v, x in truth(d).items():
                    delay = solar_delay if v == "ALLSKY_SFC_SW_DWN" else met_delay
                    out[v][f"{d:%Y%m%d}"] = -999 if (TODAY - d).days <= delay or d == hole else x
            return Reply({"properties": {"parameter": out}})
        if not meteo:
            raise requests.ConnectionError("x")
        hours = pd.date_range(TODAY - pd.Timedelta(days=params["past_days"]), TODAY + pd.Timedelta(hours=23), freq="h")
        t = [truth(h.normalize()) for h in hours]
        wave = -np.cos(2 * np.pi * hours.hour / 24)
        sun = np.where((hours.hour >= 6) & (hours.hour < 18), 1 / 12, 0)
        return Reply({"hourly": {
            "time": [f"{h:%Y-%m-%dT%H:%M}" for h in hours], "temperature_2m": [x["T2M"] + 2 + 7 * w for x, w in zip(t, wave)],
            "relative_humidity_2m": [x["RH2M"] for x in t], "precipitation": [0.0] * len(t),
            "wind_speed_10m": [x["WS2M"] * 1.2 / 0.748 for x in t], "surface_pressure": [x["PS"] * 10 for x in t],
            "shortwave_radiation": [x["ALLSKY_SFC_SW_DWN"] / 0.0036 * s for x, s in zip(t, sun)]}})
    return get


@pytest.fixture
def place(tmp_path, monkeypatch):
    monkeypatch.setattr(lw, "DATA", tmp_path / "data")
    monkeypatch.setattr(lw, "LIVE", tmp_path / "live")
    monkeypatch.setattr(lw, "today", lambda: TODAY)
    (tmp_path / "data").mkdir()
    for zone in ("a", "b"):
        days = pd.date_range("2025-11-01", "2025-12-31")
        pd.DataFrame([{"zone_id": zone, "timestamp": d.date(), **truth(d), "latitude": 30.0, "longitude": 31.0} for d in days]).to_csv(
            tmp_path / "data" / f"{zone}.csv", index=False)
    return tmp_path


def test_reaches_yesterday_and_removes_the_bias(place, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get())
    s = lw.update()
    assert s["last_day"] == "2026-03-19" and not s["failed"] and s["zones"]["a"]["filled_days"] == 7
    df = pd.read_csv(place / "live" / "a.csv", parse_dates=["timestamp"])
    assert (df["timestamp"].diff().dropna() == pd.Timedelta(days=1)).all() and df["timestamp"].iloc[0] == pd.Timestamp("2026-01-01")
    for _, r in df.tail(7).iterrows():
        for v, x in truth(r["timestamp"]).items():
            assert r[v] == pytest.approx(x, abs=0.05), v
    assert s["zones"]["a"]["error"]["T2M"] < 0.05


def test_nasa_only_when_meteo_is_down(place, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(meteo=False))
    s = lw.update()
    assert s["last_day"] == "2026-03-12" and s["zones"]["a"]["filled_days"] == 0 and "Open-Meteo" in s["zones"]["a"]["note"]


def test_days_stay_connected_when_there_is_a_hole(place, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(meteo=False, hole=pd.Timestamp("2026-02-10")))
    assert lw.update()["last_day"] == "2026-02-09"
    monkeypatch.setattr(requests, "get", fake_get(hole=pd.Timestamp("2026-02-10")))
    assert lw.update()["last_day"] == "2026-03-19"


def test_no_internet_keeps_the_old_files(place, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get(nasa=False, meteo=False))
    s = lw.update()
    assert s["last_day"] is None and "إنترنت" in s["failed"]["a"]
    monkeypatch.setattr(requests, "get", fake_get())
    lw.update()
    monkeypatch.setattr(requests, "get", fake_get(nasa=False))
    s = lw.update(force=True)
    assert s["last_day"] == "2026-03-19" and s["failed"] and (place / "live" / "a.csv").exists()


def test_updates_once_a_day(place, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get())
    first = lw.update()
    monkeypatch.setattr(requests, "get", None)
    assert lw.update() == first


def test_calibration_needs_enough_days():
    days = pd.date_range("2026-01-01", periods=10)
    frame = pd.DataFrame([truth(d) for d in days], index=days)
    with pytest.raises(ValueError, match="المشتركة"):
        lw.calibrate(frame, frame)


def test_live_days_are_added_to_the_model_data(place, monkeypatch):
    monkeypatch.setattr(requests, "get", fake_get())
    lw.update()
    monkeypatch.setattr(wp.joblib, "load", lambda p: "model")
    _, df = wp.load.__wrapped__(place / "data", __file__, place / "live")
    a = df[df["zone_id"] == "a"]
    assert a["timestamp"].is_unique and str(a["timestamp"].max().date()) == "2026-03-19" and a["filled"].sum() == 7
    _, old = wp.load.__wrapped__(place / "data", __file__, place / "nothing")
    assert str(old["timestamp"].max().date()) == "2025-12-31" and not old["filled"].any()
