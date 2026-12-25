"""تحديث بيانات الطقس لحد امبارح.     python live_weather.py

المصدر الأساسي NASA POWER، نفس مصدر تدريب الموديل، بس بيتأخر كام يوم (والإشعاع الشمسي أكتر).
الأيام الناقصة بناخدها من Open-Meteo بعد معايرتها: بنقارن المصدرين في الأيام المشتركة ونصحح الفرق.
الناتج في live/ وبيتضاف على data/ وقت التشغيل. بيانات التدريب والاختبار في data/ ما بتتغيرش.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DATA, LIVE = HERE / "data", HERE / "live"
NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
METEO_URL = "https://api.open-meteo.com/v1/forecast"
VARS = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS2M", "ALLSKY_SFC_SW_DWN", "PS"]
RATIO = {"WS2M", "ALLSKY_SFC_SW_DWN"}       # بتتعاير بالضرب، والباقي بالجمع. والمطر من غير معايرة
PAST_DAYS = 60                              # أيام Open-Meteo: للمعايرة ولتكملة الناقص
MIN_OVERLAP = 15                            # أقل أيام مشتركة نثق في المعايرة بيها


def today():
    """تاريخ النهارده في مصر، من غير وقت."""
    try:
        now = datetime.now(ZoneInfo("Africa/Cairo"))
    except ZoneInfoNotFoundError:           # ويندوز من غير مكتبة tzdata
        now = datetime.now()
    return pd.Timestamp(now.date())


def fetch_nasa(lat, lon, start, end):
    r = requests.get(NASA_URL, timeout=60, params={
        "parameters": ",".join(VARS), "community": "AG", "longitude": lon, "latitude": lat,
        "start": f"{start:%Y%m%d}", "end": f"{end:%Y%m%d}", "format": "JSON"})
    r.raise_for_status()
    df = pd.DataFrame(r.json()["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df[VARS].astype(float).replace(-999, np.nan)


def fetch_meteo(lat, lon):
    """قراءات كل ساعة، بنحولها لأيام بنفس متغيرات ووحدات NASA."""
    r = requests.get(METEO_URL, timeout=60, params={
        "latitude": lat, "longitude": lon, "timezone": "Africa/Cairo", "past_days": PAST_DAYS, "forecast_days": 1,
        "wind_speed_unit": "ms",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,shortwave_radiation,surface_pressure"})
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    h.index = pd.to_datetime(h.pop("time"))
    h = h.astype(float)
    g = h.groupby(h.index.normalize())
    t = g["temperature_2m"]
    df = pd.DataFrame({
        "T2M": t.mean(), "T2M_MAX": t.max(), "T2M_MIN": t.min(), "RH2M": g["relative_humidity_2m"].mean(),
        "PRECTOTCORR": g["precipitation"].sum(), "WS2M": g["wind_speed_10m"].mean() * 0.748,        # من 10 م لـ 2 م (FAO-56 معادلة 47)
        "ALLSKY_SFC_SW_DWN": g["shortwave_radiation"].sum() * 0.0036, "PS": g["surface_pressure"].mean() / 10})
    return df[h.notna().all(axis=1).groupby(h.index.normalize()).sum() >= 23]                       # يوم ناقص ساعات ما نستخدمهوش


def calibrate(meteo, nasa):
    """يصحح فرق Open-Meteo عن NASA. ويرجع متوسط الخطأ بعد التصحيح، محسوب على أيام ما دخلتش في التصحيح."""
    both = meteo.index.intersection(nasa.dropna().index)
    if len(both) < MIN_OVERLAP:
        raise ValueError(f"الأيام المشتركة بين المصدرين {len(both)}، ومحتاجين {MIN_OVERLAP} على الأقل")

    def fix(frame, days):
        out = frame.copy()
        for v in VARS:
            a, b = meteo.loc[days, v].mean(), nasa.loc[days, v].mean()
            if v in RATIO:
                out[v] = frame[v] * (b / a if a > 0 else 1)
            elif v != "PRECTOTCORR":
                out[v] = frame[v] + b - a
        out["RH2M"] = out["RH2M"].clip(0, 100)
        out["T2M_MAX"] = out[["T2M_MAX", "T2M"]].max(axis=1)
        out["T2M_MIN"] = out[["T2M_MIN", "T2M"]].min(axis=1)
        return out
    old, new = both[:-7], both[-7:]
    error = (fix(meteo.loc[new], old) - nasa.loc[new]).abs().mean()
    return fix(meteo, both), {v: round(float(error[v]), 2) for v in VARS}


def merge(nasa, meteo, start, end):
    """NASA الأول، والناقص من Open-Meteo المعاير. بنقف عند أول يوم ناقص عشان الأيام تفضل متصلة."""
    days = pd.date_range(start, end)
    base = nasa.reindex(days)
    full = base.fillna(meteo.reindex(days)[VARS]) if meteo is not None else base
    full["filled"] = base.isna().any(axis=1)
    gaps = full[VARS].isna().any(axis=1)
    return full.loc[:gaps.idxmax()].iloc[:-1] if gaps.any() else full


def update_zone(path, end):
    """يحدث منطقة واحدة."""
    old = pd.read_csv(path, usecols=["zone_id", "timestamp", "latitude", "longitude"])
    zone, _, lat, lon = old.iloc[-1]
    start = pd.Timestamp(old["timestamp"].iloc[-1]) + pd.Timedelta(days=1)
    nasa = fetch_nasa(lat, lon, start, end)
    error, note = None, None
    try:
        meteo, error = calibrate(fetch_meteo(lat, lon), nasa)
    except (requests.RequestException, ValueError, KeyError) as e:
        meteo, note = None, f"Open-Meteo: {e}"
    df = merge(nasa, meteo, start, end)
    if df.empty:
        raise ValueError("مفيش أيام جديدة كاملة")
    df.index.name = "timestamp"
    df = df.round(2).reset_index()
    df.insert(0, "zone_id", zone)
    df["latitude"], df["longitude"] = lat, lon
    LIVE.mkdir(exist_ok=True)
    temp = LIVE / f"{zone}.tmp"
    df.to_csv(temp, index=False)
    temp.replace(LIVE / f"{zone}.csv")
    return {"last_day": str(df["timestamp"].iloc[-1].date()), "filled_days": int(df["filled"].sum()), "error": error, "note": note}


def status():
    try:
        return json.loads((LIVE / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"zones": {}, "failed": {}, "last_day": None, "updated": None}


def update(force=False):
    """يحدث كل المناطق مرة في اليوم. لو منطقة فشلت، ملفها القديم بيفضل زي ما هو."""
    end, old = today() - pd.Timedelta(days=1), status()
    if not force and old["last_day"] == str(end.date()) and not old["failed"]:
        return old
    zones, failed = dict(old["zones"]), {}

    def one(path):
        try:
            return path.stem, update_zone(path, end), None
        except (requests.RequestException, ValueError, KeyError, OSError) as e:
            return path.stem, None, "مفيش اتصال بالإنترنت" if isinstance(e, requests.ConnectionError) else str(e)
    paths = sorted(DATA.glob("*.csv"))
    with ThreadPoolExecutor(5) as pool:
        for zone, info, error in pool.map(one, paths):
            if info:
                zones[zone] = info
            else:
                failed[zone] = error
    ready = len(zones) == len(paths) and paths
    new = {"updated": str(today().date()), "zones": zones, "failed": failed,
           "last_day": min(z["last_day"] for z in zones.values()) if ready else None}
    if zones:
        LIVE.mkdir(exist_ok=True)
        (LIVE / "status.json").write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
    return new


if __name__ == "__main__":
    s = update(force=True)
    for name, z in s["zones"].items():
        if name not in s["failed"]:
            e = z["error"]
            print(f"{name}: لحد {z['last_day']}، منهم {z['filled_days']} يوم مكملين من Open-Meteo"
                  + (f"، والفرق بعد المعايرة: حرارة {e['T2M']}، رطوبة {e['RH2M']}، رياح {e['WS2M']}" if e else f"  ({z['note']})"))
    for name, why in s["failed"].items():
        print(f"{name}: ما اتحدثش: {why}")
    print("البيانات متاحة لحد:", s["last_day"] or "2025-12-31")
