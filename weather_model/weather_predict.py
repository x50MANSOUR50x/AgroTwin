"""AgroTwin - موديل الطقس: توقع الأيام الجاية لمنطقة من آخر 30 يوم."""
import json
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import live_weather
import weather_features as wf

HERE = Path(__file__).resolve().parent
MODEL_NAME = "weather_prediction"
# على بيانات الاختبار، توقع المطر بعد يوم واحد لم يكن أفضل من متوسط المنطقة، فلا نعرضه
RAIN_DAYS = 1
LRM = "\u200e"  # يمنع ظهور التاريخ معكوسًا وسط النص العربي
ZONES = {"zone_delta_01": "الدلتا (طنطا)", "zone_giza_01": "الجيزة", "zone_fayoum_01": "الفيوم",
         "zone_minya_01": "المنيا", "zone_aswan_01": "أسوان"}


@lru_cache(maxsize=1)
def load(data_dir=HERE / "data", model_path=HERE / "models" / "weather_model.joblib", live_dir=HERE / "live"):
    if not Path(model_path).exists():
        raise SystemExit("الموديل لسه ما اتدربش. شغّل download_data.py وبعده train_model.py")
    df = wf.load_data(str(data_dir))
    df["filled"] = False
    if any(Path(live_dir).glob("*.csv")):
        live = wf.load_data(str(live_dir))
        last = df.groupby("zone_id")["timestamp"].max()
        live = live[live["timestamp"] > live["zone_id"].map(last)]         # بيانات data/ هي الأساس
        df = pd.concat([df, live], ignore_index=True).sort_values(["zone_id", "timestamp"]).reset_index(drop=True)
        df["filled"] = df["filled"].astype(bool)
    return joblib.load(model_path), df


def refresh(force=False):
    """يحدث الطقس من الإنترنت لو محتاج، ويرجع حالة التحديث."""
    before = live_weather.status()
    s = live_weather.update(force)
    if s != before:
        load.cache_clear()
    return {**s, "today": str(live_weather.today().date())}


def _result(zone, status, prediction, explanation, warnings):
    return {"model_name": MODEL_NAME, "zone_id": zone,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prediction": prediction, "confidence": None, "status": status,
            "explanation": explanation, "warnings": warnings}


def _refuse(zone, message):
    return _result(zone, "data_check", None, f"لم يتم التوقع: {message}", [message])


def forecast(bundle, df, zone, date=None):
    """date هو آخر يوم معروف. التوقع لليوم اللي بعده وما يليه."""
    dz = df[df["zone_id"] == zone]
    if dz.empty:
        return _refuse(zone, "المنطقة غير موجودة في البيانات.")
    try:
        date = pd.Timestamp(date) if date else dz["timestamp"].max()
        if pd.isna(date):
            raise ValueError
        date = date.normalize()
    except (ValueError, TypeError):
        return _refuse(zone, "التاريخ غير صالح. اكتبه بالشكل 2025-01-15.")
    # آخر 30 يوم فقط، فالموديل لا يرى أي يوم بعد التاريخ المطلوب
    hist = dz[(dz["timestamp"] > date - pd.Timedelta(days=wf.MIN_HISTORY)) & (dz["timestamp"] <= date)]
    if len(hist) < wf.MIN_HISTORY or hist[wf.BASE_VARS].isna().any(axis=None):
        first, last = dz["timestamp"].min().date(), dz["timestamp"].max().date()
        return _refuse(zone, f"نحتاج {wf.MIN_HISTORY} يومًا كاملة قبل التاريخ. البيانات من {LRM}{first} إلى {LRM}{last}.")

    X = wf.build_features(hist).iloc[[-1]][bundle["features"]]
    daily = []
    for h in range(1, bundle["horizon"] + 1):
        v = {t: float(bundle["models"][(h, t)].predict(X)[0]) for t in wf.REG_TARGETS}
        v["temperature_max_c"] = max(v["temperature_max_c"], v["temperature_c"])
        v["temperature_min_c"] = min(v["temperature_min_c"], v["temperature_c"])
        v["humidity_pct"] = float(np.clip(v["humidity_pct"], 0, 100))
        v["wind_speed_m_s"] = max(v["wind_speed_m_s"], 0.0)
        p = float(bundle["models"][(h, "rain_day")].predict_proba(X)[0, 1])
        rain = p >= bundle["rain_threshold"][h]
        amount = bundle["models"][(h, "rain_amount")]
        mm = 0.0
        if rain:
            mm = float(np.expm1(amount.predict(X)[0])) if amount is not None else bundle["rain_fallback_mm"]
        known = h <= RAIN_DAYS
        daily.append({"date": str((date + pd.Timedelta(days=h)).date()), **{k: round(x, 1) for k, x in v.items()},
                      "rain_probability": round(p, 3) if known else None,
                      "rain_expected": bool(rain) if known else None,
                      "rainfall_mm": round(max(mm, 0), 1) if known else None,
                      "temperature_typical_error_c": round(bundle["test_mae"][(h, "temperature_c")], 2)})

    lines = [f"توقع الطقس: {ZONES.get(zone, zone)}، بناءً على البيانات حتى {LRM}{date.date()}", ""]
    for d in daily:
        if d["rain_expected"] is None:
            rain = "توقع المطر غير متاح"
        elif d["rain_expected"]:
            rain = f"تنبيه: احتمال مطر حوالي {d['rainfall_mm']:g} مم"
        else:
            rain = "لا يوجد تنبيه مطر"
        lines.append(f"- {LRM}{d['date']}: متوسط الحرارة {d['temperature_c']:g} (من {d['temperature_min_c']:g} إلى "
                     f"{d['temperature_max_c']:g})، الرطوبة {d['humidity_pct']:g}%، "
                     f"الرياح {d['wind_speed_m_s']:g} م/ث، {rain}.")
    warnings = ["تنبيه المطر ليوم واحد فقط، وهو ضعيف. لا تلغِ الري بناءً عليه وحده."]
    if "filled" in hist and hist["filled"].any():
        warnings.append(f"آخر {int(hist['filled'].sum())} يوم من الطقس مكملين من Open-Meteo بعد معايرتهم، لأن بيانات NASA بتتأخر.")
    return _result(zone, "ok", {"based_on": str(date.date()), "horizon_days": len(daily), "daily": daily},
                   "\n".join(lines), warnings)


def predict(data: dict) -> dict:
    """المدخل: zone_id، و date (اختياري)."""
    bundle, df = load()
    return forecast(bundle, df, data.get("zone_id"), data.get("date"))


if __name__ == "__main__":
    zone = sys.argv[1] if len(sys.argv) > 1 else "zone_delta_01"
    out = predict({"zone_id": zone, "date": sys.argv[2] if len(sys.argv) > 2 else None})
    print(json.dumps(out, ensure_ascii=False, indent=2))
