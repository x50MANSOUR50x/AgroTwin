"""AgroTwin - موديل الري الذكي: نروي النهارده؟ بكام متر مكعب؟ ولمدة كام؟

1. FAO-56 يحسب حد العطش للمحصول والتربة، ويحوّل رطوبة التربة لمقياس واحد يناسب كل المحاصيل.
2. Decision Tree متدربة على بيانات حساسات تاخد القرار: نروي ولا لأ.
3. FAO-56 يحسب الكمية والمدة.
"""
import json
import math
from datetime import date as Date
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import pandas as pd
import sklearn

import train_model as tm
from et0 import et0

MODEL_NAME = "smart_irrigation_control"
M2_PER_FEDDAN = 4200
# FAO-56 جدول 19: منتصف مدى الماء المتاح (مم لكل متر عمق)
SOILS = {"sandy": ("رملية", 80), "sandy_loam": ("لومية رملية", 130), "loam": ("لومية", 155),
         "silt": ("سلتية", 180), "clay": ("طينية", 160)}
SOIL_NEAREST = {"clay_loam": ("لومية طينية", "loam"), "calcareous": ("جيرية", "sandy_loam")}
SOIL_ALIASES = {"sand": "sandy"}
# الاسم، Kc (بداية، ذروة، نهاية) من جدول 12، أقل عمق جذور (م) و p من جدول 22، شجر/معمر
CROPS = {
    "wheat": ("قمح", (0.30, 1.15, 0.325), 1.0, 0.55, False),
    "barley": ("شعير", (0.30, 1.15, 0.25), 1.0, 0.55, False),
    "maize": ("ذرة", (0.30, 1.20, 0.475), 1.0, 0.55, False),
    "cotton": ("قطن", (0.35, 1.175, 0.60), 1.0, 0.65, False),
    "potato": ("بطاطس", (0.50, 1.15, 0.75), 0.4, 0.35, False),
    "tomato": ("طماطم", (0.60, 1.15, 0.80), 0.7, 0.40, False),
    "pepper": ("فلفل", (0.60, 1.05, 0.90), 0.5, 0.30, False),
    "eggplant": ("باذنجان", (0.60, 1.05, 0.90), 0.7, 0.45, False),
    "sugar_beet": ("بنجر السكر", (0.35, 1.20, 0.70), 0.7, 0.55, False),
    "faba_bean": ("فول", (0.50, 1.15, 0.30), 0.5, 0.45, False),
    "sugarcane": ("قصب السكر", (0.40, 1.25, 0.75), 1.2, 0.65, False),
    "olive": ("زيتون", (0.65, 0.70, 0.70), 1.2, 0.65, True),
    "citrus": ("موالح", (0.70, 0.65, 0.70), 1.2, 0.50, True),
}
STAGES = {"initial": "بداية النمو", "development": "نمو خضري", "mid_season": "إزهار وإثمار", "late_season": "نضج"}
SYSTEMS = {"drip": ("تنقيط", 0.90), "sprinkler": ("رش", 0.75), "surface": ("غمر", 0.60)}
DEVICE_ON = 49.0      # أعلى رطوبة كان الري شغال عندها في بيانات التدريب
START_ROOT_M = 0.3   # عمق الجذور في بداية النمو: تقدير من الفريق


@lru_cache(maxsize=1)
def load():
    """يحمل الموديل المتدرب، ويعيد تدريبه لو غير موجود أو محفوظ بنسخة sklearn مختلفة."""
    try:
        bundle = joblib.load(tm.MODEL)
        if bundle["sklearn"] == sklearn.__version__:
            return bundle
    except Exception:  # ملف ناقص أو من نسخة لا تُقرأ
        pass
    print("إعادة تدريب الموديل على نسخة المكتبات الحالية...")
    tm.train()
    return joblib.load(tm.MODEL)


def crop_scale(water_pct, limit_pct):
    """يحوّل رطوبة التربة لمقياس بيانات التدريب.

    جهاز بيانات التدريب بيشغّل الري عند 49% أو أقل. فنخلي حد عطش المحصول يقابل 49،
    والتربة المليانة تقابل 100، والجافة تقابل 0.
    """
    if water_pct <= limit_pct:
        return DEVICE_ON * water_pct / limit_pct
    return DEVICE_ON + (100 - DEVICE_ON) * (water_pct - limit_pct) / (100 - limit_pct)


def decide(scaled, d):
    """قرار الموديل المتدرب. لو الحرارة أو الرطوبة غير متاحة، نطبق حد التشغيل مباشرة."""
    tmax, tmin, humidity = (_number(d.get(k), -20, 100) for k in ("temperature_max_c", "temperature_min_c", "humidity_pct"))
    if None in (tmax, tmin, humidity):
        return scaled <= DEVICE_ON, "threshold"
    bundle = load()
    X = pd.DataFrame([[scaled, (tmax + tmin) / 2, humidity]], columns=tm.FEATURES)
    return bool(bundle["model"].predict(X)[0]), bundle["name"]


def _code(value, table):
    text = str(value or "").strip()
    if text.lower() in table:
        return text.lower()
    return next((k for k, v in table.items() if text == (v if isinstance(v, str) else v[0])), None)


def _number(value, low, high):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and low <= x <= high else None


def crop_state(crop, stage):
    """Kc وعمق الجذور للمرحلة. المراحل المتغيرة تأخذ متوسط بدايتها ونهايتها."""
    _, (start, mid, end), depth, _, tree = CROPS[crop]
    kc = {"initial": start, "development": (start + mid) / 2, "mid_season": mid, "late_season": (mid + end) / 2}[stage]
    young = depth if tree else min(START_ROOT_M, depth)
    return kc, {"initial": young, "development": (young + depth) / 2}.get(stage, depth)


def water_limits(crop, stage, soil, reference_et):
    """(استهلاك المحصول، الماء المتاح الكلي TAW، الجزء السهل RAW) بالمليمتر."""
    kc, root = crop_state(crop, stage)
    etc = kc * reference_et
    taw = SOILS[soil][1] * root
    p = min(max(CROPS[crop][3] + 0.04 * (5 - etc), 0.1), 0.8)
    return etc, taw, p * taw


def next_day(depletion, etc, taw, net_irrigation=0.0, rain=0.0):
    """نقص الماء في بداية اليوم التالي (مم). يستخدمه التوأم الرقمي."""
    return min(max(max(depletion - net_irrigation - rain, 0.0) + etc, 0.0), taw)


def _result(zone, status, prediction, explanation, warnings):
    return {"model_name": MODEL_NAME, "zone_id": zone,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prediction": prediction, "confidence": None, "status": status,
            "explanation": explanation, "warnings": warnings}


def _reference_et(d, problems):
    """ET0 جاهز، أو محسوب من الطقس."""
    if d.get("et0_mm_day") is not None:
        x = _number(d["et0_mm_day"], 0, 20)
        if x is None:
            problems.append("ET0 لازم يكون رقم من 0 إلى 20 مم/يوم.")
        return x
    limits = {"temperature_max_c": ("الحرارة العظمى", -5, 55), "temperature_min_c": ("الحرارة الصغرى", -10, 45),
              "humidity_pct": ("الرطوبة", 1, 100), "wind_speed_m_s": ("سرعة الرياح", 0, 30), "latitude": ("خط العرض", 20, 33)}
    v = {k: _number(d.get(k), lo, hi) for k, (_, lo, hi) in limits.items()}
    bad = [f"{limits[k][0]} ناقصة أو خارج المدى ({limits[k][1]} إلى {limits[k][2]})." for k in v if v[k] is None]
    try:
        day = Date.fromisoformat(str(d.get("date"))[:10]).timetuple().tm_yday
    except ValueError:
        bad.append("التاريخ غير صالح. اكتبه بالشكل 2025-07-15.")
    if not bad and v["temperature_max_c"] <= v["temperature_min_c"]:
        bad.append("الحرارة العظمى لازم تكون أكبر من الصغرى.")
    if bad:
        problems.extend(bad)
        return None
    return et0(v["temperature_max_c"], v["temperature_min_c"], v["humidity_pct"], v["wind_speed_m_s"], v["latitude"], day)


def predict(data: dict) -> dict:
    """crop, growth_stage, soil_type, irrigation_system, area_feddan، والطقس (أو et0_mm_day)،
    وحالة التربة: soil_water_pct (المتاح للنبات 0-100) أو days_since_irrigation.
    اختياري: pump_m3_h, rain_alert."""
    d, zone, problems, warnings = data, data.get("zone_id") or "zone_1", [], []
    crop, stage = _code(d.get("crop"), CROPS), _code(d.get("growth_stage"), STAGES)
    system = _code(d.get("irrigation_system"), SYSTEMS)
    soil_name = SOIL_ALIASES.get(str(d.get("soil_type") or "").strip().lower(), d.get("soil_type"))
    soil = _code(soil_name, SOILS)
    if soil is None and (near := _code(soil_name, SOIL_NEAREST)):
        soil = SOIL_NEAREST[near][1]
        warnings.append(f"تربة {SOIL_NEAREST[near][0]} غير موجودة في الجدول، فاستخدمنا أقرب نوع: {SOILS[soil][0]}.")
    if str(d.get("crop")).strip().lower() in ("rice", "أرز"):
        problems.append("الأرز بيتزرع في أرض مغمورة، وطريقة الحساب دي مش مناسبة ليه.")
    elif crop is None:
        problems.append("المحصول غير مدعوم. المتاح: " + "، ".join(c[0] for c in CROPS.values()))
    if stage is None:
        problems.append("مرحلة النمو غير معروفة. المتاح: " + "، ".join(STAGES.values()))
    if soil is None:
        problems.append("نوع التربة غير معروف. المتاح: " + "، ".join(s[0] for s in SOILS.values()))
    if system is None:
        problems.append("نظام الري غير معروف. المتاح: " + "، ".join(s[0] for s in SYSTEMS.values()))
    area = _number(d.get("area_feddan"), 0.01, 100000)
    if area is None:
        problems.append("المساحة لازم تكون رقم أكبر من صفر.")
    pump = None
    if d.get("pump_m3_h") is not None:
        pump = _number(d["pump_m3_h"], 0.1, 10000)
        if pump is None:
            problems.append("تصرف الطلمبة لازم يكون رقم أكبر من صفر.")
    water_pct = days = None
    if d.get("soil_water_pct") is not None:
        water_pct = _number(d["soil_water_pct"], 0, 100)
        if water_pct is None:
            problems.append("الماء المتاح في التربة لازم يكون من 0 إلى 100%.")
    else:
        days = _number(d.get("days_since_irrigation"), 0, 120)
        if days is None:
            problems.append("محتاجين الماء المتاح في التربة، أو عدد الأيام من آخر ري (0 إلى 120).")
    reference = _reference_et(d, problems)
    if problems:
        return _result(zone, "data_check", None, "لم يتم الحساب:\n- " + "\n- ".join(problems), problems)

    etc, taw, raw = water_limits(crop, stage, soil, reference)
    if water_pct is not None:
        depletion = (1 - water_pct / 100) * taw
    else:
        depletion = min(days * etc, taw)
        warnings.append("رطوبة التربة محسوبة من أيام آخر ري، بافتراض إن الأرض اتروت بالكامل والطقس ثابت. قراءة حساس أدق.")
    water_now, limit = 100 * (1 - depletion / taw), 100 * (1 - raw / taw)
    # نقيّم التربة بعد استهلاك النهارده، عشان نروي قبل العطش مش بعده
    water_tonight = max(water_now - 100 * etc / taw, 0)
    scaled = crop_scale(water_tonight, limit)
    wanted, decided_by = decide(scaled, d)
    irrigate = wanted and depletion > 0
    stressed = depletion > raw
    net = depletion if irrigate else 0.0
    gross = net / SYSTEMS[system][1]
    volume = gross / 1000 * M2_PER_FEDDAN * area
    wait = 0 if irrigate or etc <= 0 else max(1, math.floor((raw - depletion) / etc))
    if etc > raw:
        warnings.append("المحصول بيستهلك في اليوم أكتر من الماء السهل في التربة دي، فممكن يحتاج أكتر من رية في اليوم.")
    if irrigate and pump and volume / pump > 18:
        warnings.append("مدة التشغيل أطول من الوقت المناسب للري في يوم واحد. قسّم الأرض على أجزاء.")
    if d.get("rain_alert"):
        warnings.append("فيه تنبيه مطر لبكرة، بس التنبيه ضعيف. ما غيّرناش القرار، تابع النشرة الجوية.")

    head = f"{CROPS[crop][0]} ({STAGES[stage]})، تربة {SOILS[soil][0]}، ري {SYSTEMS[system][0]}، {area:g} فدان"
    if irrigate:
        lines = ["القرار: نروي النهارده", head, "", f"- الكمية: {volume:,.0f} متر مكعب ({volume / area:,.0f} للفدان)"]
        if pump:
            lines.append(f"- مدة التشغيل: حوالي {volume / pump:.1f} ساعة بطلمبة {pump:g} م³/ساعة")
        lines.append("- الوقت: قبل 10 الصبح أو بعد 4 العصر")
        why = "النبات دخل في مرحلة العطش." if stressed else "لو استنينا لبكرة، النبات هيدخل في العطش."
    else:
        lines = ["القرار: مش محتاجين نروي النهارده", head, "", f"- الري الجاي بعد حوالي {wait} يوم لو الطقس فضل كده"]
        why = "الماء الموجود في التربة كافي."
    lines += ["", f"السبب: {why}", f"- الماء المتاح في التربة دلوقتي: {water_now:.0f}%",
              f"- حد العطش للمحصول ده: {limit:.0f}%", f"- الماء الناقص من منطقة الجذور: {depletion:.0f} مم", f"- استهلاك المحصول النهارده: {etc:.1f} مم"]
    if warnings:
        lines += ["", "تنبيهات:"] + [f"- {w}" for w in warnings]
    prediction = {"irrigate": irrigate, "water_m3": round(volume, 1), "gross_mm": round(gross, 1), "net_mm": round(net, 1),
                  "duration_hours": round(volume / pump, 2) if pump and irrigate else None, "days_to_next": wait,
                  "depletion_mm": round(depletion, 1), "raw_mm": round(raw, 1), "taw_mm": round(taw, 1),
                  "et0_mm_day": round(reference, 2), "etc_mm_day": round(etc, 2), "stressed": stressed, "soil_water_pct": round(water_now, 1),
                  "crop_limit_pct": round(limit, 1), "decided_by": decided_by}
    return _result(zone, "ok", prediction, "\n".join(lines), warnings)


if __name__ == "__main__":
    print(json.dumps(predict({
        "zone_id": "A", "crop": "طماطم", "growth_stage": "mid_season", "soil_type": "sandy_loam", "irrigation_system": "drip",
        "area_feddan": 1, "pump_m3_h": 20, "days_since_irrigation": 5, "date": "2025-07-15", "latitude": 29.31,
        "temperature_max_c": 37, "temperature_min_c": 23, "humidity_pct": 45, "wind_speed_m_s": 3}), ensure_ascii=False, indent=2))
