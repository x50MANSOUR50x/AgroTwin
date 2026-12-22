"""AgroTwin - موديل نظام الري: تنقيط أو رش أو غمر."""
import json
import math
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import pandas as pd
import sklearn

import train_model as tm

MODEL_NAME = "irrigation_system_recommendation"
HA_PER_FEDDAN = 0.42
LOW_CONFIDENCE = 0.6
SYSTEMS = {"drip": "تنقيط", "sprinkler": "رش", "surface": "غمر"}
CROPS = {"tomato": "طماطم", "wheat": "قمح", "maize": "ذرة", "rice": "أرز", "cotton": "قطن", "potato": "بطاطس",
         "olive": "زيتون", "citrus": "موالح", "sugarcane": "قصب السكر", "vegetables": "خضروات أخرى"}
SOILS = {"sand": "رملية", "loam": "لومية", "clay": "طينية", "silt": "سلتية"}
# أسماء موديل التربة التي لا يعرفها هذا الموديل: تتحول لأقرب نوع مع تحذير
SOIL_NEAREST = {"sandy_loam": ("loam", "لومية رملية"), "clay_loam": ("clay", "لومية طينية")}
WATER = {"canal": "ترعة", "well": "بئر", "municipal": "شبكة مياه"}
LABELS = {"type_crop": "المحصول", "type_soil": "نوع التربة", "water_source": "مصدر المياه",
          "wind_speed_m_s": "سرعة الرياح", "area_ha": "المساحة"}


@lru_cache(maxsize=1)
def load():
    """يحمل الموديل، ويعيد تدريبه لو غير موجود أو محفوظ بنسخة sklearn مختلفة."""
    try:
        bundle = joblib.load(tm.MODEL)
        if bundle["sklearn"] == sklearn.__version__:
            return bundle
    except Exception:  # ملف ناقص أو من نسخة لا تُقرأ
        pass
    print("إعادة تدريب الموديل على نسخة المكتبات الحالية...")
    tm.train()
    return joblib.load(tm.MODEL)


def _code(value, table):
    text = str(value or "").strip()
    return text.lower() if text.lower() in table else next((k for k, ar in table.items() if ar == text), None)


def _soil(value):
    text = {"sandy": "sand"}.get(str(value or "").strip().lower(), value)
    code = _code(text, SOILS)
    if code:
        return code, None
    for key, (near, ar) in SOIL_NEAREST.items():
        if str(value or "").strip().lower() == key or value == ar:
            return near, f"تربة {ar} غير موجودة في بيانات التدريب، فاستخدمنا أقرب نوع: {SOILS[near]}."
    return None, None


def _number(value, low, high):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and low <= x <= high else None


def _result(zone, status, prediction, confidence, explanation, warnings):
    return {"model_name": MODEL_NAME, "zone_id": zone,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prediction": prediction, "confidence": confidence, "status": status,
            "explanation": explanation, "warnings": warnings}


def percent(p):
    """لا نعرض 100% أو 0% لأن الموديل غير متأكد تمامًا أبدًا."""
    return "أكثر من 99%" if p > 0.99 else "أقل من 1%" if p < 0.01 else f"{p:.0%}"


def _reasons(model, X, system):
    """أكثر المدخلات دفعًا نحو النظام المختار: المعامل × القيمة، مقارنة بمتوسط باقي الأنظمة."""
    prep, clf = model[0], model[-1]
    z = prep.transform(X)
    z = z.toarray()[0] if hasattr(z, "toarray") else z[0]
    i = list(clf.classes_).index(system)
    push = (clf.coef_[i] - clf.coef_.mean(axis=0)) * z
    total = {}
    for name, v in zip(prep.get_feature_names_out(), push):
        key = next(f for f in tm.FEATURES if name.split("__", 1)[1].startswith(f))
        total[key] = total.get(key, 0) + v
    return [k for k in sorted(total, key=total.get, reverse=True) if total[k] > 0][:3]


def predict(data: dict) -> dict:
    """المدخلات: crop, soil_type, water_source, wind_speed_m_s (متوسط الموسم), area_feddan."""
    zone, problems = data.get("zone_id") or "zone_1", []
    crop, water = _code(data.get("crop"), CROPS), _code(data.get("water_source"), WATER)
    soil, soil_note = _soil(data.get("soil_type"))
    wind = _number(data.get("wind_speed_m_s"), 0, 40)
    area = _number(data.get("area_feddan"), 0.01, 100000)
    if crop is None:
        problems.append("المحصول غير مدعوم. المتاح: " + "، ".join(CROPS.values()))
    if soil is None:
        problems.append("نوع التربة غير مدعوم. المتاح: " + "، ".join(SOILS.values()))
    if water is None:
        problems.append("مصدر المياه غير معروف. المتاح: " + "، ".join(WATER.values()))
    if wind is None:
        problems.append("سرعة الرياح لازم تكون رقم من 0 إلى 40 م/ث.")
    if area is None:
        problems.append("المساحة لازم تكون رقم أكبر من صفر.")
    if problems:
        return _result(zone, "data_check", None, None, "لم يتم الاختيار:\n- " + "\n- ".join(problems), problems)

    bundle = load()
    row = {"type_crop": crop, "type_soil": soil, "water_source": water,
           "wind_speed_m_s": wind, "area_ha": area * HA_PER_FEDDAN}
    X = pd.DataFrame([row])[tm.FEATURES]
    proba = {k: float(p) for k, p in zip(bundle["model"].classes_, bundle["model"].predict_proba(X)[0])}
    system = max(proba, key=proba.get)
    confidence = proba[system]
    warnings = ["الموديل متدرب على بيانات مولدة بقواعد كتبها الفريق، وليس على مزارع حقيقية."]
    if soil_note:
        warnings.append(soil_note)
    if crop == "rice" and system == "drip":
        system = max((k for k in proba if k != "drip"), key=proba.get)
        confidence = None
        warnings.append("الموديل رشح التنقيط للأرز، واستبعدناه لأن دليل FAO يعتبره غير مناسب للأرز. راجع مختصًا.")
    names = {"wind_speed_m_s": "سرعة الرياح (متوسط الموسم)", "area_ha": "المساحة بالهكتار"}
    for k, (lo, hi) in bundle["ranges"].items():
        if not lo <= row[k] <= hi:
            warnings.append(f"{names[k]} = {row[k]:g} خارج مدى بيانات التدريب ({lo:g} إلى {hi:g}).")
    status = "ok" if confidence is not None and confidence >= LOW_CONFIDENCE else "low_confidence"

    shown = {"type_crop": CROPS[crop], "type_soil": SOILS[soil], "water_source": WATER[water],
             "wind_speed_m_s": f"{wind:g} م/ث", "area_ha": f"{area:g} فدان"}
    lines = [f"نظام الري المقترح: {SYSTEMS[system]}",
             "اختيار الموديل اتعدل، راجع التنبيهات." if confidence is None else
             f"درجة ثقة الموديل: {percent(confidence)}" + ("" if status == "ok" else " (ضعيفة، الأنظمة متقاربة)"),
             "", "أهم الأسباب:"]
    lines += [f"- {LABELS[k]}: {shown[k]}" for k in _reasons(bundle["model"], X, system)]
    lines += ["", "النسب لكل نظام: " + "، ".join(f"{SYSTEMS[k]} {percent(p)}" for k, p in sorted(proba.items(), key=lambda t: -t[1]))]
    if len(warnings) > 1:
        lines += ["", "تنبيهات:"] + [f"- {w}" for w in warnings[1:]]
    prediction = {"system": system, "probabilities": {k: round(p, 3) for k, p in proba.items()}, "inputs": row}
    return _result(zone, status, prediction, None if confidence is None else round(confidence, 3), "\n".join(lines), warnings)


if __name__ == "__main__":
    out = predict({"zone_id": "A", "crop": "طماطم", "soil_type": "لومية رملية", "water_source": "بئر",
                   "wind_speed_m_s": 3, "area_feddan": 1})
    print(json.dumps(out, ensure_ascii=False, indent=2))
