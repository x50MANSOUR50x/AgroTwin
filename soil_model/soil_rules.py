"""AgroTwin - موديل 1: تقييم خصوبة التربة بالقواعد.

المدخلات : N, P, K (جزء في المليون ppm، الصورة المتاحة) و pH، ونوع التربة والمحصول والموسم.
المخرجات : قاموس موحد فيه تصنيف كل عنصر وتقرير بالعربي.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

MODEL_NAME = "soil_fertility_rules"

# حدود اختبار التربة المستخدمة في مصر (ppm): أقل من الأول = منخفض، أكبر من الثاني = عالي.
# المصدر: Soil Fertility Status ... El-Kharaga Oasis, New Valley, Egypt (انظر README).
LIMITS = {
    "N": ("النيتروجين", 40, 80),
    "P": ("الفوسفور", 10, 15),
    "K": ("البوتاسيوم", 150, 250),
}

# تصنيف USDA-NRCS لرقم الحموضة: (أعلى قيمة في الفئة، الكود، الاسم)
PH_CLASSES = [
    (5.5, "strongly_acid", "حامضية شديدة"),
    (6.5, "acid", "حامضية"),
    (7.3, "neutral", "متعادلة"),
    (7.8, "slightly_alkaline", "قلوية خفيفة"),
    (8.4, "moderately_alkaline", "قلوية متوسطة"),
    (9.0, "strongly_alkaline", "قلوية شديدة"),
    (14.0, "very_strongly_alkaline", "قلوية شديدة جدًا"),
]

# حدود لكشف أخطاء الإدخال والوحدات فقط، اختيار هندسي وليست من مرجع زراعي.
INPUT_RANGE = {"N": (0, 500), "P": (0, 300), "K": (0, 3000), "pH": (3, 11)}

SOIL_TYPES = {
    "sandy": "رملية", "sandy_loam": "لومية رملية", "loam": "لومية",
    "clay_loam": "لومية طينية", "clay": "طينية", "calcareous": "جيرية",
}
SEASONS = {"winter": "شتوي", "summer": "صيفي", "nili": "نيلي"}
LEVEL_AR = {"low": "منخفض", "medium": "متوسط", "high": "عالي"}
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")


def _number(value):
    """يحول القيمة لرقم (يقبل الأرقام العربية)، ويرجع None لو مش رقم صالح."""
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(str(value).strip().translate(_DIGITS))
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _code(value, table):
    """يقبل الكود الإنجليزي أو الاسم العربي ويرجع الكود، أو None."""
    text = str(value or "").strip()
    if text.lower() in table:
        return text.lower()
    return next((k for k, ar in table.items() if ar == text), None)


def classify_nutrient(name, value):
    _, low, high = LIMITS[name]
    return "low" if value < low else "high" if value > high else "medium"


def classify_ph(value):
    ph = float(Decimal(str(value)).quantize(Decimal("0.1"), ROUND_HALF_UP))
    return next((code, ar) for top, code, ar in PH_CLASSES if ph <= top)


def _result(zone_id, status, prediction, explanation, warnings):
    return {
        "model_name": MODEL_NAME,
        "zone_id": zone_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prediction": prediction,
        "confidence": None,  # قواعد ثابتة، فمفيش نسبة ثقة إحصائية
        "status": status,    # ok أو data_check
        "explanation": explanation,
        "warnings": warnings,
    }


def _report(v, levels, ph_ar, soil, crop, season):
    lines = [f"تقرير خصوبة التربة: {crop}"]
    lines.append(f"نوع التربة: {SOIL_TYPES[soil]} | الموسم: {SEASONS[season]}")
    lines += ["", "نتيجة التحليل:"]
    for n, (ar, low, high) in LIMITS.items():
        lines.append(f"- {ar}: {v[n]:g} ppm، {LEVEL_AR[levels[n]]} (المتوسط من {low} إلى {high})")
    lines.append(f"- رقم الحموضة pH: {v['pH']:g}، تربة {ph_ar}")

    lines += ["", "معنى النتيجة:"]
    by = {lv: [LIMITS[n][0] for n in LIMITS if levels[n] == lv] for lv in LEVEL_AR}
    if by["low"]:
        lines.append(f"- نقص في: {'، '.join(by['low'])}. له الأولوية في خطة التسميد.")
    if by["medium"]:
        lines.append(f"- مستوى متوسط: {'، '.join(by['medium'])}. يحتاج متابعة وتسميد حسب المحصول.")
    if by["high"]:
        lines.append(f"- مستوى عالي: {'، '.join(by['high'])}. راجع الكمية قبل أي إضافة.")
    if v["pH"] >= 7.85:
        lines.append("- القلوية العالية قد تقلل استفادة النبات من الفوسفور والحديد والزنك.")
    elif v["pH"] < 5.55:
        lines.append("- الحموضة العالية قد تضر المحصول، راجع مهندس زراعي.")
    if soil in ("sandy", "calcareous"):
        lines.append("- الأراضي الرملية والجيرية في مصر غالبًا فقيرة في الفوسفور والبوتاسيوم والعناصر الصغرى.")
    lines += ["", "كمية السماد للفدان تُحدد من موديل التسميد، وليس من هذا التقرير."]
    return "\n".join(lines)


def predict(data: dict) -> dict:
    """يقيم عينة تربة واحدة. لا يصنف أي عينة بياناتها ناقصة أو غير منطقية."""
    zone = data.get("zone_id") or "zone_1"
    values, problems = {}, []
    for key, (lo, hi) in INPUT_RANGE.items():
        x = _number(data.get(key))
        if x is None:
            problems.append(f"قيمة {key} ناقصة أو ليست رقمًا.")
        elif not lo <= x <= hi:
            problems.append(f"قيمة {key} = {x:g} خارج المدى المقبول ({lo} إلى {hi}). راجع الوحدة.")
        else:
            values[key] = x
    soil = _code(data.get("soil_type"), SOIL_TYPES)
    season = _code(data.get("season"), SEASONS)
    crop = str(data.get("crop") or "").strip()
    if soil is None:
        problems.append("نوع التربة غير معروف. المتاح: " + "، ".join(SOIL_TYPES.values()))
    if season is None:
        problems.append("الموسم غير معروف. المتاح: " + "، ".join(SEASONS.values()))
    if not crop:
        problems.append("اسم المحصول ناقص.")
    if problems:
        return _result(zone, "data_check", None, "لم يتم التقييم:\n- " + "\n- ".join(problems), problems)

    levels = {n: classify_nutrient(n, values[n]) for n in LIMITS}
    ph_code, ph_ar = classify_ph(values["pH"])
    prediction = {
        "levels": levels,
        "ph_class": ph_code,
        "deficient": [n for n in LIMITS if levels[n] == "low"],
        "inputs": {**values, "soil_type": soil, "crop": crop, "season": season},
    }
    warnings = ["الحدود عامة للتربة المصرية وليست خاصة بكل محصول."]
    return _result(zone, "ok", prediction, _report(values, levels, ph_ar, soil, crop, season), warnings)


if __name__ == "__main__":
    sample = {"zone_id": "A", "N": 35, "P": 12, "K": 180, "pH": 7.9,
              "soil_type": "sandy_loam", "crop": "طماطم", "season": "winter"}
    out = predict(sample)
    print(out["explanation"], "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))
