"""AgroTwin - موديل التسميد: كمية السماد من جداول وزارة الزراعة (2003) المنشورة في تقرير FAO 2005."""
import csv
import json
import math
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "data" / "malr_rates.csv"
MODEL_NAME = "smart_fertilization"
HA_PER_FEDDAN = 0.42
BAG_KG = 50
# العنصر في الجدول: (رمزه في موديل التربة، اسمه، السماد، نسبة العنصر في السماد)
NUTRIENTS = {
    "n": ("N", "النيتروجين", "يوريا 46%", 0.46),
    "p2o5": ("P", "الفوسفور", "سوبر فوسفات أحادي 15%", 0.15),
    "k2o": ("K", "البوتاسيوم", "سلفات بوتاسيوم 48%", 0.48),
}
LEVELS = {"low": "منخفض", "medium": "متوسط", "high": "عالي"}
ALIASES = {"corn": "maize", "paddy": "rice", "tomatoes": "tomato", "potatoes": "potato", "grape": "grapes"}
DOUBTFUL = {
    "citrus_7_10": "أرقام الموالح في السن ده مطابقة لأرقام التفاح والكمثرى في المصدر، وممكن تكون خطأ فيه.",
    "citrus_over_10": "أرقام الموالح في السن ده مطابقة لأرقام التفاح والكمثرى في المصدر، وممكن تكون خطأ فيه.",
    "banana_permanent": "كمية النيتروجين للموز عالية جدًا مقارنة بباقي الجدول. راجع مختصًا قبل الاستخدام.",
}


@lru_cache(maxsize=1)
def load():
    with open(TABLE, encoding="utf-8-sig", newline="") as f:
        return {r["crop_key"]: r for r in csv.DictReader(f)}


def find_crop(name):
    """يرجع كل صفوف المحصول المطابقة: صف واحد = معروف، أكثر = نحتاج العمر أو المنطقة."""
    text, table = str(name or "").strip(), load()
    key = text.lower().replace(" ", "_")
    key = ALIASES.get(key, key)
    if key in table:
        return [key]
    if not text:
        return []
    return [k for k, r in table.items()
            if text == r["crop_ar"] or text == r["crop_ar"].split(" (")[0] or k.startswith(key + "_")]


def _result(zone, status, prediction, explanation, warnings):
    return {"model_name": MODEL_NAME, "zone_id": zone,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prediction": prediction, "confidence": None, "status": status,
            "explanation": explanation, "warnings": warnings}


def _refuse(zone, message):
    return _result(zone, "data_check", None, f"لم يتم الحساب: {message}", [message])


def predict(data: dict) -> dict:
    """المدخلات: crop, area_feddan, و soil_levels (اختياري، من موديل التربة: {"N": "low", ...})."""
    zone, table = data.get("zone_id") or "zone_1", load()
    keys = find_crop(data.get("crop"))
    if not keys:
        return _refuse(zone, "المحصول غير موجود في جداول الوزارة.")
    if len(keys) > 1:
        return _refuse(zone, "حدد النوع أو العمر أو المنطقة: " + "، ".join(table[k]["crop_ar"] for k in keys))
    try:
        area = float(data.get("area_feddan"))
    except (TypeError, ValueError):
        area = math.nan
    if not (math.isfinite(area) and 0 < area <= 100000):
        return _refuse(zone, "المساحة لازم تكون رقم أكبر من صفر.")
    levels = data.get("soil_levels") or {}
    if any(k not in ("N", "P", "K") or v not in LEVELS for k, v in levels.items()):
        return _refuse(zone, "مستويات التربة لازم تكون low أو medium أو high لكل من N وP وK.")

    row, items = table[keys[0]], []
    warnings = ["الجرعات متوسطات قومية من 2003. راجع التوصية الحالية لوزارة الزراعة قبل التطبيق."]
    for col, (symbol, name, product, fraction) in NUTRIENTS.items():
        lo, hi = float(row[f"{col}_min"]), float(row[f"{col}_max"])
        level = levels.get(symbol)
        # نتحرك داخل مدى الوزارة فقط: تربة منخفضة = أعلى المدى، عالية = أقل المدى، غير ذلك = النص
        rate = {"low": hi, "high": lo}.get(level, (lo + hi) / 2)
        if rate == 0:
            continue
        nutrient = rate * HA_PER_FEDDAN
        product_kg = nutrient / fraction
        items.append({"nutrient": symbol, "product": product, "nutrient_kg_per_feddan": round(nutrient, 1),
                      "product_kg_per_feddan": round(product_kg, 1), "product_kg_total": round(product_kg * area, 1),
                      "bags_50kg_total": round(product_kg * area / BAG_KG, 1), "adjusted_by_soil": level in ("low", "high") and lo != hi})
        if level == "high":
            warnings.append(f"التربة عالية في {name}. راجع مختصًا، ممكن تحتاج أقل من الجرعة المكتوبة.")
        elif level == "low" and lo == hi:
            warnings.append(f"التربة منخفضة في {name}، لكن الجدول فيه رقم واحد للمحصول ده، فالجرعة ما اتغيرتش.")
    for col, (symbol, name, *_ ) in NUTRIENTS.items():
        if float(row[f"{col}_max"]) == 0 and levels.get(symbol) == "low":
            warnings.append(f"التربة منخفضة في {name}، والجدول مفيهوش جرعة ليه للمحصول ده. راجع مختصًا.")
    if keys[0] in DOUBTFUL:
        warnings.append(DOUBTFUL[keys[0]])

    lines = [f"خطة التسميد: {row['crop_ar']}، المساحة {area:g} فدان", "", "الكمية للموسم كله (مش دفعة واحدة):"]
    lines += [f"- {i['product']}: {i['product_kg_per_feddan']:g} كجم للفدان، الإجمالي {i['product_kg_total']:g} كجم "
              f"(حوالي {i['bags_50kg_total']:g} شيكارة 50 كجم)" for i in items]
    moved = [i for i in items if i["adjusted_by_soil"]]
    if moved:
        lines += ["", "تعديل حسب تحليل التربة، داخل مدى الوزارة:"]
        lines += [f"- {i['product']}: مستوى التربة {LEVELS[levels[i['nutrient']]]}، فاخترنا "
                  f"{'أعلى' if levels[i['nutrient']] == 'low' else 'أقل'} المدى." for i in moved]
    lines += ["", "تنبيهات:"] + [f"- {w}" for w in warnings]
    prediction = {"crop": keys[0], "area_feddan": area, "period": "whole_season", "fertilizers": items,
                  "source": f"FAO 2005, {row['source_table']} (MALR 2003)"}
    return _result(zone, "ok", prediction, "\n".join(lines), warnings)


if __name__ == "__main__":
    out = predict({"zone_id": "B", "crop": "قمح", "area_feddan": 3, "soil_levels": {"N": "low", "P": "medium", "K": "high"}})
    print(json.dumps(out, ensure_ascii=False, indent=2))
