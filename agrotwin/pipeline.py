"""ربط موديلات AgroTwin: بيانات المزرعة تدخل مرة واحدة، وكل موديل ياخد ناتج اللي قبله.

الترتيب: التربة ← الطقس ← نظام الري ← التسميد ← الري الذكي (3 أيام) ← صحة النبات ← التقرير.
لو موديل وقف، الباقي يكمل، والتقرير يقول إيه اللي ناقص.
"""
import json
from datetime import datetime, timedelta, timezone

import models

# لكل محصول: الاسم، واسمه في كل موديل (None = الموديل ده مش بيدعمه)
CROPS = {
    "tomato": ("طماطم", "tomato", "tomato", "tomato", "tomato"),
    "potato": ("بطاطس", "potato", "potato", "potato", "potato"),
    "pepper": ("فلفل", "vegetables", "pepper", "pepper", "pepper"),
    "eggplant": ("باذنجان", "vegetables", "eggplant", "eggplant", None),
    "wheat": ("قمح", "wheat", "wheat", "wheat", None),
    "maize": ("ذرة", "maize", "maize", "maize", "maize"),
    "cotton": ("قطن", "cotton", "cotton", "cotton", None),
    "sugarcane": ("قصب السكر", "sugarcane", "sugarcane", "sugarcane", None),
    "barley": ("شعير", None, "barley", "barley", None),
    "sugar_beet": ("بنجر السكر", None, "sugar_beet", "sugar_beet", None),
    "faba_bean": ("فول", None, "faba_bean", "faba_bean", None),
    "olive": ("زيتون", "olive", None, "olive", None),
    "citrus_1_3": ("موالح (1-3 سنين)", "citrus", "citrus_1_3", "citrus", None),
    "citrus_3_7": ("موالح (3-7 سنين)", "citrus", "citrus_3_7", "citrus", None),
    "citrus_7_10": ("موالح (7-10 سنين)", "citrus", "citrus_7_10", "citrus", None),
    "citrus_over_10": ("موالح (أكبر من 10 سنين)", "citrus", "citrus_over_10", "citrus", None),
    "rice": ("أرز", "rice", "rice", None, None),
}
STEPS = {"soil": "التربة", "weather": "الطقس", "system": "نظام الري", "fertilization": "التسميد",
         "irrigation": "الري الذكي", "health": "صحة النبات"}
SYSTEMS = {"drip": "تنقيط", "sprinkler": "رش", "surface": "غمر"}


def _skip(name, message, status="skipped"):
    return {"model_name": name, "prediction": None, "confidence": None, "status": status, "explanation": message, "warnings": []}


def _run(name, call):
    """يشغل خطوة. أي عطل فيها يتسجل ومش بيوقف الباقي."""
    try:
        return call()
    except (Exception, SystemExit) as e:  # SystemExit: موديل لسه ما اتدربش
        return _skip(name, f"{STEPS[name]}: حصل عطل ({e}).", "error")


def season_of(day):
    """شتوي من نوفمبر لأبريل، وصيفي في الباقي (تقسيم مبسط)."""
    return "winter" if day.month in (11, 12, 1, 2, 3, 4) else "summer"


def _history(region, day, days):
    """الطقس المسجل في الأيام اللي قبل النهارده."""
    _, df = models.get("weather").load()
    start = day - timedelta(days=days)
    return df[(df["zone_id"] == region) & (df["timestamp"] >= start) & (df["timestamp"] < day)]


def stress(depletion, taw, raw):
    """معامل الإجهاد Ks (FAO-56 معادلة 84): النبات العطشان بيستهلك أقل، لحد صفر لما الماء المتاح يخلص."""
    return 1.0 if depletion <= raw else max(0.0, (taw - depletion) / (taw - raw))


def water_today(farm, day, crop):
    """نقص ماء التربة الصبح: من الحساس، أو بحساب كل يوم من آخر ري بطقسه الحقيقي."""
    irr = models.get("irrigation")
    soil = irr._code(irr.SOIL_ALIASES.get(farm["soil_type"], farm["soil_type"]), irr.SOILS) or irr.SOIL_NEAREST[farm["soil_type"]][1]
    taw = irr.water_limits(crop, farm["growth_stage"], soil, 5)[1]
    if farm.get("soil_water_pct") is not None:
        pct = float(farm["soil_water_pct"])
        if not 0 <= pct <= 100:
            raise ValueError("الماء المتاح في التربة لازم يكون من 0 إلى 100%")
        return (1 - pct / 100) * taw, taw, "sensor"
    days = int(farm["days_since_irrigation"])
    if not 0 <= days <= 120:
        raise ValueError("عدد الأيام من آخر ري لازم يكون من 0 إلى 120")
    past = _history(farm["region"], day, days)
    if len(past) < days:
        raise ValueError("بيانات الطقس ناقصة في الأيام من آخر ري")
    depletion = 0.0
    for r in past.sort_values("timestamp").itertuples():
        reference = irr.et0(r.temperature_max_c, r.temperature_min_c, r.humidity_pct, r.wind_speed_m_s, r.latitude,
                            r.timestamp.dayofyear, solar=r.solar_radiation_mj_m2)
        etc, _, raw = irr.water_limits(crop, farm["growth_stage"], soil, reference)
        depletion = irr.next_day(depletion, stress(depletion, taw, raw) * etc, taw, rain=r.rainfall_mm)
    return depletion, taw, "daily_balance"


def irrigation_plan(farm, day, crop, system, forecast):
    """قرار الري للنهارده واليومين اللي بعده. قرار كل يوم بيغيّر حالة التربة لليوم اللي بعده."""
    irr = models.get("irrigation")
    depletion, taw, source = water_today(farm, day, crop)
    latitude = float(_history(farm["region"], day, 30)["latitude"].iloc[0])
    days, first = [], None
    for w in forecast:
        r = irr.predict({
            "zone_id": farm["farm_id"], "crop": crop, "growth_stage": farm["growth_stage"], "soil_type": farm["soil_type"],
            "irrigation_system": system, "area_feddan": farm["area_feddan"], "pump_m3_h": farm.get("pump_m3_h"),
            "soil_water_pct": max(0.0, min(100.0, 100 * (1 - depletion / taw))), "date": w["date"], "latitude": latitude,
            "temperature_max_c": w["temperature_max_c"], "temperature_min_c": w["temperature_min_c"],
            "humidity_pct": w["humidity_pct"], "wind_speed_m_s": w["wind_speed_m_s"], "rain_alert": bool(w["rain_expected"])})
        if r["status"] != "ok":
            return r
        p = r["prediction"]
        first = first or r
        days.append({"date": w["date"], "irrigate": p["irrigate"], "water_m3": p["water_m3"], "duration_hours": p["duration_hours"],
                     "soil_water_pct": p["soil_water_pct"], "crop_limit_pct": p["crop_limit_pct"], "etc_mm_day": p["etc_mm_day"]})
        used = stress(depletion - p["net_mm"], taw, p["raw_mm"]) * p["etc_mm_day"]
        depletion = irr.next_day(depletion, used, taw, p["net_mm"])
    return {**first, "prediction": {**first["prediction"], "days": days, "soil_water_source": source}}


def _check(farm):
    """مراجعة البيانات المشتركة قبل تشغيل أي موديل."""
    problems, day = [], None
    if farm.get("crop") not in CROPS:
        problems.append("المحصول غير مدعوم.")
    try:
        day = datetime.fromisoformat(str(farm.get("date"))[:10])
    except ValueError:
        problems.append("التاريخ غير صالح. اكتبه بالشكل 2025-07-15.")
    try:
        if not 0 < float(farm.get("area_feddan")) <= 100000:
            raise ValueError
    except (TypeError, ValueError):
        problems.append("المساحة لازم تكون رقم أكبر من صفر.")
    if farm.get("soil_type") not in models.get("soil").SOIL_TYPES:
        problems.append("نوع التربة غير معروف.")
    if farm.get("irrigation_system") not in (None, *SYSTEMS):
        problems.append("نظام الري غير معروف.")
    if farm.get("growth_stage") not in models.get("irrigation").STAGES:
        problems.append("مرحلة النمو غير معروفة.")
    if farm.get("soil_water_pct") is None and farm.get("days_since_irrigation") is None:
        problems.append("محتاجين عدد الأيام من آخر ري، أو قراءة رطوبة التربة.")
    return problems, day


def run(farm: dict) -> dict:
    """يشغل كل الموديلات على مزرعة واحدة ويرجع النتايج والتقرير."""
    farm = {"farm_id": "farm_1", **farm}
    problems, day = _check(farm)
    if problems:
        return {"farm_id": farm["farm_id"], "status": "data_check", "results": {}, "problems": problems,
                "report": "لم يتم التشغيل:\n- " + "\n- ".join(problems)}
    crop_ar, system_crop, fert_crop, water_crop, health_crop = CROPS[farm["crop"]]
    out = {}

    out["soil"] = _run("soil", lambda: models.get("soil").predict({
        **{k: farm.get(k) for k in ("N", "P", "K", "pH", "soil_type")}, "zone_id": farm["farm_id"], "crop": crop_ar,
        "season": farm.get("season") or season_of(day)}))

    # التوقع مبني على البيانات لحد امبارح، فأول يوم فيه هو النهارده
    out["weather"] = _run("weather", lambda: models.get("weather").predict(
        {"zone_id": farm.get("region"), "date": str((day - timedelta(days=1)).date())}))

    def choose_system():
        if system_crop is None:
            return _skip("system", f"موديل نظام الري مش بيدعم {crop_ar}.")
        wind = float(_history(farm["region"], day, 90)["wind_speed_m_s"].mean())
        soil = "sandy_loam" if farm["soil_type"] == "calcareous" else farm["soil_type"]
        return models.get("system").predict({"zone_id": farm["farm_id"], "crop": system_crop, "soil_type": soil,
                                             "water_source": farm.get("water_source"), "wind_speed_m_s": round(wind, 1),
                                             "area_feddan": farm["area_feddan"]})
    out["system"] = _run("system", choose_system)

    levels = out["soil"]["prediction"]["levels"] if out["soil"]["prediction"] else {}
    out["fertilization"] = _run("fertilization", lambda: models.get("fertilization").predict(
        {"zone_id": farm["farm_id"], "crop": fert_crop, "area_feddan": farm["area_feddan"], "soil_levels": levels})
        if fert_crop else _skip("fertilization", f"مفيش جرعة لـ{crop_ar} في جدول الوزارة."))

    # النظام الموجود فعلًا في الأرض أهم من المقترح
    suggested = (out["system"]["prediction"] or {}).get("system")
    system = farm.get("irrigation_system") or suggested

    def irrigate():
        if water_crop is None:
            return _skip("irrigation", f"حساب الري مش مناسب لـ{crop_ar}.")
        if not out["weather"]["prediction"]:
            return _skip("irrigation", "الري محتاج توقع الطقس، وهو مش متاح.")
        if system is None:
            return _skip("irrigation", "اختار نظام الري الموجود في الأرض عشان نحسب الكمية.")
        return irrigation_plan(farm, day, water_crop, system, out["weather"]["prediction"]["daily"])
    out["irrigation"] = _run("irrigation", irrigate)

    if farm.get("leaf_image") is None:
        out["health"] = _skip("health", "مفيش صورة ورقة.")
    elif health_crop is None:
        out["health"] = _skip("health", f"موديل صحة النبات مش بيدعم {crop_ar}.")
    else:
        out["health"] = _run("health", lambda: models.get("health").predict(
            {"zone_id": farm["farm_id"], "crop": health_crop, "image": farm["leaf_image"]}))

    failed = [s for s in STEPS if out[s]["status"] in ("error", "data_check")]
    result = {"farm_id": farm["farm_id"], "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "status": "partial" if failed else "ok", "crop": farm["crop"], "area_feddan": float(farm["area_feddan"]), "date": str(day.date()),
              "irrigation_system": system, "results": out, "problems": [out[s]["explanation"] for s in failed]}
    result["report"] = report(farm, result)
    return result


def report(farm, result):
    """تقرير ثابت بالعربي. هو البديل لو الـLLM مش شغال، والمرجع اللي بنراجع أرقامه عليه."""
    out, crop = result["results"], CROPS[farm["crop"]][0]
    ltr = "\u200e"
    lines = [f"تقرير المزرعة: {crop}، {float(farm['area_feddan']):g} فدان، يوم {ltr}{result['date']}", ""]

    lines.append("الري")
    p = out["irrigation"]["prediction"]
    if p:
        for i, d in enumerate(p["days"]):
            name = ("النهارده", "بكرة", "بعد بكرة")[i] if i < 3 else d["date"]
            if d["irrigate"]:
                time = f"، حوالي {d['duration_hours']:.1f} ساعة تشغيل" if d["duration_hours"] else ""
                lines.append(f"- {name}: نروي {d['water_m3']:,.0f} متر مكعب{time}")
            else:
                lines.append(f"- {name}: مش محتاجين نروي")
        lines.append(f"- الماء المتاح في التربة النهارده {p['soil_water_pct']:.0f}%، وحد العطش {p['crop_limit_pct']:.0f}%")
    else:
        lines.append(f"- {out['irrigation']['explanation']}")
    used, suggested = result["irrigation_system"], (out["system"]["prediction"] or {}).get("system")
    if suggested and used != suggested:
        lines.append(f"- النظام الموجود {SYSTEMS[used]}، والأنسب للأرض {SYSTEMS[suggested]}")
    elif suggested:
        lines.append(f"- نظام الري المناسب: {SYSTEMS[suggested]}")

    lines += ["", "التسميد (للموسم كله)"]
    p = out["fertilization"]["prediction"]
    lines += [f"- {f['product']}: {f['product_kg_per_feddan']:g} كجم للفدان، الإجمالي {f['product_kg_total']:g} كجم"
              for f in p["fertilizers"]] if p else [f"- {out['fertilization']['explanation']}"]

    lines += ["", "التربة"]
    p = out["soil"]["prediction"]
    if p:
        ar = {"low": "منخفض", "medium": "متوسط", "high": "عالي"}
        lines.append("- " + "، ".join(f"{n} {ar[p['levels'][k]]}" for k, n in (("N", "النيتروجين"), ("P", "الفوسفور"), ("K", "البوتاسيوم"))))
        lines.append(f"- رقم الحموضة {p['inputs']['pH']:g}")
    else:
        lines.append(f"- {out['soil']['explanation']}")

    lines += ["", "الطقس"]
    p = out["weather"]["prediction"]
    lines += [f"- {ltr}{d['date']}: من {d['temperature_min_c']:g} إلى {d['temperature_max_c']:g} درجة"
              for d in p["daily"]] if p else [f"- {out['weather']['explanation']}"]
    if p and p["daily"][0]["rain_expected"]:
        lines.append("- تنبيه مطر النهارده، بس التنبيه ضعيف. تابع النشرة الجوية")

    if out["health"]["status"] != "skipped" or farm.get("leaf_image") is not None:
        lines += ["", "صحة النبات"]
        p = out["health"]["prediction"]
        if p:
            sure = "" if out["health"]["status"] == "ok" else " (غير مؤكد)"
            lines.append(f"- {'الورقة شكلها سليمة' if p['healthy'] else 'مرض محتمل: ' + p['disease_ar']}{sure}")
        else:
            lines.append(f"- {out['health']['explanation']}")

    lines += ["", "تنبيهات"]
    lines += [f"- {name}: {w}" for s, name in STEPS.items() if out[s]["prediction"] for w in out[s]["warnings"]]
    lines.append("- النظام استرشادي، ومش بديل عن مهندس زراعي.")
    return "\n".join(lines)


EXAMPLE = {"farm_id": "A", "region": "zone_fayoum_01", "date": "2025-07-15", "crop": "tomato", "growth_stage": "mid_season",
           "soil_type": "sandy_loam", "N": 35, "P": 12, "K": 180, "pH": 7.9, "water_source": "well", "area_feddan": 1,
           "pump_m3_h": 20, "days_since_irrigation": 5}

if __name__ == "__main__":
    result = run(EXAMPLE)
    print(result["report"])
    print("\nالحالة:", json.dumps({k: v["status"] for k, v in result["results"].items()}))
