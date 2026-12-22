"""AgroTwin - موديل صحة النبات: يفحص صورة ورقة ويرشح المرض."""
import json
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from plant_data import eval_transform
from train_model import build

MODEL_PATH = Path(__file__).resolve().parent / "models" / "crop_health.pt"
MODEL_NAME = "crop_health"
LOW_CONFIDENCE = 0.6
# الكود، الاسم العربي، بادئة الفئة في الداتا
CROPS = {"tomato": ("طماطم", "Tomato"), "potato": ("بطاطس", "Potato"), "pepper": ("فلفل", "Pepper,_bell"),
         "maize": ("ذرة", "Corn_(maize)"), "grapes": ("عنب", "Grape"), "strawberry": ("فراولة", "Strawberry"),
         "apple": ("تفاح", "Apple"), "peach": ("خوخ", "Peach"), "cherry": ("كرز", "Cherry_(including_sour)")}
# محاصيل ليها حالة واحدة بس في الداتا، فالموديل ما يقدرش يفرق بين السليم والمريض
ONE_CLASS = {"Orange": "برتقال", "Squash": "كوسة", "Soybean": "فول صويا", "Blueberry": "توت أزرق", "Raspberry": "توت أحمر"}
# صور الحقل للمحاصيل دي فيها حالة واحدة بس، فالموديل ممكن يربط "صورة حقلية" بالحالة دي
FIELD_ONLY_HEALTHY = {"cherry", "peach", "strawberry"}
FIELD_ONLY_SICK = {"potato", "maize"}
# أزواج الموديل بيبدّل بينها بثقة عالية على صور الحقل (models/field_mistakes.csv)، فالثقة هنا مش كفاية
LOOKALIKES = {"potato": {"Early_blight", "Late_blight"},
              "maize": {"Cercospora_leaf_spot Gray_leaf_spot", "Northern_Leaf_Blight"}}
DISEASES = {
    "healthy": "سليم", "Apple_scab": "جرب التفاح", "Black_rot": "العفن الأسود", "Cedar_apple_rust": "صدأ التفاح",
    "Powdery_mildew": "البياض الدقيقي", "Cercospora_leaf_spot Gray_leaf_spot": "تبقع الأوراق الرمادي",
    "Common_rust_": "الصدأ الشائع", "Northern_Leaf_Blight": "لفحة الأوراق الشمالية",
    "Esca_(Black_Measles)": "مرض الإسكا", "Leaf_blight_(Isariopsis_Leaf_Spot)": "لفحة أوراق العنب",
    "Haunglongbing_(Citrus_greening)": "اخضرار الموالح", "Bacterial_spot": "التبقع البكتيري",
    "Early_blight": "اللفحة المبكرة", "Late_blight": "اللفحة المتأخرة", "Leaf_scorch": "احتراق الأوراق",
    "Leaf_Mold": "عفن الأوراق", "Septoria_leaf_spot": "تبقع السبتوريا",
    "Spider_mites Two-spotted_spider_mite": "العنكبوت الأحمر", "Target_Spot": "التبقع الهدفي",
    "Tomato_Yellow_Leaf_Curl_Virus": "فيروس تجعد واصفرار الأوراق", "Tomato_mosaic_virus": "فيروس الموزاييك",
}


@lru_cache(maxsize=1)
def load():
    if not MODEL_PATH.exists():
        raise SystemExit("الموديل لسه ما اتدربش. شغّل download_data.py وبعده train_model.py")
    bundle = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    net = build(bundle["arch"], len(bundle["classes"]), pretrained=False)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in bundle["state"].items()})
    return net.eval(), bundle["classes"], bundle["temperature"]


def _crop(value):
    text = str(value or "").strip()
    return text.lower() if text.lower() in CROPS else next((k for k, v in CROPS.items() if v[0] == text), None)


def _result(zone, status, prediction, confidence, explanation, warnings):
    return {"model_name": MODEL_NAME, "zone_id": zone,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prediction": prediction, "confidence": confidence, "status": status,
            "explanation": explanation, "warnings": warnings}


def _refuse(zone, message):
    return _result(zone, "data_check", None, None, f"لم يتم الفحص: {message}", [message])


def rank(logits, classes, temperature, prefix):
    """احتمالات أمراض المحصول المختار فقط، مرتبة من الأعلى."""
    ids = [i for i, c in enumerate(classes) if c.startswith(prefix + "___")]
    p = torch.softmax(logits[ids] / temperature, 0)
    return sorted(((classes[i].split("___")[1], float(v)) for i, v in zip(ids, p)), key=lambda t: -t[1])


def predict(data: dict) -> dict:
    """image (مسار أو صورة PIL)، و crop: لازم نعرف المحصول عشان نقارن بأمراضه بس."""
    zone, crop = data.get("zone_id") or "zone_1", _crop(data.get("crop"))
    if crop is None:
        return _refuse(zone, "المحصول غير مدعوم. المتاح: " + "، ".join(c[0] for c in CROPS.values()))
    image = data.get("image")
    try:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:  # ملف ناقص أو ليس صورة
        return _refuse(zone, "الصورة ناقصة أو الملف مش صورة.")
    if min(image.size) < 100:
        return _refuse(zone, "الصورة صغيرة جدًا. استخدم صورة أوضح.")
    if np.asarray(image.convert("L"), dtype=float).std() < 8:
        return _refuse(zone, "الصورة فاضية أو لون واحد. صوّر ورقة واحدة بوضوح.")

    net, classes, temperature = load()
    with torch.no_grad():
        logits = net(eval_transform()(image).unsqueeze(0))[0]
    name, prefix = CROPS[crop]
    ranked = rank(logits, classes, temperature, prefix)
    top, confidence = ranked[0]
    status = "ok" if confidence >= LOW_CONFIDENCE else "low_confidence"
    warnings = ["النتيجة ترشيح مبدئي من صورة، مش تشخيص. راجع مهندس زراعي قبل أي رش."]
    # لو الموديل، من غير ما نقوله المحصول، شايف محصول تاني: ننبه
    guess = classes[int(logits.argmax())].split("___")[0]
    if guess != prefix:
        other = next((v[0] for v in CROPS.values() if v[1] == guess), ONE_CLASS.get(guess, guess))
        warnings.append(f"الورقة شكلها أقرب لـ{other}. اتأكد من المحصول المختار ومن وضوح الصورة.")
        status = "low_confidence"

    healthy = top == "healthy"
    retake = status != "ok"
    if healthy and crop in FIELD_ONLY_HEALTHY:
        warnings.append(f"ما تعتمدش على نتيجة سليمة هنا: الموديل ما شافش أوراق {name} مريضة متصورة في الحقل.")
        status = "low_confidence"
    if top in LOOKALIKES.get(crop, ()):
        other = DISEASES[next(iter(LOOKALIKES[crop] - {top}))]
        warnings.append(f"ممكن يكون {other}: الموديل بيخلط بين المرضين دول. لازم مهندس زراعي يحدد النوع.")
        status = "low_confidence"
    if not healthy and crop in FIELD_ONLY_SICK:
        warnings.append(f"الموديل ما شافش أوراق {name} سليمة متصورة في الحقل، فممكن يقول على ورقة سليمة إنها مريضة.")
    title = "الورقة شكلها سليمة" if healthy else f"مرض محتمل: {DISEASES[top]}"
    lines = [f"{name}: {title}", f"درجة الثقة: {min(confidence, 0.99):.0%}" + ("" if status == "ok" else " (النتيجة غير مؤكدة)"),
             "", "أقرب الاحتمالات:"]
    lines += [f"- {DISEASES[d]}: {min(p, 0.99):.0%}" for d, p in ranked[:3]]
    if retake:
        lines += ["", "جرّب صورة تانية: ورقة واحدة، إضاءة كويسة، ومن قريب."]
    lines += ["", "تنبيهات:"] + [f"- {w}" for w in warnings]
    prediction = {"crop": crop, "disease": top, "disease_ar": DISEASES[top], "healthy": healthy,
                  "top": [{"disease": d, "probability": round(p, 3)} for d, p in ranked[:3]]}
    return _result(zone, status, prediction, round(confidence, 3), "\n".join(lines), warnings)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("الاستخدام: python crop_health_predict.py leaf.jpg tomato")
    print(json.dumps(predict({"image": sys.argv[1], "crop": sys.argv[2]}), ensure_ascii=False, indent=2))
