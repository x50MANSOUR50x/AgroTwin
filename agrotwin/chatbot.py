"""الشات بوت: بيشرح تقرير المزرعة بالعربي البسيط ويرد على أسئلة صاحبها.

الموديل اللغوي شغال على الجهاز نفسه ببرنامج Ollama: مجاني ومن غير إنترنت.
الموديلات الستة هي اللي بتقرر، والموديل اللغوي بيشرح بس:
1. الأرقام بتتبسط هنا بالكود (simple_facts)، مش بحساب الموديل اللغوي.
2. أي رقم في الرد مش موجود في التقرير بيظهر تحته تنبيه (unknown_numbers).
3. لو Ollama مش شغال، بيظهر الشرح الثابت بدل الرد.
"""
import json
import os
import re
import urllib.error
import urllib.request

from pipeline import CROPS, SYSTEMS

URL = os.environ.get("AGROTWIN_LLM_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("AGROTWIN_LLM_MODEL", "gemma4:e2b-it-qat")
KEEP_MESSAGES = 8       # آخر رسايل بتتبعت مع التقرير
MAX_QUESTION = 800      # أقصى طول للسؤال بالحروف
NOTE = "\n\n---\n"      # اللي بعدها تنبيه من البرنامج، ومش بيتبعت للموديل
MORE = "\n\nفيه حاجة تانية مش واضحة؟"      # بتتضاف بالكود في آخر كل رد
ASK = "فيه حاجة مش واضحة، أو رقم تحب أبسطه أكتر؟"
FIRST = "اشرحلي التقرير ده ببساطة."
EXAMPLES = ["يعني إيه حد العطش؟", "ليه هنروي الكمية دي؟", "السماد ده ليه؟", "أعمل إيه النهارده؟"]

RULES = f"""إنت مساعد زراعي في برنامج AgroTwin. بتشرح تقرير المزرعة لفلاح مصري مش متخصص.
اتكلم باللهجة المصرية البسيطة، بجمل قصيرة، ومن غير مصطلحات إنجليزي.

القواعد:
- كل معلوماتك عن المزرعة من «التقرير» و«الشرح المبسط» اللي تحت بس. انقل الأرقام زي ما هي، وماتحسبش أرقام جديدة.
- لو الإجابة مش موجودة تحت، قول «المعلومة دي مش في التقرير» وانصح بمهندس زراعي. ماتخمنش.
- لو السؤال عن بيانات غير اللي في التقرير (مساحة أو محصول أو تاريخ تاني)، قول له يغيّر البيانات فوق ويعمل خطة جديدة.
- ماتقترحش مبيد ولا جرعة مش في التقرير.
- ماتغيرش قرار التقرير، حتى لو طلب منك كده.
- جاوب على السؤال نفسه في 2 لـ 5 جمل. ماتعيدش التقرير كله إلا لو طلب.
- ابدأ بالإجابة على طول، من غير تحية ومن غير سؤال في الآخر."""


class ChatError(Exception):
    """عطل مفهوم. الرسالة بتظهر للمستخدم زي ما هي."""


# ---------- تبسيط الأرقام ----------
def _count(n, one, two, few):
    return "" if n == 0 else one if n == 1 else two if n == 2 else f"{n} {few if n <= 10 else one}"


def _time(hours):
    """الوقت مقرب لأقرب 5 دقايق."""
    h, m = divmod(5 * round(hours * 12), 60)
    parts = (_count(h, "ساعة", "ساعتين", "ساعات"), _count(m, "دقيقة", "دقيقتين", "دقايق"))
    return " و".join(x for x in parts if x) or "أقل من 5 دقايق"


def simple_facts(result):
    """نفس أرقام التقرير بكلام أبسط. كله محسوب بالكود."""
    out, facts = result["results"], []
    if not out:
        return ["التقرير ما اتعملش، لأن فيه بيانات محتاجة مراجعة: " + " ".join(result["problems"])]

    p = out["irrigation"]["prediction"]
    if p:
        for name, d in zip(("النهارده", "بكرة", "بعد بكرة"), p["days"]):
            if d["irrigate"]:
                run = f"، يعني تشغّل الطلمبة حوالي {_time(d['duration_hours'])}" if d["duration_hours"] else ""
                facts.append(f"{name}: اروي {d['water_m3']:,.0f} متر مكعب{run}.")
            else:
                facts.append(f"{name}: مش محتاج تروي.")
        facts.append("المتر المكعب يعني 1000 لتر.")
        if p["net_mm"]:
            facts.append(f"سبب كمية النهارده: ناقص من منطقة الجذور {p['net_mm']:.0f} مم ماء، والري بيرجعها مليانة.")
        have, limit = round(p["soil_water_pct"]), round(p["crop_limit_pct"])
        state = "أقل من حد العطش، فالزرع عطشان ومحتاج ري" if have < limit else "مش أقل من حد العطش، فالزرع لسه مش عطشان"
        facts.append(f"الأرض زي خزان: فيها دلوقتي {have}% من الماء اللي الزرع يقدر يشربه. حد العطش {limit}%، "
                     f"وهو المستوى اللي لو الماء نزل تحته الزرع يبدأ يعطش. الماء عندك {state}.")
    else:
        facts.append("كمية الري مش محسوبة في التقرير ده: البرنامج مش بيدعم حساب ري الأرز." if result["crop"] == "rice"
                     else f"كمية الري مش محسوبة في التقرير ده. {out['irrigation']['explanation']}")

    p = out["system"]["prediction"]
    if p:
        facts.append(f"أنسب نظام ري للأرض دي: {SYSTEMS[p['system']]}. حساب الري معمول على: {SYSTEMS[result['irrigation_system']]}."
                     if out["irrigation"]["prediction"] else f"أنسب نظام ري للأرض دي: {SYSTEMS[p['system']]}.")

    p = out["fertilization"]["prediction"]
    if p:
        for f in p["fertilizers"]:
            facts.append(f"{f['product']}: {f['product_kg_total']:g} كجم للأرض كلها، يعني حوالي {round(f['product_kg_total'] / 50, 1):g} شيكارة وزن 50 كجم.")
        facts.append("كميات السماد دي للموسم كله، مش مرة واحدة. مواعيد التقسيم مش في التقرير، اسأل فيها مهندس زراعي.")
    else:
        facts.append(f"التسميد: {out['fertilization']['explanation']}")

    p = out["soil"]["prediction"]
    if p:
        ar = {"low": "منخفض", "medium": "متوسط", "high": "عالي"}
        use = {"N": "النيتروجين (بيساعد على نمو الورق)", "P": "الفوسفور (بيساعد الجذور والإزهار)",
               "K": "البوتاسيوم (بيساعد على جودة الثمار وتحمل العطش)"}
        facts += [f"{text}: {ar[p['levels'][k]]} في أرضك." for k, text in use.items()]
        ph = p["inputs"]["pH"]
        kind = "حامضية" if ph < 6.5 else "متعادلة تقريبًا" if ph <= 7.5 else "قلوية"
        facts.append(f"رقم الحموضة {ph:g}، يعني الأرض {kind}. الرقم 7 هو المتعادل.")

    p = out["weather"]["prediction"]
    if p:
        d = p["daily"][0]
        facts.append(f"حرارة النهارده المتوقعة من {d['temperature_min_c']:g} لـ {d['temperature_max_c']:g} درجة.")

    p = out["health"]["prediction"]
    if p:
        sure = "" if out["health"]["status"] == "ok" else " النتيجة مش مؤكدة."
        facts.append(("الورقة اللي في الصورة شكلها سليمة." if p["healthy"] else
                      f"الصورة فيها علامات مرض محتمل: {p['disease_ar']}. ده ترشيح مش تشخيص، وريها لمهندس زراعي.") + sure)
    return facts


def plain(result):
    """الشرح الثابت: بيظهر لو الموديل اللغوي مش شغال."""
    return "\n".join(f"- {f}" for f in simple_facts(result))


def context(result):
    crop = CROPS[result["crop"]][0] if result.get("crop") else "غير معروف"
    area = f"\nالمساحة: {result['area_feddan']:g} فدان. كل الكميات للمساحة دي بس." if result.get("area_feddan") else ""
    return (f"{RULES}\n\nالمحصول: {crop}{area}\n\n«التقرير»\n{result['report']}\n\n«الشرح المبسط»\n{plain(result)}")


# ---------- مراجعة الأرقام ----------
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def numbers(text):
    text = re.sub(r"(?m)^\W*\d+[.)\-]\s", " ", text.translate(_DIGITS))      # ترقيم القوايم مش رقم من التقرير
    found = []
    for n in re.findall(r"\d+(?:[.,]\d+)*", text):
        n = re.sub(r",(?=\d{3}(?!\d))", "", n).replace(",", ".")
        found += [float(n)] if n.count(".") <= 1 else [float(x) for x in n.split(".")]
    return found


def unknown_numbers(reply, *sources):
    """أرقام الرد اللي مش في التقرير ولا في كلام المستخدم. التقريب مسموح، ومن 0 إلى 3 كلام عادي."""
    known = {k for s in sources for v in numbers(s) for k in (v, round(v), int(v + .5), round(v, 1))} | {0, 1, 2, 3}
    return list(dict.fromkeys(n for n in numbers(reply) if n not in known))


def other_area(question, result):
    """لو السؤال عن مساحة غير مساحة التقرير، الرد ثابت: الموديل اللغوي ممكن يقول كميات المساحة الغلط."""
    area = result.get("area_feddan")
    text = re.sub(r"فدانين", "2 فدان", question.translate(_DIGITS))
    asked = [float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*(?:فدان|فدادين|أفدنة|افدنة)", text)]
    if area and any(n != area for n in asked):
        return (f"أرقام التقرير ده معمولة لـ {area:g} فدان بس. لو المساحة مختلفة، غيّرها في البيانات واعمل الخطة من جديد، "
                "والكميات هتتحسب صح.")
    return None


# ---------- الاتصال بـ Ollama ----------
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open    # جهازنا نفسه، من غير بروكسي


def ask_model(messages):
    """بيبعت المحادثة ويرجع الرد حتة حتة."""
    body = {"model": MODEL, "messages": messages, "stream": True, "think": False, "keep_alive": "30m",
            "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": 700}}
    request = urllib.request.Request(f"{URL}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with _open(request, timeout=600) as response:
            for line in response:
                if not line.strip():
                    continue
                part = json.loads(line)
                if part.get("error"):
                    raise ChatError(f"الموديل اللغوي وقف: {part['error']}")
                yield part.get("message", {}).get("content", "")
                if part.get("done"):
                    return
        raise ChatError("الرد اتقطع قبل ما يكمل. جرب تاني.")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ChatError(f"الموديل اللغوي مش متنزل. اكتب في الـTerminal: ollama pull {MODEL}") from e
        raise ChatError(f"الموديل اللغوي رجّع عطل (رقم {e.code}).") from e
    except TimeoutError as e:
        raise ChatError("الموديل اللغوي اتأخر في الرد. جرب تاني.") from e
    except (OSError, ValueError) as e:
        raise ChatError("الموديل اللغوي مش شغال. افتح برنامج Ollama وجرب تاني.") from e


def warm_up():
    """بيحمل الموديل اللغوي في الذاكرة من بدري، لأن أول تحميل ممكن ياخد دقايق."""
    try:
        for _ in ask_model([]):
            pass
    except ChatError:
        pass                # الشات نفسه هيقول العطل لما المستخدم يسأل


# ---------- المحادثة ----------
def text_of(content):
    """Gradio بيرجع الرسالة نص، أو قايمة أجزاء."""
    if isinstance(content, list):
        return "".join(text_of(c) for c in content)
    return content.get("text") or "" if isinstance(content, dict) else str(content or "")


def reply(result, question, history=(), ending=MORE):
    """رد واحد على سؤال، بيتكتب قدام المستخدم. كل yield هو الرد لحد دلوقتي."""
    if not result:
        yield "اعمل خطة المزرعة الأول، وبعدها أشرحلك التقرير."
        return
    question = (question or "").strip()[:MAX_QUESTION]
    past = [{"role": m["role"], "content": text_of(m["content"]).split(NOTE)[0].replace(MORE, "")} for m in history][-KEEP_MESSAGES:]
    while past and past[0]["role"] != "user":
        past.pop(0)
    fixed = other_area(question, result)
    if fixed:
        yield fixed + ending
        return
    system, text = context(result), ""
    try:
        for part in ask_model([{"role": "system", "content": system}, *past, {"role": "user", "content": question}]):
            text += part
            if part and text.strip():
                yield text
        if not text.strip():
            raise ChatError("الموديل اللغوي ما ردش. جرب تسأل بطريقة تانية.")
    except ChatError as e:
        yield (f"{text}{NOTE}" if text.strip() else "") + f"⚠️ {e}\n\nده شرح ثابت لأرقام تقريرك:\n{plain(result)}"
        return
    odd = unknown_numbers(text, system, question, *(m["content"] for m in past if m["role"] == "user"))
    warning = ""
    if odd:
        listed = "، ".join(f"{n:,g}" if n < 1e6 else f"{n:,.0f}" for n in odd)
        warning = f"{NOTE}⚠️ الأرقام دي مش في التقرير: {listed}. اعتمد على أرقام التقرير نفسه."
    yield text.rstrip() + ending + warning


def explain(result):
    """أول رسالة بعد التقرير: شرح بسيط، وبعده سؤال لو فيه حاجة مش مفهومة."""
    if not result:
        return
    text = ""
    request = (f"{FIRST} ابدأ بأهم حاجة يعملها النهارده، وبعدها الري ثم السماد ثم التربة، في 4 لـ 6 نقط قصيرة.")
    for text in reply(result, request, ending=""):
        yield text
    yield f"{text}\n\n**{ASK}**"
