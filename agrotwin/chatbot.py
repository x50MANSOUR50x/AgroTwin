"""الشات بوت: بيشرح تقرير المزرعة بالعربي البسيط ويرد على أسئلة صاحبها.

الموديل اللغوي شغال على الجهاز نفسه ببرنامج Ollama: مجاني ومن غير إنترنت.
الموديلات الستة هي اللي بتقرر، والموديل اللغوي بيشرح بس:
1. الأرقام بتتبسط هنا بالكود (simple_facts)، مش بحساب الموديل اللغوي.
2. أي رقم في الرد مش موجود في التقرير بيظهر تحته تنبيه (unknown_numbers)، وكمان لو قرار أو كمية أو وحدة
   أو مرض مخالف للتقرير (contradictions). وأسئلة الرش والمبيدات ردها ثابت (spraying).
3. لو Ollama مش شغال، بيظهر الشرح الثابت بدل الرد.
"""
import json
import os
import re
import urllib.error
import urllib.request

import models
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
- لو السؤال جديد، ماتكررش الرد اللي قبله.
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
        facts.append(f"الأرض زي خزان ماء للزرع، والخزان ده فيه دلوقتي {have}% من سعته. حد العطش {limit}%، "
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


def spraying(question, result):
    """أسئلة الرش والمبيدات والعلاج: الرد ثابت، لأن غلطة الموديل اللغوي هنا ممكن تضر. الري بالرش مش منها."""
    q = _plain(question)
    if re.search(rf"{_W}(?:ري|نظام|رشاش|رشاشات|تنقيط|غمر|سماد|يوريا){_E}", q) or not re.search(
            rf"{_W}(?:[انتي]?رش(?:ها|ه|و)?|مبيد|مبيدات|دوا|دواء|ادويه|علاج|[انتي]عالج(?:ها|ه)?){_E}", q):
        return None
    p = result["results"].get("health", {}).get("prediction") if result["results"] else None
    if not p:
        seen = "مفيش صورة ورقة في التقرير ده، فمش عارفين لو فيه مرض. لو فيه ورقة شكلها غريب، ارفع صورتها واعمل الخطة تاني."
    elif p["healthy"]:
        seen = "الورقة اللي في الصورة شكلها سليمة، ومفيش في التقرير سبب للرش."
    else:
        seen = f"الصورة فيها علامات مرض محتمل: {p['disease_ar']}. ده ترشيح مش تشخيص."
    return f"البرنامج مش بيقترح رش ولا مبيدات. {seen} قبل أي رش، وري النبات لمهندس زراعي عشان يحدد المرض والعلاج والجرعة."


# ---------- مراجعة معنى الرد ----------
_W, _E = r"(?<!\w)(?:و|ف|ب|ل|ال|لل|بال|وال)?", r"(?!\w)"
_IRRIGATE = r"(?:و|ف|ب|ل|ال|لل|ت|ه|ح)*(?:ري|[ناتي]?رو(?:ي|يها|يه|ها)?|[ناتي]سق(?:ي|يها|يه)?|سقي)(?!\w)"
_NO = rf"(?<!\w)[وفب]?(?:لا|ما|لن|ليس|مش|غير|بلاش|بدون|عدم|من غير)\s+(?:\w+\s+){{0,3}}?{_IRRIGATE}|(?<!\w)[وف]?ما?[تن]رو(?:ي)?ش(?!\w)"
_IF = r"(?<!\w)[وف]?(?:لو|لما|اذا|كان|عشان|علشان|لحد|قبل|بعد ما)(?!\w)"
_M3 = r"(\d+(?:\.\d+)?)\s*(?:متر(?:ا)?\s*مكعب|م³|م3)"
_PRODUCTS = ("يوريا", "فوسفات", "بوتاسيوم")


def _plain(text):
    """أرقام إنجليزي، ومن غير تشكيل ولا فواصل آلاف، وأ/إ/آ وة موحدين."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.translate(_DIGITS))
    return re.sub(r"[\u064b-\u0652\u0640\u200e\u200f]", "", text).translate(str.maketrans("أإآة", "اااه"))


def _day(clause):
    """0 النهارده، 1 بكرة، 2 بعد بكرة. None لو الجملة مش عن يوم واحد."""
    after = r"بعد\s*(?:بكره|بكرا|غد)\w*"
    rest = re.sub(after, " ", clause)
    days = [d for d, found in enumerate((re.search(r"النهارد|انهارد|اليوم(?!\w)", rest), re.search(rf"{_W}(?:بكره|بكرا|غدا|غد){_E}", rest),
                                         re.search(after, clause))) if found]
    return days[0] if len(days) == 1 else None


def contradictions(text, result, question=""):
    """جمل في الرد مخالفة للتقرير. بيمسك الأنواع دي بس، ومش ضمان إن باقي الكلام صح."""
    out, found, text = result["results"], [], _plain(text)
    if not out:
        return found
    p = out["irrigation"]["prediction"]
    names = ("النهارده", "بكرة", "بعد بكرة")
    if p:
        right = [f"{n}: اروي {d['water_m3']:,.0f} متر مكعب" if d["irrigate"] else f"{n}: مش محتاج تروي" for n, d in zip(names, p["days"])]
        amounts = {round(d["water_m3"]) for d in p["days"] if d["irrigate"]}
        for clause in re.split(r"[.،؛:!؟\n](?!\d)|\s(?=ثم\s)|\s(?=لكن\s)", text):
            day = _day(clause)
            if any(round(float(x)) in amounts for x in re.findall(r"(\d+(?:\.\d+)?)\s*لتر", clause)):
                found.append("كميات الري بالمتر المكعب، مش باللتر")
            if day is None or day >= len(p["days"]) or re.search(_IF, clause):
                continue
            d = p["days"][day]
            said = {round(float(x)) for x in re.findall(_M3, clause)}
            no = re.search(_NO, clause)
            yes = re.search(rf"(?<!\w){_IRRIGATE}", clause) and not no
            if (said and (not d["irrigate"] or round(d["water_m3"]) not in said)) or (no and d["irrigate"]) or (
                    not d["irrigate"] and yes and re.search(r"(?<!\w)(?:لازم|محتاج\w*|ابدا|اروي|هنروي|نروي|تروي)(?!\w)", clause)):
                found.append(right[day])
    p = out["fertilization"]["prediction"]
    if p:
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:كجم|كيلو|كغ)", text):
            kg = round(float(m[1]))
            spots = [(text.rfind(n, 0, m.start()), text.find(n, m.end()), n) for n in _PRODUCTS]
            near = {max(spots)[2]} if max(spots)[0] >= 0 else set()                          # أقرب سماد قبل الرقم
            near |= {min((a, n) for _, a, n in spots if a >= 0)[1]} if any(a >= 0 for _, a, _ in spots) else set()     # وبعده
            doses = {n: {round(f["product_kg_total"]), round(f["product_kg_per_feddan"])} for f in p["fertilizers"] for n in _PRODUCTS
                     if n in f["product"]}
            if near and any(kg in d for d in doses.values()) and not any(kg in doses.get(n, ()) for n in near):
                found += [f"{f['product']}: {f['product_kg_total']:g} كجم للأرض كلها" for f in p["fertilizers"]]
    p = out["health"]["prediction"]
    mine = _plain(p["disease_ar"]) if p and not p["healthy"] else ""
    diseases = [d for d in models.get("health").DISEASES.values() if d != "سليم"]
    if any(_plain(d) in text and _plain(d) not in mine and _plain(d) not in _plain(question) for d in diseases):
        found.append(f"المرض المحتمل في التقرير: {p['disease_ar']}" if mine else "مفيش مرض مذكور في التقرير")
    return list(dict.fromkeys(found))


def recommends_pesticide(text):
    """نصيحة برش مبيد. "ماترشش مبيد" و"البرنامج مش بيقترح مبيد" مش نصيحة."""
    return any(re.search(rf"{_W}(?:مبيد|مبيدات){_E}", c) and not re.search(r"(?<!\w)[وف]?(?:لا|مش|ما\w*|بلاش|من غير|مفيش|قبل|مهندس)(?!\w)", c)
               for c in re.split(r"[.،؛!؟\n]", _plain(text)))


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
    fixed = spraying(question, result) or other_area(question, result)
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
    if recommends_pesticide(text):
        yield spraying("مبيد", result) + ending
        return
    wrong = contradictions(text, result, question)
    if wrong:
        warning += (NOTE if not warning else "\n\n") + "⚠️ في الرد حاجة مخالفة للتقرير. الصح:\n" + "\n".join(f"- {w}" for w in wrong)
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
