"""الواجهة الموحدة: بيانات المزرعة مرة واحدة، وكل الموديلات مع بعض."""
import html
import tempfile
from datetime import date as date_type, timedelta
from pathlib import Path
from threading import Thread

import gradio as gr

import chatbot
import models
from farms_file import SUMMARY, run_file, summary_row, write_results, write_template
from pipeline import CROPS, SYSTEMS, run

BASE_END = "2025-12-31"  # آخر يوم في بيانات weather_model/data
LRM = "\u200e"          # يمنع ظهور التاريخ معكوس
REGIONS = {ar: k for k, ar in models.get("weather").ZONES.items()}
SOILS = {ar: k for k, ar in models.get("soil").SOIL_TYPES.items()}
STAGES = {ar: k for k, ar in models.get("irrigation").STAGES.items()}
WATER = {ar: k for k, ar in models.get("system").WATER.items()}
CROP_CODES = {v[0]: k for k, v in CROPS.items()}
AUTO = "لسه، اقترح عليّا"
SYSTEM_CODES = {AUTO: None, **{ar: k for k, ar in SYSTEMS.items()}}


def card(title, value, detail, color):
    return (f'<div style="flex:1;min-width:190px;background:#fff;border-top:6px solid {color};border-radius:10px;padding:16px;'
            f'color:#1b1b1b"><div style="color:#555">{title}</div>'
            f'<div style="font-size:23px;font-weight:bold;color:{color};margin:6px 0">{html.escape(value)}</div>'
            f'<div style="color:#1b1b1b">{html.escape(detail)}</div></div>')


def cards(result):
    out, items = result["results"], []
    p = out["irrigation"]["prediction"]
    if p:
        today = p["days"][0]
        value = f"نروي {today['water_m3']:,.0f} م³" if today["irrigate"] else "مش محتاجين نروي"
        items.append(("الري النهارده", value, f"الماء المتاح {p['soil_water_pct']:.0f}%، حد العطش {p['crop_limit_pct']:.0f}%", "#0b5cad"))
    if out["system"]["prediction"]:
        items.append(("نظام الري المناسب", SYSTEMS[out["system"]["prediction"]["system"]], "حسب المحصول والتربة والمياه", "#1b6e3c"))
    p = out["fertilization"]["prediction"]
    if p:
        f = p["fertilizers"][0]
        items.append(("السماد للموسم", f"{f['product_kg_per_feddan']:g} كجم/فدان", f["product"] + "، والباقي في التقرير", "#8a5a00"))
    p = out["soil"]["prediction"]
    if p:
        names = {"N": "نيتروجين", "P": "فوسفور", "K": "بوتاسيوم"}
        low = "، ".join(names[n] for n in p["deficient"])
        items.append(("التربة", f"ناقصها {low}" if low else "مفيش عنصر منخفض", f"رقم الحموضة {p['inputs']['pH']:g}", "#6b4226"))
    p = out["health"]["prediction"]
    if p:
        items.append(("صحة النبات", "سليمة" if p["healthy"] else p["disease_ar"],
                      "نتيجة غير مؤكدة" if out["health"]["status"] != "ok" else "ترشيح من الصورة",
                      "#1b6e3c" if p["healthy"] else "#b3261e"))
    return '<div style="display:flex;gap:14px;flex-wrap:wrap">' + "".join(card(*i) for i in items) + "</div>"


def analyse(crop, stage, area, region, date, soil, n, p, k, ph, water, system, days, sensor, soil_water, pump, image):
    result = run({"region": REGIONS[region], "date": date, "crop": CROP_CODES[crop], "growth_stage": STAGES[stage],
                  "soil_type": SOILS[soil], "N": n, "P": p, "K": k, "pH": ph, "water_source": WATER[water],
                  "irrigation_system": SYSTEM_CODES[system], "area_feddan": area, "pump_m3_h": pump or None,
                  "days_since_irrigation": days, "soil_water_pct": soil_water if sensor else None, "leaf_image": image})
    return page(result), result


def page(result):
    top = cards(result) if result["results"] else ""
    return (f'<div dir="rtl" style="text-align:right">{top}<div style="white-space:pre-wrap;line-height:1.9;font-size:16px;'
            f'margin-top:18px">{html.escape(result["report"])}</div></div>')


def farms_table(done):
    """ملخص المزارع في جدول واحد. الأعمدة كاملة في ملف النتايج."""
    head = ["المزرعة", "الحالة", "المحصول", "الري النهارده", "الماء المتاح", "نظام الري", "العناصر المنخفضة", "ملاحظات"]
    color = {"تمام": "#1b6e3c", "ناقصة": "#8a5a00"}
    cell = 'style="padding:10px 12px;border-bottom:1px solid #d0d5dd;color:#1b1b1b;vertical-align:top"'
    body = ""
    for i in done:
        s = dict(zip(SUMMARY, summary_row(i)))
        water = f"نروي {s['الكمية (م³)']:,} م³" if s["الري النهارده"] == "نروي" else s["الري النهارده"]
        have = f"{s['الماء المتاح %']}%" if s["الماء المتاح %"] is not None else None
        values = [s["المزرعة"], s["الحالة"], s["المحصول"], water, have, s["النظام المستخدم"], s["العناصر المنخفضة"], s["ملاحظات"]]
        tds = "".join(f'<td {cell}>{html.escape(str(v)) if v is not None else "-"}</td>' for v in values)
        state = html.escape(s["الحالة"])
        body += "<tr>" + tds.replace(f">{state}</td>", f'><b style="color:{color.get(state, "#b3261e")}">{state}</b></td>', 1) + "</tr>"
    ths = "".join(f'<th style="padding:10px 12px;text-align:right;color:#fff;background:#1b6e3c">{h}</th>' for h in head)
    return ('<div style="overflow-x:auto"><table dir="rtl" style="width:100%;border-collapse:collapse;background:#fff;text-align:right">'
            f"<thead><tr>{ths}</tr></thead><tbody>{body}</tbody></table></div>")


def analyse_file(path):
    """كل مزارع الملف: جدول ملخص، وتقرير لكل مزرعة، وملف نتايج للتحميل."""
    hide = gr.update(visible=False)
    if not path:
        return "اختار ملف الأول.", "", hide, "", hide, [], None
    try:
        done = run_file(path)
    except ValueError as e:
        return f"**الملف ما اتقراش:** {e}", "", hide, "", hide, [], None
    names = [(f"{i['name']} (صف {i['row']})", n) for n, i in enumerate(done)]
    good = sum(i["result"]["status"] == "ok" for i in done)
    out = write_results(done, Path(tempfile.mkdtemp()) / "farms_results.xlsx")
    results = [i["result"] for i in done]
    return (f"**اتشغلت {good} من {len(done)} مزرعة من غير مشاكل.**", farms_table(done),
            gr.update(choices=names, value=0, visible=True), page(results[0]), gr.update(value=str(out), visible=True), results, results[0])


def show_farm(n, results):
    """تقرير المزرعة المختارة من الملف."""
    if not results or n is None:
        return "", None
    return page(results[n]), results[n]


def weather_text(status, date):
    """السطر اللي فوق: طقس النهارده، ولا تاريخ مكتوب يدوي، ولا تاريخ مالوش بيانات."""
    if not status:
        return "بنحدث الطقس..."
    last, now = status["last_day"] or BASE_END, status["today"]
    newest = date_type.fromisoformat(last) + timedelta(days=1)          # الخطة محتاجة الطقس لحد اليوم اللي قبلها
    try:
        day = date_type.fromisoformat((date or "").strip())
    except ValueError:
        return "✏️ اكتب التاريخ كامل بالشكل 2025-07-15."
    if day > newest:
        why = "" if status["last_day"] else " الطقس ما اتحدثش: " + next(iter(status["failed"].values()), "سبب غير معروف") + "."
        return f"⚠️ مفيش بيانات طقس كفاية لتاريخ {LRM}{day}. آخر تاريخ ينفع {LRM}{newest}.{why}"
    if str(day) == now:
        return f"✅ الطقس متحدث لحد امبارح ({LRM}{last})، والخطة من النهارده."
    back = "" if str(newest) < now else " دوس «طقس النهارده» عشان ترجع."
    return f"✏️ **تاريخ يدوي:** الخطة على طقس يوم {LRM}{day}، مش طقس النهارده.{back}"


def update_weather(date):
    """يحدث الطقس، ويحط تاريخ النهارده لو البيانات وصلت لحد امبارح."""
    s = models.get("weather").refresh()
    ready = s["last_day"] and date_type.fromisoformat(s["last_day"]) >= date_type.fromisoformat(s["today"]) - timedelta(days=1)
    date = s["today"] if ready else date
    return weather_text(s, date), date, s


def first_message(result):
    """الشات بوت بيبدأ لوحده بشرح التقرير الجديد. الأسئلة مقفولة لحد ما يخلص، عشان السؤال ما يمسحش الشرح."""
    buttons = 2 + len(chatbot.EXAMPLES)                 # خانة السؤال، وزرار اسأل، والأمثلة
    text = "بقرأ التقرير عشان أشرحهولك... أول مرة بعد فتح الجهاز ممكن تاخد دقيقتين."
    yield [{"role": "assistant", "content": text}], *[gr.update(interactive=False)] * buttons
    for text in chatbot.explain(result):
        yield [{"role": "assistant", "content": text}], *[gr.skip()] * buttons
    yield [{"role": "assistant", "content": text}], *[gr.update(interactive=True)] * buttons


def send(question, history, result):
    question = (question or "").strip()[:chatbot.MAX_QUESTION]
    if not question:
        yield "", history
        return
    shown = [*history, {"role": "user", "content": question}]
    yield "", [*shown, {"role": "assistant", "content": "بفكر..."}]
    for text in chatbot.reply(result, question, history):
        yield "", [*shown, {"role": "assistant", "content": text}]


def chat_panel(result):
    """شات بيشرح التقرير المعروض. بيبدأ من جديد مع كل تقرير."""
    with gr.Group(visible=False) as panel:
        chat = gr.Chatbot(label="اسأل عن التقرير", height=430, rtl=True, buttons=["copy"])
        with gr.Row():
            question = gr.Textbox(show_label=False, placeholder="اكتب سؤالك عن التقرير...", scale=6, max_length=chatbot.MAX_QUESTION)
            ask = gr.Button("اسأل", variant="primary", scale=1, min_width=90)
        with gr.Row():
            examples = [gr.Button(e, size="sm") for e in chatbot.EXAMPLES]
        gr.Markdown("الشات بوت بيشرح التقرير بس وممكن يغلط. الأرقام المعتمدة هي اللي في التقرير.")
    sends = [gr.on([ask.click, question.submit], send, [question, chat, result], [question, chat], api_name=False,
                   trigger_mode="once", concurrency_id="llm")]
    sends += [b.click(send, [b, chat, result], [question, chat], api_name=False, trigger_mode="once", concurrency_id="llm")
              for b in examples]
    result.change(lambda r: gr.update(visible=bool(r)), [result], [panel], api_name=False)
    result.change(first_message, [result], [chat, question, ask, *examples], api_name=False, trigger_mode="always_last", concurrency_id="llm", cancels=sends)


with gr.Blocks(title="AgroTwin") as demo:
    gr.HTML("<style>.gradio-container, .gradio-container *{direction:rtl !important}"
            ".gradio-container input, .gradio-container textarea{text-align:right !important}"
            ".gradio-container .icon-wrap{right:auto !important;left:10px !important}</style>"
            "<h1>AgroTwin: خطة المزرعة</h1><p>اكتب بيانات الأرض مرة واحدة، وكل الموديلات هتشتغل عليها.</p>")
    with gr.Tab("مزرعة واحدة"):
        with gr.Row(equal_height=True):
            weather_note = gr.Markdown("بنحدث الطقس...")
            weather_btn = gr.Button("طقس النهارده", size="sm", scale=0, min_width=130)
        weather_state = gr.State(None)
        with gr.Row():
            crop = gr.Dropdown(list(CROP_CODES), value="طماطم", label="المحصول")
            stage = gr.Dropdown(list(STAGES), value="إزهار وإثمار", label="مرحلة النمو")
            area = gr.Number(1, label="المساحة (فدان)")
            region = gr.Dropdown(list(REGIONS), value="الفيوم", label="المنطقة")
            date = gr.Textbox("2025-07-15", label="تاريخ الخطة")
        with gr.Row():
            soil = gr.Dropdown(list(SOILS), value="لومية رملية", label="نوع التربة")
            n = gr.Number(35, label="N (ppm)")
            p = gr.Number(12, label="P (ppm)")
            k = gr.Number(180, label="K (ppm)")
            ph = gr.Number(7.9, label="pH")
        with gr.Row():
            water = gr.Dropdown(list(WATER), value="بئر", label="مصدر المياه")
            system = gr.Dropdown(list(SYSTEM_CODES), value=AUTO, label="نظام الري الموجود")
            days = gr.Number(5, label="أيام من آخر ري", precision=0)
            pump = gr.Number(20, label="تصرف الطلمبة (م³/ساعة)")
        with gr.Row():
            sensor = gr.Checkbox(False, label="عندي قراءة رطوبة (بدل أيام آخر ري)")
            soil_water = gr.Number(50, label="الماء المتاح في التربة %")
        with gr.Accordion("صورة ورقة من النبات (اختياري)", open=False):
            image = gr.Image(type="pil", label="صورة ورقة واحدة", height=260)
        btn = gr.Button("اعمل خطة المزرعة", variant="primary")
        out = gr.HTML()
        with gr.Accordion("تفاصيل النتايج (JSON)", open=False):
            js = gr.JSON(show_label=False)
        chat_panel(js)
        btn.click(analyse, [crop, stage, area, region, date, soil, n, p, k, ph, water, system, days, sensor, soil_water, pump, image],
                  [out, js], api_name="plan")
    with gr.Tab("ملف Excel"):
        gr.HTML("<p>نزّل ملف الأمثلة، واكتب مزارعك بنفس الأعمدة، وارفعه. كل صف مزرعة.</p>")
        with gr.Row():
            gr.DownloadButton("نزّل ملف الأمثلة", value=str(write_template(Path(tempfile.mkdtemp()) / "farms_example.xlsx")))
            upload = gr.File(label="ملف المزارع (xlsx أو csv)", file_types=[".xlsx", ".csv"], type="filepath", height=140)
        file_btn = gr.Button("شغّل كل المزارع", variant="primary")
        message, results, chosen = gr.Markdown(), gr.State([]), gr.State(None)
        table = gr.HTML()
        download = gr.DownloadButton("نزّل النتايج كلها (Excel)", visible=False)
        choose = gr.Dropdown([], label="اعرض تقرير مزرعة", visible=False)
        file_out = gr.HTML()
        file_btn.click(analyse_file, [upload], [message, table, choose, file_out, download, results, chosen], api_name="plan_file")
        choose.input(show_farm, [choose, results], [file_out, chosen], api_name=False)
        chat_panel(chosen)

    weather_btn.click(update_weather, [date], [weather_note, date, weather_state], api_name=False)
    demo.load(update_weather, [date], [weather_note, date, weather_state], api_name=False)
    date.change(weather_text, [weather_state, date], [weather_note], api_name=False, show_progress="hidden", trigger_mode="always_last")

if __name__ == "__main__":
    models.get("weather").load()
    Thread(target=chatbot.warm_up, daemon=True).start()
    demo.launch()
