"""واجهة عربية لتجربة موديل الطقس."""
import html

import gradio as gr
import pandas as pd

from weather_predict import ZONES, load, predict

CODE = {ar: z for z, ar in ZONES.items()}


def run(zone_ar, date):
    zone = CODE[zone_ar]
    r = predict({"zone_id": zone, "date": (date or "").strip() or None})
    text = html.escape(r["explanation"])
    if r["status"] != "ok":
        return f'<div dir="rtl" style="font-size:16px">{text}</div>', r
    _, df = load()
    real = df[df["zone_id"] == zone].set_index("timestamp")
    c = 'style="color:#1b1b1b"'
    cards = ""
    for d in r["prediction"]["daily"]:
        day = pd.Timestamp(d["date"])
        actual = ""
        if day in real.index:
            a = real.loc[day]
            actual = (f'<div style="margin-top:8px;padding-top:8px;border-top:1px solid #ccc;color:#1b6e3c">'
                      f'الحقيقي: {a["temperature_c"]:.1f}°، مطر {a["rainfall_mm"]:.1f} مم</div>')
        if d["rain_expected"] is None:
            rain = "المطر: توقع غير متاح"
        else:
            alert = f'تنبيه، حوالي {d["rainfall_mm"]:g} مم' if d["rain_expected"] else "لا يوجد تنبيه"
            rain = f'احتمال المطر {d["rain_probability"]:.0%}، {alert}'
        cards += (f'<div style="flex:1;min-width:200px;background:#fff;border:1px solid #bbb;border-radius:10px;'
                  f'padding:14px;line-height:1.9;color:#1b1b1b"><b {c}>{d["date"]}</b>'
                  f'<div style="font-size:28px;color:#1b1b1b">{d["temperature_c"]:g}°</div>'
                  f'<div {c}>العظمى {d["temperature_max_c"]:g}°، الصغرى {d["temperature_min_c"]:g}°</div>'
                  f'<div {c}>الرطوبة {d["humidity_pct"]:g}%، الرياح {d["wind_speed_m_s"]:g} م/ث</div>'
                  f'<div {c}>{rain}</div>{actual}</div>')
    return (f'<div dir="rtl" style="text-align:right"><div style="display:flex;gap:12px;flex-wrap:wrap">{cards}</div>'
            f'<div style="white-space:pre-wrap;line-height:1.9;font-size:16px;margin-top:14px">{text}</div></div>'), r


with gr.Blocks(title="AgroTwin - توقع الطقس") as demo:
    gr.HTML("<style>.gradio-container, .gradio-container *{direction:rtl !important}"
            ".gradio-container input, .gradio-container textarea{text-align:right !important}"
            ".gradio-container .icon-wrap{right:auto !important;left:10px !important}</style>"
            "<h1>توقع الطقس</h1><p>اختار المنطقة وآخر يوم معروف، والموديل هيتوقع الأيام اللي بعده.</p>")
    with gr.Row():
        zone = gr.Dropdown(list(CODE), value="الدلتا (طنطا)", label="المنطقة")
        date = gr.Textbox("2025-01-15", label="آخر يوم معروف (سنة-شهر-يوم)")
    btn = gr.Button("توقع الطقس", variant="primary")
    out = gr.HTML()
    with gr.Accordion("النتيجة بصيغة JSON (للربط مع باقي الموديلات)", open=False):
        js = gr.JSON(show_label=False)
    btn.click(run, [zone, date], [out, js], api_name="predict")

if __name__ == "__main__":
    load()
    demo.launch()
