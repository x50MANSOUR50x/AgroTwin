"""واجهة عربية لتجربة موديل نظام الري."""
import html

import gradio as gr

from irrigation_system_predict import CROPS, SOIL_NEAREST, SOILS, SYSTEMS, WATER, load, percent, predict


def run(crop, soil, water, wind, area):
    r = predict({"crop": crop, "soil_type": soil, "water_source": water, "wind_speed_m_s": wind, "area_feddan": area})
    cards = ""
    if r["prediction"]:
        for k, p in r["prediction"]["probabilities"].items():
            on = k == r["prediction"]["system"]
            color, border = ("#1b6e3c", "3px solid #1b6e3c") if on else ("#444", "1px solid #bbb")
            cards += (f'<div style="flex:1;min-width:120px;background:#fff;border:{border};border-radius:10px;'
                      f'padding:12px;text-align:center;color:{color}">{SYSTEMS[k]}'
                      f'<br><b style="font-size:22px;color:{color}">{percent(p)}</b></div>')
    return (f'<div dir="rtl" style="text-align:right"><div style="display:flex;gap:12px;flex-wrap:wrap">{cards}</div>'
            f'<div style="white-space:pre-wrap;line-height:1.9;font-size:16px;margin-top:14px">'
            f'{html.escape(r["explanation"])}</div></div>'), r


with gr.Blocks(title="AgroTwin - نظام الري") as demo:
    gr.HTML("<style>.gradio-container, .gradio-container *{direction:rtl !important}"
            ".gradio-container input, .gradio-container textarea{text-align:right !important}"
            ".gradio-container .icon-wrap{right:auto !important;left:10px !important}</style>"
            "<h1>اختيار نظام الري</h1><p>اكتب بيانات الأرض، والموديل هيرشح تنقيط أو رش أو غمر.</p>")
    with gr.Row():
        crop = gr.Dropdown(list(CROPS.values()), value="طماطم", label="المحصول")
        soil = gr.Dropdown(list(SOILS.values()) + [ar for _, ar in SOIL_NEAREST.values()], value="رملية", label="نوع التربة")
        water = gr.Dropdown(list(WATER.values()), value="بئر", label="مصدر المياه")
    with gr.Row():
        wind = gr.Number(3, label="متوسط سرعة الرياح في الموسم (م/ث)")
        area = gr.Number(1, label="المساحة (فدان)")
    btn = gr.Button("اختار نظام الري", variant="primary")
    out = gr.HTML()
    with gr.Accordion("النتيجة بصيغة JSON (للربط مع باقي الموديلات)", open=False):
        js = gr.JSON(show_label=False)
    btn.click(run, [crop, soil, water, wind, area], [out, js], api_name="predict")

if __name__ == "__main__":
    load()
    demo.launch()
