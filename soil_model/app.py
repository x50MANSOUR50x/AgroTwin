"""واجهة عربية لتجربة موديل التربة."""
import html

import gradio as gr

from soil_rules import SEASONS, SOIL_TYPES, predict

COLORS = {"low": "#b3261e", "medium": "#8a5a00", "high": "#1b6e3c"}
NAMES = {"N": "النيتروجين", "P": "الفوسفور", "K": "البوتاسيوم"}
LEVELS = {"low": "منخفض", "medium": "متوسط", "high": "عالي"}


def run(n, p, k, ph, soil, crop, season):
    r = predict({"N": n, "P": p, "K": k, "pH": ph, "soil_type": soil, "crop": crop, "season": season})
    cards = ""
    if r["status"] == "ok":
        for key, lv in r["prediction"]["levels"].items():
            cards += (f'<div style="flex:1;min-width:110px;background:#fff;border:2px solid {COLORS[lv]};'
                      f'border-radius:10px;padding:10px;text-align:center;color:{COLORS[lv]}">'
                      f'{NAMES[key]}<br><b style="font-size:20px;color:{COLORS[lv]}">{LEVELS[lv]}</b></div>')
    text = html.escape(r["explanation"])
    return (f'<div dir="rtl" style="text-align:right"><div style="display:flex;gap:10px;flex-wrap:wrap">{cards}</div>'
            f'<div style="white-space:pre-wrap;line-height:1.9;font-size:16px;margin-top:14px">{text}</div></div>'), r


with gr.Blocks(title="AgroTwin - تحليل التربة") as demo:
    gr.HTML("<style>.gradio-container, .gradio-container *{direction:rtl !important}"
            ".gradio-container input, .gradio-container textarea{text-align:right !important}"
            ".gradio-container .icon-wrap{right:auto !important;left:10px !important}</style>"
            "<h1>تحليل خصوبة التربة</h1><p>اكتب نتيجة تحليل المعمل، والتقرير هيظهر بالعربي.</p>")
    with gr.Row():
        n = gr.Number(35, label="النيتروجين المتاح N (ppm)")
        p = gr.Number(12, label="الفوسفور المتاح P (ppm)")
        k = gr.Number(180, label="البوتاسيوم المتاح K (ppm)")
        ph = gr.Number(7.9, label="رقم الحموضة pH")
    with gr.Row():
        soil = gr.Dropdown(list(SOIL_TYPES.values()), value="لومية رملية", label="نوع التربة")
        crop = gr.Textbox("طماطم", label="المحصول")
        season = gr.Dropdown(list(SEASONS.values()), value="شتوي", label="الموسم")
    btn = gr.Button("اعمل التقرير", variant="primary")
    out = gr.HTML()
    with gr.Accordion("النتيجة بصيغة JSON (للربط مع باقي الموديلات)", open=False):
        js = gr.JSON(show_label=False)
    btn.click(run, [n, p, k, ph, soil, crop, season], [out, js], api_name="predict")

if __name__ == "__main__":
    demo.launch()
