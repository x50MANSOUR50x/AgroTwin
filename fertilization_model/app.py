"""واجهة عربية لتجربة موديل التسميد."""
import html

import gradio as gr

from fertilization_predict import LEVELS, load, predict

CODES = {ar: k for k, ar in LEVELS.items()}
CHOICES = ["غير معروف", *CODES]


def run(crop, area, n, p, k):
    levels = {s: CODES[v] for s, v in zip("NPK", (n, p, k)) if v in CODES}
    r = predict({"crop": crop, "area_feddan": area, "soil_levels": levels})
    cards = ""
    if r["prediction"]:
        for f in r["prediction"]["fertilizers"]:
            cards += (f'<div style="flex:1;min-width:170px;background:#fff;border:2px solid #1b6e3c;border-radius:10px;'
                      f'padding:12px;text-align:center;color:#1b1b1b">{f["product"]}'
                      f'<br><b style="font-size:24px;color:#1b6e3c">{f["product_kg_per_feddan"]:g}</b>'
                      f'<br>كجم للفدان</div>')
    return (f'<div dir="rtl" style="text-align:right"><div style="display:flex;gap:12px;flex-wrap:wrap">{cards}</div>'
            f'<div style="white-space:pre-wrap;line-height:1.9;font-size:16px;margin-top:14px">'
            f'{html.escape(r["explanation"])}</div></div>'), r


with gr.Blocks(title="AgroTwin - التسميد") as demo:
    gr.HTML("<style>.gradio-container, .gradio-container *{direction:rtl !important}"
            ".gradio-container input, .gradio-container textarea{text-align:right !important}"
            ".gradio-container .icon-wrap{right:auto !important;left:10px !important}</style>"
            "<h1>خطة التسميد</h1><p>اختار المحصول والمساحة. لو عندك نتيجة موديل التربة، اختار مستوى كل عنصر.</p>")
    with gr.Row():
        crop = gr.Dropdown([r["crop_ar"] for r in load().values()], value="قمح", label="المحصول")
        area = gr.Number(3, label="المساحة (فدان)")
    with gr.Row():
        n = gr.Dropdown(CHOICES, value="منخفض", label="النيتروجين في التربة")
        p = gr.Dropdown(CHOICES, value="متوسط", label="الفوسفور في التربة")
        k = gr.Dropdown(CHOICES, value="متوسط", label="البوتاسيوم في التربة")
    btn = gr.Button("احسب السماد", variant="primary")
    out = gr.HTML()
    with gr.Accordion("النتيجة بصيغة JSON (للربط مع باقي الموديلات)", open=False):
        js = gr.JSON(show_label=False)
    btn.click(run, [crop, area, n, p, k], [out, js], api_name="predict")

if __name__ == "__main__":
    demo.launch()
