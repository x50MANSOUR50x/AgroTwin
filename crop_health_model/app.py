"""واجهة عربية لتجربة موديل صحة النبات."""
import html

import gradio as gr

from crop_health_predict import CROPS, load, predict


def run(image, crop):
    r = predict({"image": image, "crop": crop})
    card = ""
    if r["prediction"]:
        p = r["prediction"]
        color = "#8a5a00" if r["status"] != "ok" else "#1b6e3c" if p["healthy"] else "#b3261e"
        text = "سليمة" if p["healthy"] else p["disease_ar"]
        note = " (غير مؤكد)" if r["status"] != "ok" else ""
        card = (f'<div style="background:#fff;border:3px solid {color};border-radius:10px;padding:16px;'
                f'text-align:center;font-size:24px;font-weight:bold;color:{color}">{text}{note}</div>')
    return (f'<div dir="rtl" style="text-align:right">{card}<div style="white-space:pre-wrap;line-height:1.9;'
            f'font-size:16px;margin-top:14px">{html.escape(r["explanation"])}</div></div>'), r


with gr.Blocks(title="AgroTwin - صحة النبات") as demo:
    gr.HTML("<style>.gradio-container, .gradio-container *{direction:rtl !important}"
            ".gradio-container input, .gradio-container textarea{text-align:right !important}"
            ".gradio-container .icon-wrap{right:auto !important;left:10px !important}</style>"
            "<h1>صحة النبات</h1><p>اختار المحصول وارفع صورة واضحة لورقة واحدة.</p>")
    with gr.Row():
        with gr.Column():
            crop = gr.Dropdown([c[0] for c in CROPS.values()], value="طماطم", label="المحصول")
            image = gr.Image(type="pil", label="صورة الورقة", height=320)
            btn = gr.Button("افحص الورقة", variant="primary")
        out = gr.HTML()
    with gr.Accordion("النتيجة بصيغة JSON (للربط مع باقي الموديلات)", open=False):
        js = gr.JSON(show_label=False)
    btn.click(run, [image, crop], [out, js], api_name="predict")

if __name__ == "__main__":
    load()
    demo.launch()
