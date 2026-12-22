"""واجهة عربية لتجربة موديل الري الذكي."""
import html

import gradio as gr

from smart_irrigation_predict import CROPS, SOIL_NEAREST, SOILS, STAGES, SYSTEMS, load, predict

PLACES = {"الدلتا (طنطا)": 30.79, "الجيزة": 30.04, "الفيوم": 29.31, "المنيا": 28.11, "أسوان": 24.09}


def run(crop, stage, soil, system, area, pump, days, sensor, water, place, date, tmax, tmin, humidity, wind):
    r = predict({"crop": crop, "growth_stage": stage, "soil_type": soil, "irrigation_system": system, "area_feddan": area,
                 "pump_m3_h": pump, "days_since_irrigation": days, "soil_water_pct": water if sensor else None, "latitude": PLACES[place],
                 "date": date, "temperature_max_c": tmax, "temperature_min_c": tmin, "humidity_pct": humidity,
                 "wind_speed_m_s": wind})
    card = ""
    if r["prediction"]:
        p = r["prediction"]
        color = "#0b5cad" if p["irrigate"] else "#1b6e3c"
        text = f'نروي النهارده: {p["water_m3"]:,.0f} متر مكعب' if p["irrigate"] else "مش محتاجين نروي النهارده"
        card = (f'<div style="background:#fff;border:3px solid {color};border-radius:10px;padding:16px;'
                f'text-align:center;font-size:24px;font-weight:bold;color:{color}">{text}</div>')
        facts = [("الماء المتاح في التربة", f'{p["soil_water_pct"]:.0f}%'),
                 (f"حد العطش ({crop})", f'{p["crop_limit_pct"]:.0f}%'),
                 ("استهلاك المحصول النهارده", f'{p["etc_mm_day"]:.1f} مم')]
        card += '<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:12px">' + "".join(
            f'<div style="flex:1;min-width:150px;background:#fff;border:1px solid #bbb;border-radius:10px;padding:10px;'
            f'text-align:center;color:#1b1b1b">{name}<br><b style="font-size:20px;color:#1b1b1b">{value}</b></div>'
            for name, value in facts) + "</div>"
    return (f'<div dir="rtl" style="text-align:right">{card}<div style="white-space:pre-wrap;line-height:1.9;'
            f'font-size:16px;margin-top:14px">{html.escape(r["explanation"])}</div></div>'), r


with gr.Blocks(title="AgroTwin - الري الذكي") as demo:
    gr.HTML("<style>.gradio-container, .gradio-container *{direction:rtl !important}"
            ".gradio-container input, .gradio-container textarea{text-align:right !important}"
            ".gradio-container .icon-wrap{right:auto !important;left:10px !important}</style>"
            "<h1>الري الذكي</h1><p>هل نروي النهارده؟ وبكام؟ اكتب بيانات الأرض والطقس.</p>")
    with gr.Row():
        crop = gr.Dropdown([c[0] for c in CROPS.values()], value="طماطم", label="المحصول")
        stage = gr.Dropdown(list(STAGES.values()), value="إزهار وإثمار", label="مرحلة النمو")
        soil = gr.Dropdown([s[0] for s in SOILS.values()] + [s[0] for s in SOIL_NEAREST.values()], value="لومية رملية", label="نوع التربة")
        system = gr.Dropdown([s[0] for s in SYSTEMS.values()], value="تنقيط", label="نظام الري")
    with gr.Row():
        area = gr.Number(1, label="المساحة (فدان)")
        pump = gr.Number(20, label="تصرف الطلمبة (م³/ساعة)")
        days = gr.Number(5, label="أيام من آخر ري")
    with gr.Row():
        sensor = gr.Checkbox(False, label="عندي قراءة رطوبة (تتحسب بدل أيام آخر ري)")
        water = gr.Number(50, label="الماء المتاح للنبات في التربة %")
    with gr.Row():
        place = gr.Dropdown(list(PLACES), value="الفيوم", label="المنطقة")
        date = gr.Textbox("2025-07-15", label="التاريخ")
    with gr.Row():
        tmax = gr.Number(37, label="الحرارة العظمى")
        tmin = gr.Number(23, label="الحرارة الصغرى")
        humidity = gr.Number(45, label="الرطوبة %")
        wind = gr.Number(3, label="الرياح (م/ث)")
    btn = gr.Button("احسب الري", variant="primary")
    out = gr.HTML()
    with gr.Accordion("النتيجة بصيغة JSON (للربط مع باقي الموديلات)", open=False):
        js = gr.JSON(show_label=False)
    btn.click(run, [crop, stage, soil, system, area, pump, days, sensor, water, place, date, tmax, tmin, humidity, wind],
              [out, js], api_name="predict")

if __name__ == "__main__":
    load()
    demo.launch()
