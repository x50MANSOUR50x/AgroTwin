"""قراءة مزارع من ملف Excel أو CSV، وتشغيل كل الموديلات عليها، وكتابة النتايج في ملف Excel.

    python farms_file.py farms_example.xlsx      النتيجة: farms_results.xlsx
    python farms_file.py --template              يعمل farms_example.xlsx من الأول
"""
import csv
import io
import sys
from datetime import date, datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.properties import PageSetupProperties

import models
from pipeline import CROPS, STEPS, SYSTEMS, run

HERE = Path(__file__).resolve().parent
MAX_FARMS = 200
SHEET = "المزارع"


def _choices():
    return {"crop": {k: v[0] for k, v in CROPS.items()}, "growth_stage": models.get("irrigation").STAGES,
            "region": models.get("weather").ZONES, "soil_type": models.get("soil").SOIL_TYPES,
            "water_source": models.get("system").WATER, "irrigation_system": SYSTEMS}


# الاسم في الكود، عنوان العمود، إجباري؟، شرح
COLUMNS = [
    ("farm_id", "اسم المزرعة", True, "أي اسم يميزها، وما يتكررش."),
    ("region", "المنطقة", True, "من القايمة. الطقس بييجي على أساسها."),
    ("date", "التاريخ", True, "بالشكل 2025-07-15، ولحد آخر يوم في بيانات الطقس."),
    ("crop", "المحصول", True, "من القايمة."),
    ("growth_stage", "مرحلة النمو", True, "من القايمة."),
    ("area_feddan", "المساحة (فدان)", True, "رقم أكبر من صفر."),
    ("soil_type", "نوع التربة", True, "من القايمة."),
    ("N", "N (ppm)", True, "من تحليل التربة."),
    ("P", "P (ppm)", True, "من تحليل التربة."),
    ("K", "K (ppm)", True, "من تحليل التربة."),
    ("pH", "pH", True, "من تحليل التربة."),
    ("water_source", "مصدر المياه", True, "من القايمة."),
    ("irrigation_system", "نظام الري الموجود", False, "لو فاضي، البرنامج يقترح نظام ويحسب عليه."),
    ("days_since_irrigation", "أيام من آخر ري", False, "0 يعني الأرض لسه مروية. لازم ده أو العمود اللي بعده."),
    ("soil_water_pct", "الماء المتاح في التربة %", False, "لو فيه حساس، من 0 إلى 100. وبناخد بيه بدل الأيام."),
    ("pump_m3_h", "تصرف الطلمبة (م³/ساعة)", False, "لو فاضي، مش هنحسب ساعات التشغيل."),
]
NUMBERS = {"area_feddan", "N", "P", "K", "pH", "days_since_irrigation", "soil_water_pct", "pump_m3_h"}

EXAMPLES = [
    ("مزرعة 1", "الفيوم", "2025-07-15", "طماطم", "إزهار وإثمار", 1, "لومية رملية", 35, 12, 180, 7.9, "بئر", None, 5, None, 20),
    ("مزرعة 2", "الدلتا (طنطا)", "2025-02-20", "قمح", "إزهار وإثمار", 5, "طينية", 30, 9, 260, 7.8, "ترعة", "غمر", 20, None, 60),
    ("مزرعة 3", "المنيا", "2025-07-01", "ذرة", "إزهار وإثمار", 3, "لومية طينية", 45, 11, 200, 7.7, "ترعة", "غمر", 9, None, 50),
    ("مزرعة 4", "الجيزة", "2025-01-10", "بطاطس", "نمو خضري", 2, "رملية", 25, 14, 120, 7.4, "بئر", "رش", 3, None, 30),
    ("مزرعة 5", "أسوان", "2025-06-10", "قصب السكر", "إزهار وإثمار", 10, "لومية", 50, 12, 210, 7.6, "ترعة", "غمر", 10, None, 120),
    ("مزرعة 6", "الدلتا (طنطا)", "2025-06-25", "قطن", "نمو خضري", 4, "طينية", 85, 16, 270, 8.0, "ترعة", None, 0, None, 60),
    ("مزرعة 7", "الجيزة", "2025-05-05", "فلفل", "إزهار وإثمار", 1.5, "لومية رملية", 60, 18, 160, 7.2, "شبكة مياه", "تنقيط", None, 45, 15),
    ("مزرعة 8", "الدلتا (طنطا)", "2025-07-20", "أرز", "إزهار وإثمار", 2, "طينية", 40, 10, 240, 7.9, "ترعة", "غمر", 4, None, 60),
]


# ---------- القراءة ----------
def _plain(value):
    """توحيد الكتابة: أ/إ/آ وة وى والمسافات، عشان 'ذره' تتقري 'ذرة'."""
    text = "".join(c for c in str(value) if c not in "\u200e\u200f\ufeff\u0640")
    return " ".join(text.translate(str.maketrans("أإآةى", "اااهي")).lower().split())


def _number(value):
    if isinstance(value, bool):
        raise ValueError
    return float(str(value).strip().replace("٫", ".").replace(",", ".").rstrip("%٪"))


def _rows(path):
    """كل صفوف الملف كقايمة، من Excel أو CSV."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1256")       # CSV محفوظ من Excel بالعربي
        first = text.split("\n", 1)[0]
        return [r for r in csv.reader(io.StringIO(text), delimiter=max(",;\t", key=first.count))]
    if path.suffix.lower() != ".xlsx":
        raise ValueError("الملف لازم يكون xlsx أو csv.")
    try:
        book = load_workbook(path, data_only=True, read_only=True)
    except Exception as e:
        raise ValueError("الملف مش بيفتح. اتأكد إنه ملف Excel سليم.") from e
    try:
        sheet = book[SHEET] if SHEET in book.sheetnames else book.worksheets[0]
        return [list(r) for r in sheet.iter_rows(values_only=True)]
    finally:
        book.close()


def read_farms(path):
    """يرجع قايمة: {row, farm, problems}. الصف اللي فيه غلط بيتسجل، ومش بيوقف باقي المزارع."""
    rows = _rows(path)
    empty = lambda v: v is None or not str(v).strip()  # noqa: E731
    rows = [(i, r) for i, r in enumerate(rows, 1) if not all(empty(v) for v in r)]
    if not rows:
        raise ValueError("الملف فاضي.")
    names = {_plain(ar): key for key, ar, _, _ in COLUMNS} | {key.lower(): key for key, *_ in COLUMNS}
    header = [names.get(_plain(v)) if not empty(v) else None for v in rows[0][1]]
    missing = [ar for key, ar, needed, _ in COLUMNS if needed and key not in header]
    if missing:
        raise ValueError("أعمدة ناقصة في أول صف: " + "، ".join(missing))
    if len({h for h in header if h}) < len([h for h in header if h]):
        raise ValueError("فيه عمود مكرر في أول صف.")
    if len(rows) == 1:
        raise ValueError("الملف فيه العناوين بس، ومفيش مزارع.")
    if len(rows) - 1 > MAX_FARMS:
        raise ValueError(f"أقصى عدد {MAX_FARMS} مزرعة في الملف الواحد.")

    codes = {key: {_plain(ar): k for k, ar in ch.items()} | {k.lower(): k for k in ch} for key, ch in _choices().items()}
    title = {key: ar for key, ar, _, _ in COLUMNS}
    needed = {key for key, _, need, _ in COLUMNS if need}
    farms, seen = [], set()
    for number, row in rows[1:]:
        farm, problems = {}, []
        for key, value in zip(header, row):
            if key is None:
                continue
            if empty(value):
                farm[key] = None
                if key in needed:
                    problems.append(f"{title[key]}: فاضي.")
            elif key in codes:
                farm[key] = codes[key].get(_plain(value))
                if farm[key] is None:
                    problems.append(f"{title[key]}: \"{value}\" مش في القايمة.")
            elif key in NUMBERS:
                try:
                    farm[key] = _number(value)
                except ValueError:
                    problems.append(f"{title[key]}: \"{value}\" مش رقم.")
            elif key == "date":
                farm[key] = str(value.date() if isinstance(value, datetime) else value).strip()
            else:
                farm[key] = f"{value:g}" if isinstance(value, float) else str(value).strip()
        name = farm.get("farm_id")
        if name and name in seen:
            problems.append(f"اسم المزرعة \"{name}\" مكرر.")
        seen.add(name)
        farms.append({"row": number, "farm": farm, "problems": problems})
    return farms


# ---------- التشغيل ----------
def run_file(path):
    done = []
    for item in read_farms(path):
        farm = item["farm"]
        name = farm.get("farm_id") or f"صف {item['row']}"
        if item["problems"]:
            result = {"farm_id": name, "status": "data_check", "results": {}, "problems": item["problems"],
                      "report": f"لم يتم تشغيل المزرعة (صف {item['row']}):\n- " + "\n- ".join(item["problems"])}
        else:
            try:
                result = run(farm)
            except Exception as e:  # noqa: BLE001  مزرعة واحدة ما توقفش الملف كله
                result = {"farm_id": name, "status": "error", "results": {}, "problems": [str(e)], "report": f"حصل عطل: {e}"}
        done.append({"row": item["row"], "name": name, "farm": farm, "result": result})
    return done


STATUS = {"ok": "تمام", "partial": "ناقصة", "data_check": "راجع البيانات", "error": "عطل"}
SUMMARY = ["المزرعة", "الحالة", "المحصول", "المساحة (فدان)", "الري النهارده", "الكمية (م³)", "ساعات التشغيل", "الماء المتاح %",
           "حد العطش %", "النظام المستخدم", "النظام المقترح", "العناصر المنخفضة", "ملاحظات"]


def summary_row(item):
    farm, r, out = item["farm"], item["result"], item["result"]["results"]
    get = lambda step: (out.get(step) or {}).get("prediction") or {}  # noqa: E731
    irrigation, system, soil = get("irrigation"), get("system"), get("soil")
    today = irrigation["days"][0] if irrigation else {}
    elements = {"N": "نيتروجين", "P": "فوسفور", "K": "بوتاسيوم"}
    notes = list(r["problems"]) + [out[s]["explanation"] for s in STEPS
                                   if s != "health" and out.get(s, {}).get("status") == "skipped"]
    return [item["name"], STATUS[r["status"]], CROPS[farm["crop"]][0] if farm.get("crop") else None, farm.get("area_feddan"),
            ("نروي" if today["irrigate"] else "مش محتاجين") if today else None, round(today["water_m3"]) if today else None,
            round(today["duration_hours"], 1) if today.get("duration_hours") else None,
            round(irrigation["soil_water_pct"]) if irrigation else None, round(irrigation["crop_limit_pct"]) if irrigation else None,
            SYSTEMS.get(r.get("irrigation_system")), SYSTEMS.get(system.get("system")),
            ("، ".join(elements[n] for n in soil["deficient"]) or "مفيش") if soil else None, " ".join(notes) or None]


# ---------- الكتابة ----------
FONT = "Arial"
HEAD = PatternFill("solid", fgColor="1B6E3C")
OPTIONAL = PatternFill("solid", fgColor="6B7280")
LINE = Border(*[Side(style="thin", color="D0D5DD")] * 4)
STATE_FILL = {"تمام": "E3F4E8", "ناقصة": "FFF3D6", "راجع البيانات": "FBE3E1", "عطل": "FBE3E1"}


def _sheet(book, title, header, rows, widths, optional=()):
    ws = book.create_sheet(title)
    ws.sheet_view.rightToLeft = True
    ws.sheet_view.showGridLines = False
    for y, row in enumerate([header, *rows], 1):
        for x, value in enumerate(row, 1):
            c = ws.cell(y, x, value)
            if isinstance(value, str):
                c.data_type = "s"             # اسم بيبدأ بـ = يفضل نص، مش معادلة
            c.font = Font(name=FONT, size=11, bold=y == 1, color="FFFFFF" if y == 1 else "1B1B1B")
            c.alignment = Alignment(horizontal="center" if y == 1 or not isinstance(value, str) else "right",
                                    vertical="center", wrap_text=True, readingOrder=2)
            c.border = LINE
            if y == 1:
                c.fill = OPTIONAL if x - 1 in optional else HEAD
    for x, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(x)].width = w
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = "B2"
    ws.page_setup.orientation, ws.page_setup.fitToHeight = "landscape", 0
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    return ws


def write_template(path):
    book = Workbook()
    book.remove(book.active)
    optional = [i for i, c in enumerate(COLUMNS) if not c[2]]
    rows = [[date.fromisoformat(v) if i == 2 else v for i, v in enumerate(r)] for r in EXAMPLES]
    ws = _sheet(book, SHEET, [c[1] for c in COLUMNS], rows, [16, 16, 13, 24, 16, 12, 15, 10, 10, 10, 9, 14, 15, 13, 15, 16], optional)
    choices, keys = _choices(), [c[0] for c in COLUMNS]
    lists = _sheet(book, "القوايم", [COLUMNS[keys.index(k)][1] for k in choices],
                   [[(list(v.values()) + [None] * 20)[i] for v in choices.values()] for i in range(max(map(len, choices.values())))],
                   [26] * len(choices))
    for x, (key, values) in enumerate(choices.items(), 1):
        col = get_column_letter(x)
        dv = DataValidation(type="list", formula1=f"'{lists.title}'!${col}$2:${col}${len(values) + 1}", allow_blank=True)
        dv.errorTitle, dv.error, dv.showErrorMessage = "اختيار غير موجود", "اختار من القايمة.", True
        ws.add_data_validation(dv)
        dv.add(f"{get_column_letter(keys.index(key) + 1)}2:{get_column_letter(keys.index(key) + 1)}{MAX_FARMS + 1}")
    for y in range(2, MAX_FARMS + 2):
        ws.cell(y, 3).number_format = "yyyy-mm-dd"
    guide = [[ar, "إجباري" if need else "اختياري", text] for _, ar, need, text in COLUMNS]
    guide += [["ملحوظة", None, "الـ8 مزارع أمثلة من الفريق للتجربة، مش قياسات من مزارع حقيقية. امسحها واكتب بياناتك."],
              ["ملحوظة", None, "كل صف مزرعة. ما تغيرش عناوين الأعمدة. الأخضر إجباري والرمادي اختياري."]]
    _sheet(book, "التعليمات", ["العمود", "إجباري؟", "الشرح"], guide, [28, 12, 75])
    book._sheets = [book[SHEET], book["التعليمات"], book["القوايم"]]
    book.save(path)
    return path


def write_results(done, path):
    book = Workbook()
    book.remove(book.active)
    ws = _sheet(book, "الملخص", SUMMARY, [summary_row(i) for i in done], [18, 15, 22, 12, 14, 12, 12, 12, 12, 13, 13, 24, 60])
    for y in range(2, ws.max_row + 1):
        ws.cell(y, 2).fill = PatternFill("solid", fgColor=STATE_FILL[ws.cell(y, 2).value])
    plan, fertilizer, reports = [], [], []
    for i in done:
        out = i["result"]["results"]
        if out and out["irrigation"]["prediction"]:
            plan += [[i["name"], date.fromisoformat(d["date"]), "نروي" if d["irrigate"] else "مش محتاجين", d["water_m3"],
                      d["duration_hours"], d["soil_water_pct"], d["crop_limit_pct"]] for d in out["irrigation"]["prediction"]["days"]]
        if out and out["fertilization"]["prediction"]:
            fertilizer += [[i["name"], f["product"], f["product_kg_per_feddan"], f["product_kg_total"]]
                           for f in out["fertilization"]["prediction"]["fertilizers"]]
        reports.append([i["name"], i["result"]["report"]])
    ws = _sheet(book, "خطة الري", ["المزرعة", "اليوم", "القرار", "الكمية (م³)", "ساعات التشغيل", "الماء المتاح %", "حد العطش %"],
                plan, [18, 14, 15, 14, 14, 14, 14])
    for row in ws.iter_rows(min_row=2):
        row[1].number_format = "yyyy-mm-dd"
        for c in row[3:]:
            c.number_format = "#,##0.0"
    _sheet(book, "التسميد", ["المزرعة", "السماد", "كجم للفدان", "الإجمالي (كجم)"], fertilizer, [18, 32, 14, 16])
    ws = _sheet(book, "التقارير", ["المزرعة", "التقرير"], reports, [18, 110])
    for y in range(2, ws.max_row + 1):
        ws.cell(y, 2).alignment = Alignment(horizontal="right", vertical="top", wrap_text=True, readingOrder=2)
        ws.row_dimensions[y].height = min(409, 15.5 * (ws.cell(y, 2).value.count("\n") + 2))
    book.save(path)
    return path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("الاستخدام: python farms_file.py farms_example.xlsx")
    if sys.argv[1] == "--template":
        sys.exit(f"اتحفظ {write_template(HERE / 'farms_example.xlsx')}")
    try:
        results = run_file(sys.argv[1])
    except (ValueError, OSError) as error:
        sys.exit(f"الملف ما اتقراش: {error}")
    for item in results:
        print(" | ".join("-" if v is None else str(v) for v in summary_row(item)[:8]))
    print("اتحفظ", write_results(results, "farms_results.xlsx"))
