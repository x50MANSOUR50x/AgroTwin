"""اختبارات ملف المزارع."""
import csv
from datetime import datetime

import pytest
from openpyxl import Workbook, load_workbook

import farms_file as ff

HEADER = [c[1] for c in ff.COLUMNS]
ROW = list(ff.EXAMPLES[0])


def book(tmp_path, *rows, header=HEADER):
    wb = Workbook()
    for r in ([header] if header else []) + list(rows):
        wb.active.append(r)
    wb.save(tmp_path / "f.xlsx")
    return tmp_path / "f.xlsx"


def row(**change):
    keys = [c[0] for c in ff.COLUMNS]
    return [change.get(k, v) for k, v in zip(keys, ROW)]


def test_example_file_is_current_and_runs(tmp_path):
    shipped = [i["farm"] for i in ff.read_farms(ff.HERE / "farms_example.xlsx")]
    assert shipped == [i["farm"] for i in ff.read_farms(ff.write_template(tmp_path / "t.xlsx"))]
    done = ff.run_file(ff.HERE / "farms_example.xlsx")
    assert len(done) == 8 and [i["result"]["problems"] for i in done] == [[]] * 8
    assert done[7]["result"]["results"]["irrigation"]["status"] == "skipped"      # أرز


def test_same_answer_as_the_form(tmp_path):
    direct = ff.run({"farm_id": "x", "region": "zone_fayoum_01", "date": "2025-07-15", "crop": "tomato", "growth_stage": "mid_season",
                     "area_feddan": 1, "soil_type": "sandy_loam", "N": 35, "P": 12, "K": 180, "pH": 7.9, "water_source": "well",
                     "days_since_irrigation": 5, "pump_m3_h": 20})
    for date in ("2025-07-15", datetime(2025, 7, 15)):
        assert ff.run_file(book(tmp_path, row(date=date)))[0]["result"]["report"] == direct["report"]


def test_spelling_codes_and_arabic_digits(tmp_path):
    farm = ff.read_farms(book(tmp_path, row(crop=" ذره ", region="اسوان", soil_type="CLAY", N="٣٥٫٥", pH="7,9")))[0]
    assert not farm["problems"]
    f = farm["farm"]
    assert (f["crop"], f["region"], f["soil_type"], f["N"], f["pH"]) == ("maize", "zone_aswan_01", "clay", 35.5, 7.9)


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-8", "cp1256"])
@pytest.mark.parametrize("sep", [",", ";"])
def test_csv(tmp_path, encoding, sep):
    header = [h.replace("³", "3") for h in HEADER] if encoding == "cp1256" else HEADER
    keep = slice(0, 15)                                                          # من غير عمود الطلمبة
    with open(tmp_path / "f.csv", "w", encoding=encoding, newline="") as f:
        csv.writer(f, delimiter=sep).writerows([header[keep], ROW[keep]])
    farm = ff.read_farms(tmp_path / "f.csv")[0]
    assert not farm["problems"] and farm["farm"]["crop"] == "tomato" and farm["farm"]["irrigation_system"] is None


def test_bad_rows_do_not_stop_the_file(tmp_path):
    bad = [row(farm_id="a", crop="مانجو"), row(farm_id="b", N="كتير"), row(farm_id="c", pH=None), row(farm_id="d", date="15/7/2025"),
           row(farm_id="e", days_since_irrigation=None), row(farm_id="f", area_feddan=-2), row(farm_id="g"), row(farm_id="g")]
    done = ff.run_file(book(tmp_path, *bad))
    assert [i["result"]["status"] for i in done] == ["data_check"] * 6 + ["ok", "data_check"]
    assert "مانجو" in done[0]["result"]["report"] and "صف 2" in done[0]["result"]["report"]
    out = load_workbook(ff.write_results(done, tmp_path / "r.xlsx"))
    assert out["الملخص"].max_row == 9 and out["خطة الري"].max_row == 4


def test_blank_rows_are_ignored_but_numbering_is_kept(tmp_path):
    farms = ff.read_farms(book(tmp_path, row(farm_id="a"), [None] * 16, row(farm_id="b")))
    assert [f["row"] for f in farms] == [2, 4]


def test_unreadable_files(tmp_path):
    (tmp_path / "x.xlsx").write_text("hi")
    (tmp_path / "x.txt").write_text("hi")
    (tmp_path / "e.csv").write_text("")
    for path in ("x.xlsx", "x.txt", "e.csv"):
        with pytest.raises(ValueError):
            ff.read_farms(tmp_path / path)
    with pytest.raises(ValueError, match="المحصول"):
        ff.read_farms(book(tmp_path, ROW[:3] + ROW[4:], header=HEADER[:3] + HEADER[4:]))
    with pytest.raises(ValueError, match="مكرر"):
        ff.read_farms(book(tmp_path, ROW + [1], header=HEADER + ["pH"]))
    with pytest.raises(ValueError, match="العناوين"):
        ff.read_farms(book(tmp_path))
    with pytest.raises(ValueError, match="200"):
        ff.read_farms(book(tmp_path, *[ROW] * 201))


def test_names_are_never_formulas(tmp_path):
    done = ff.run_file(book(tmp_path, row(farm_id="ok")))
    done[0]["name"] = "=1+1"
    cell = load_workbook(ff.write_results(done, tmp_path / "r.xlsx"))["الملخص"]["A2"]
    assert cell.value == "=1+1" and cell.data_type == "s"
