"""يقيس الموديل على صور الاختبار الحقلية بنفس طريقة الواجهة (المحصول معروف).   python evaluate.py

بيحفظ الأرقام في models/field_report.json، والصور الغلط في models/field_mistakes.csv عشان تراجعها بعينك.
"""
import csv
import json
from collections import defaultdict

from crop_health_predict import CROPS, DISEASES, FIELD_ONLY_HEALTHY, FIELD_ONLY_SICK, MODEL_PATH, predict
from plant_data import DATA, list_images


def share(part, whole):
    return round(part / whole, 3) if whole else None


def main():
    code = {v[1]: k for k, v in CROPS.items()}
    rows, skipped = [], 0
    for path in list_images(DATA / "field" / "test"):
        prefix, truth = path.parent.name.split("___")
        if prefix not in code:          # محاصيل الواجهة مش بتدعمها
            skipped += 1
            continue
        r = predict({"image": str(path), "crop": code[prefix]})
        p = r["prediction"]
        rows.append({"code": code[prefix], "crop": CROPS[code[prefix]][0], "truth": truth, "guess": p["disease"] if p else "refused",
                     "top3": [t["disease"] for t in p["top"]] if p else [], "status": r["status"],
                     "confidence": r["confidence"], "file": str(path)})

    good = [r for r in rows if r["guess"] == r["truth"]]
    sure = [r for r in rows if r["status"] == "ok"]
    fair = [r for r in rows if r["code"] not in FIELD_ONLY_HEALTHY]                    # فيها أكتر من إجابة ممكنة
    mixed = [r for r in fair if r["code"] not in FIELD_ONLY_SICK]                      # فيها سليم ومريض
    sick_right = [r for r in mixed if (r["guess"] == "healthy") == (r["truth"] == "healthy") and r["guess"] != "refused"]
    summary = {
        "images": len(rows), "skipped_unsupported_crops": skipped, "accuracy_all": share(len(good), len(rows)),
        "fair_images": len(fair), "accuracy_fair": share(sum(r["guess"] == r["truth"] for r in fair), len(fair)),
        "mixed_images": len(mixed),
        "truth_in_top3": share(sum(r["truth"] in r["top3"] for r in fair), len(fair)),
        "healthy_or_sick_accuracy": share(len(sick_right), len(mixed)),
        "sure_share": share(len(sure), len(rows)),
        "accuracy_when_sure": share(sum(r["guess"] == r["truth"] for r in sure), len(sure)),
        "accuracy_when_not_sure": share(sum(r["guess"] == r["truth"] for r in rows if r["status"] != "ok"), len(rows) - len(sure))}

    crops = defaultdict(list)
    for r in rows:
        crops[r["crop"]].append(r["guess"] == r["truth"])
    summary["by_crop"] = {c: {"images": len(v), "accuracy": share(sum(v), len(v))} for c, v in crops.items()}

    pct = lambda x: "-" if x is None else f"{x:.1%}"  # noqa: E731
    print(f"صور الاختبار: {len(rows)} (اتسابت {skipped} صورة لمحاصيل مش مدعومة)\n")
    print(f"الدقة على كل الصور:              {pct(summary['accuracy_all'])}")
    print(f"الدقة من غير الكرز والخوخ والفراولة: {pct(summary['accuracy_fair'])}  ({len(fair)} صورة) <-- الرقم اللي نعرضه")
    print(f"الإجابة الصح ضمن أول 3:          {pct(summary['truth_in_top3'])}")
    print(f"تحديد سليمة ولا مريضة:           {pct(summary['healthy_or_sick_accuracy'])}  ({len(mixed)} صورة: طماطم وفلفل وعنب وتفاح)")
    print(f"نسبة الصور اللي الموديل واثق فيها: {pct(summary['sure_share'])}")
    print(f"الدقة وهو واثق:                  {pct(summary['accuracy_when_sure'])}")
    print(f"الدقة وهو غير مؤكد:              {pct(summary['accuracy_when_not_sure'])}\n")
    single = {CROPS[c][0]: "  (كل صورها سليمة، فالرقم مش دليل)" for c in FIELD_ONLY_HEALTHY}
    for c, v in sorted(summary["by_crop"].items(), key=lambda t: -(t[1]["accuracy"] or 0)):
        print(f"  {pct(v['accuracy']):>6s}  ({v['images']:2d} صورة)  {c}{single.get(c, "")}")

    wrong = sorted((r for r in rows if r["guess"] != r["truth"]), key=lambda r: -(r["confidence"] or 0))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(MODEL_PATH.parent / "field_mistakes.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["المحصول", "الصح", "الموديل قال", "الثقة", "الحالة", "الصورة"])
        for r in wrong:
            w.writerow([r["crop"], DISEASES[r["truth"]], DISEASES.get(r["guess"], "رفض"), r["confidence"], r["status"], r["file"]])
    (MODEL_PATH.parent / "field_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nالصور الغلط ({len(wrong)}) في models/field_mistakes.csv، والأكتر ثقة في الأول.")


if __name__ == "__main__":
    main()
