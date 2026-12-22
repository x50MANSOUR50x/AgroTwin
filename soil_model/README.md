# AgroTwin: موديل خصوبة التربة

بياخد تحليل التربة ويطلع تصنيف لكل عنصر وتقرير بالعربي.

## التشغيل
```bash
pip install -r requirements.txt
python soil_rules.py   # مثال سريع
python app.py          # الواجهة العربية
```
الاختبارات: `pip install pytest` ثم `pytest`

## المدخلات
`N` و`P` و`K` المتاحة بوحدة ppm (تساوي mg/kg)، و`pH`، و`soil_type`، و`crop`، و`season`.

## المخرجات
`model_name, zone_id, timestamp, prediction, confidence, status, explanation, warnings`

- `status = ok`: التقييم تم.
- `status = data_check`: بيانات ناقصة أو غير منطقية، ومفيش تقييم.
- `confidence` قيمتها `null` لأن القواعد ثابتة.

## الحدود المستخدمة
| العنصر | منخفض | متوسط | عالي |
|---|---|---|---|
| N | أقل من 40 | 40 إلى 80 | أكبر من 80 |
| P | أقل من 10 | 10 إلى 15 | أكبر من 15 |
| K | أقل من 150 | 150 إلى 250 | أكبر من 250 |

## المراجع
- N وP وK: [Soil Fertility Status of Some Agricultural Areas in El-Kharaga Oasis, New Valley, Egypt](https://www.researchgate.net/publication/325496631_Soil_Fertility_Status_of_Some_Agricultural_Areas_in_El_-Kharaga_Oasis_New_Valley_Egypt)، جدول الحدود المستخدمة في مصر.
- pH: [USDA-NRCS, Soil Quality Indicators: pH](https://webarchive.library.unt.edu/web/20130216101034/http:/soils.usda.gov/sqi/publications/files/indicate.pdf). دمجنا الفئات الحامضية في فئتين.
- الأراضي الرملية والجيرية: [FAO 2005, Fertilizer use by crop in Egypt](https://www.fao.org/4/y5863e/y5863e05.htm)

## حدود الموديل
- الحدود عامة، مش خاصة بكل محصول. المحصول والموسم بيظهروا في التقرير ومش بيغيروا التصنيف.
- الأرقام لازم تكون بنفس طريقة تحليل المرجع (الصورة المتاحة، مش الكلية).
- مدى قبول المدخلات اختيار هندسي لكشف أخطاء الوحدات.
- أرقام `Data/examples.csv` توضيحية، مش تحاليل حقيقية.
- مش بديل عن مهندس زراعي، ومش بيحدد كمية السماد.
