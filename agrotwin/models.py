"""تحميل موديلات المشروع من فولدراتها.

كل فولدر فيه ملفات بنفس الاسم (train_model.py مثلًا)، فبنحمل كل واحد لوحده
وبعدها نشيل أسماء ملفاته من الذاكرة المشتركة عشان ما تتلخبطش مع اللي بعده.
"""
import importlib
import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import RLock

# joblib بيدور على أمر wmic اللي اتشال من ويندوز الجديد، فبيطبع تحذير طويل. تحديد العدد بيمنعه
if (os.cpu_count() or 1) > 1:
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() - 1))

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"soil": ("soil_model", "soil_rules"), "weather": ("weather_model", "weather_predict"),
          "system": ("irrigation_system_model", "irrigation_system_predict"),
          "fertilization": ("fertilization_model", "fertilization_predict"),
          "irrigation": ("smart_irrigation_model", "smart_irrigation_predict"),
          "health": ("crop_health_model", "crop_health_predict")}
_lock = RLock()


@lru_cache(maxsize=None)
def get(name):
    folder, module = MODELS[name]
    path = ROOT / folder
    if not (path / f"{module}.py").exists():
        raise FileNotFoundError(f"فولدر {folder} مش موجود جنب فولدر agrotwin.")
    local = {p.stem for p in path.glob("*.py")}
    with _lock:
        hidden = {n: sys.modules.pop(n) for n in local if n in sys.modules}
        sys.path.insert(0, str(path))
        try:
            return importlib.import_module(module)
        finally:
            sys.path.remove(str(path))
            for n in local:
                sys.modules.pop(n, None)
            sys.modules.update(hidden)
