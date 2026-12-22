"""ينزّل صور PlantVillage الملونة (حوالي 1.8 جيجا على الهارد) في data/plantvillage.   python download_data.py

محتاج Git. وحط field_data.zip جنب الملف ده، وهيتفك لوحده في data/field.
"""
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPO = "https://github.com/spMohanty/PlantVillage-Dataset"
TARGET = DATA / "plantvillage"


def git(*args):
    subprocess.run(["git", *map(str, args)], check=True)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if not (TARGET / ".git").exists():
        git("clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, TARGET)
    git("-C", TARGET, "sparse-checkout", "set", "raw/color")
    count = sum(1 for p in (TARGET / "raw" / "color").rglob("*") if p.is_file())
    print(f"عدد الصور: {count}")
    if count != 54305:
        sys.exit("العدد المتوقع 54305. شغّل الأمر تاني.")
    if not (DATA / "field" / "test").exists():
        if not (HERE / "field_data.zip").exists():
            sys.exit("فاضل الصور الحقلية: حط field_data.zip جنب download_data.py وشغّله تاني.")
        zipfile.ZipFile(HERE / "field_data.zip").extractall(DATA)
    print("الداتا جاهزة.")
