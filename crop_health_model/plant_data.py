"""قراءة الصور وتقسيمها، بحيث كل صور الورقة الواحدة تفضل في جزء واحد."""
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset
from torchvision import transforms as T

DATA = Path(__file__).resolve().parent / "data"
IMAGES = {".jpg", ".jpeg", ".png"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def leaf_id(path, leaf_map):
    """رقم الورقة. لو مش معروف، نعتبر كل 10 صور متتالية من نفس التصوير ورقة واحدة."""
    cls = path.parent.name
    key = re.sub(r"\.(jpe?g|png)$", "", path.name.split("___")[-1].split("copy")[0], flags=re.I)
    key = key.replace("_final_masked", "").strip().lower()
    known = [x for x in leaf_map.get(key, []) if x.startswith(cls + ":::")]
    if known:
        return known[0]
    number = re.search(r"(\d+)\D*$", key)
    block = f"{key[:number.start()]}{int(number.group(1)) // 10}" if number else key
    return f"{cls}:::unmapped:{block}"


def list_images(folder):
    return sorted(p for p in Path(folder).glob("*/*") if p.suffix.lower() in IMAGES)


def load_splits(data=DATA):
    """يرجع أسماء الفئات، وقاموس الأجزاء: كل جزء قائمة (مسار، رقم الفئة)."""
    lab_root = Path(data) / "plantvillage"
    leaf_map = json.loads((lab_root / "leaf-map.json").read_text(encoding="utf-8"))
    lab = list_images(lab_root / "raw" / "color")
    classes = sorted({p.parent.name for p in lab})
    index = {c: i for i, c in enumerate(classes)}
    y = np.array([index[p.parent.name] for p in lab])
    groups = np.array([leaf_id(p, leaf_map) for p in lab])

    rest, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, groups))
    a, b = next(StratifiedGroupKFold(6, shuffle=True, random_state=42).split(y[rest], y[rest], groups[rest]))
    train, val = rest[a], rest[b]
    pick = lambda ids: [(lab[i], int(y[i])) for i in ids]  # noqa: E731

    field = [(p, index[p.parent.name]) for p in list_images(Path(data) / "field" / "train")]
    counts = np.bincount([c for _, c in field], minlength=len(classes))
    rare = [s for s in field if counts[s[1]] < 5]           # فئة صورها قليلة جدًا: تدريب فقط
    common = [s for s in field if counts[s[1]] >= 5]
    f_train, f_val = train_test_split(common, test_size=0.15, random_state=42, stratify=[c for _, c in common])
    return classes, {
        "lab_train": pick(train), "lab_val": pick(val), "lab_test": pick(test),
        "field_train": f_train + rare, "field_val": f_val,
        "field_test": [(p, index[p.parent.name]) for p in list_images(Path(data) / "field" / "test")],
        "_groups": {"train": set(groups[train]), "val": set(groups[val]), "test": set(groups[test])}}


def train_transform(size=224):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
        T.ColorJitter(0.3, 0.3, 0.3, 0.03), T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], 0.2),
        T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(0.2, scale=(0.02, 0.1))])


def eval_transform(size=224):
    return T.Compose([T.Resize(256), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])


class Leaves(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), torch.tensor(label)
