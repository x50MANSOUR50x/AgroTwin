"""اختبارات الكود. لا تقيس دقة الموديل، الدقة في models/metrics.json."""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import crop_health_predict as ch
from plant_data import DATA, eval_transform, leaf_id, load_splits
from train_model import build, fit_temperature

NAMES = [f"{v[1]}___{d}" for v in ch.CROPS.values() for d in ("healthy", "Early_blight")] + ["Orange___Haunglongbing_(Citrus_greening)"]
LEAF = Image.fromarray(np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8))
has_data = (DATA / "plantvillage" / "raw" / "color").exists() and (DATA / "field" / "test").exists()


class Fake(torch.nn.Module):
    def __init__(self, winner):
        super().__init__()
        self.winner = winner

    def forward(self, x):
        out = torch.zeros(1, len(NAMES))
        out[0, NAMES.index(self.winner)] = 8
        return out


def use(monkeypatch, winner):
    monkeypatch.setattr(ch, "load", lambda: (Fake(winner), NAMES, 1.0))


def test_sick_and_healthy(monkeypatch):
    use(monkeypatch, "Tomato___Early_blight")
    r = ch.predict({"image": LEAF, "crop": "طماطم"})
    assert r["status"] == "ok" and r["prediction"]["disease"] == "Early_blight" and "اللفحة المبكرة" in r["explanation"]
    use(monkeypatch, "Tomato___healthy")
    assert ch.predict({"image": LEAF, "crop": "tomato"})["prediction"]["healthy"]


def test_other_crop_is_flagged(monkeypatch):
    for winner in ("Potato___Early_blight", "Orange___Haunglongbing_(Citrus_greening)"):
        use(monkeypatch, winner)
        r = ch.predict({"image": LEAF, "crop": "tomato"})
        assert r["status"] == "low_confidence" and len(r["warnings"]) == 2
        assert r["prediction"]["crop"] == "tomato"


def test_single_status_field_crops_are_flagged(monkeypatch):
    for crop in ch.FIELD_ONLY_HEALTHY:
        use(monkeypatch, f"{ch.CROPS[crop][1]}___healthy")
        r = ch.predict({"image": LEAF, "crop": crop})
        assert r["status"] == "low_confidence" and len(r["warnings"]) == 2 and "صورة تانية" not in r["explanation"]
    for crop in ch.FIELD_ONLY_SICK:
        use(monkeypatch, f"{ch.CROPS[crop][1]}___Early_blight")
        r = ch.predict({"image": LEAF, "crop": crop})
        assert len(r["warnings"]) >= 2


def test_lookalike_diseases_are_never_sure(monkeypatch):
    for crop, pair in ch.LOOKALIKES.items():
        prefix = ch.CROPS[crop][1]
        for disease in pair:
            names = [f"{prefix}___{d}" for d in (disease, "healthy")]
            net = lambda x: torch.tensor([[8.0, 0.0]])  # noqa: E731
            monkeypatch.setattr(ch, "load", lambda net=net, names=names: (net, names, 1.0))
            r = ch.predict({"image": LEAF, "crop": crop})
            other = ch.DISEASES[next(iter(pair - {disease}))]
            assert r["prediction"]["disease"] == disease and r["status"] == "low_confidence" and other in r["explanation"]


@pytest.mark.skipif(not has_data, reason="الداتا مش متنزلة")
def test_single_status_lists_match_the_data():
    seen = {}
    for folder in (DATA / "field" / "train").iterdir():
        prefix, disease = folder.name.split("___")
        seen.setdefault(prefix, set()).add(disease == "healthy")
    for crop, (_, prefix) in ch.CROPS.items():
        assert (seen[prefix] == {True}) == (crop in ch.FIELD_ONLY_HEALTHY)
        assert (seen[prefix] == {False}) == (crop in ch.FIELD_ONLY_SICK)


@pytest.mark.parametrize("bad", [{"crop": "wheat"}, {"crop": None}, {"image": None}, {"image": "missing.jpg"}, {"image": __file__},
                                 {"image": Image.new("RGB", (300, 300), "white")}, {"image": LEAF.resize((50, 50))}])
def test_bad_input_is_refused(monkeypatch, bad):
    use(monkeypatch, "Tomato___healthy")
    r = ch.predict({"image": LEAF, "crop": "tomato", **bad})
    assert r["status"] == "data_check" and r["prediction"] is None


def test_same_leaf_gets_same_id():
    a, b, c = (Path(f"Squash___Powdery_mildew/x{i}___MD_Powd.M {n}.JPG") for i, n in enumerate(("0011", "0014", "0025")))
    assert leaf_id(a, {}) == leaf_id(b, {}) != leaf_id(c, {})
    assert leaf_id(a, {"md_powd.m 0011": ["Squash___Powdery_mildew:::7.0"]}) == "Squash___Powdery_mildew:::7.0"


def test_temperature_reduces_overconfidence():
    rng = torch.Generator().manual_seed(0)
    y = torch.randint(0, 3, (600,), generator=rng)
    said = torch.where(torch.rand(600, generator=rng) < 0.6, y, (y + 1) % 3)     # صح 60% وواثق جدًا
    assert fit_temperature(torch.nn.functional.one_hot(said, 3).float() * 8, y) > 2


@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0"])
def test_networks_have_right_output(arch):
    assert build(arch, 38, pretrained=False).eval()(eval_transform()(LEAF).unsqueeze(0)).shape == (1, 38)


@pytest.mark.skipif(not has_data, reason="الداتا مش متنزلة")
def test_no_leaf_is_shared_between_splits():
    classes, parts = load_splits()
    g = parts["_groups"]
    assert not (g["train"] & g["val"] or g["train"] & g["test"] or g["val"] & g["test"])
    assert len(classes) == 38 and sum(len(parts[f"lab_{k}"]) for k in ("train", "val", "test")) == 54305
    for k in ("lab_train", "lab_val", "lab_test"):
        assert len({c for _, c in parts[k]}) == 38
    assert not {p for p, _ in parts["field_train"]} & {p for p, _ in parts["field_val"]}
    for c in classes:
        crop, disease = c.split("___")
        assert disease in ch.DISEASES and (crop in ch.ONE_CLASS or crop in {v[1] for v in ch.CROPS.values()})
