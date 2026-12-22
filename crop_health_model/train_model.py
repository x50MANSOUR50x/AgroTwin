"""تدريب ومقارنة موديلات صحة النبات.

    python train_model.py --quick     تجربة سريعة للتأكد إن كل حاجة شغالة
    python train_model.py             التدريب الكامل

المقارنة: ResNet18 على صور المعمل فقط، ثم مع صور الحقل، ثم EfficientNet-B0 مع صور الحقل.
الاختيار على validation (متوسط F1 للمعمل والحقل). صور الاختبار للتقرير فقط.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models

from plant_data import DATA, Leaves, eval_transform, load_splits, train_transform

OUT = Path(__file__).resolve().parent / "models"
RUNS = [("resnet18", False), ("resnet18", True), ("efficientnet_b0", True)]
FIELD_SHARE = 0.25      # نصيب صور الحقل من كل epoch


def build(arch, n_classes, pretrained=True):
    if arch == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, n_classes)
    else:
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, n_classes)
    return net


def loader(samples, transform, args, sampler=None):
    workers = args.workers if sampler is not None else min(args.workers, 2)
    return DataLoader(Leaves(samples, transform), batch_size=args.batch_size, sampler=sampler, num_workers=workers,
                      pin_memory=args.device == "cuda", persistent_workers=sampler is not None and workers > 0)


def balanced_sampler(lab, field, size):
    """الفئات القليلة تظهر أكتر (بالجذر التربيعي)، وصور الحقل تاخد نصيب ثابت."""
    weights = []
    for part, share in ((lab, 1 - FIELD_SHARE if field else 1.0), (field, FIELD_SHARE)):
        if part:
            y = np.array([c for _, c in part])
            w = 1 / np.sqrt(np.bincount(y, minlength=y.max() + 1)[y])
            weights.append(w / w.sum() * share)
    return WeightedRandomSampler(torch.as_tensor(np.concatenate(weights)), size, replacement=True)


@torch.no_grad()
def logits_of(net, data, device):
    net.eval()
    out, y = [], []
    for x, t in data:
        with torch.autocast(device, enabled=device == "cuda"):
            out.append(net(x.to(device, non_blocking=True)).float().cpu())
        y.append(t)
    return torch.cat(out), torch.cat(y)


def scores(logits, y):
    p = logits.argmax(1)
    return {"accuracy": round(float(accuracy_score(y, p)), 4),
            "f1_macro": round(float(f1_score(y, p, average="macro", labels=sorted(set(y.tolist())), zero_division=0)), 4)}


def fit_temperature(logits, y):
    """معايرة نسبة الثقة على صور الحقل، عشان ما تبقاش أعلى من الدقة الحقيقية."""
    grid = torch.linspace(0.5, 5, 91)
    return float(grid[int(np.argmin([nn.functional.cross_entropy(logits / t, y).item() for t in grid]))])


def train_one(arch, use_field, classes, parts, args):
    net = build(arch, len(classes), not args.no_pretrained).to(args.device)
    field = parts["field_train"] if use_field else []
    sampler = balanced_sampler(parts["lab_train"], field, args.samples)
    data = loader(parts["lab_train"] + field, train_transform(), args, sampler)
    vals = {k: loader(parts[k], eval_transform(), args) for k in ("lab_val", "field_val")}
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=len(data) * args.epochs, pct_start=0.2)
    loss_fn, scaler = nn.CrossEntropyLoss(label_smoothing=0.05), torch.amp.GradScaler(args.device, enabled=args.device == "cuda")
    best = {"score": -1}
    for epoch in range(1, args.epochs + 1):
        net.train()
        start, total = time.time(), 0.0
        for x, y in data:
            x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(args.device, enabled=args.device == "cuda"):
                loss = loss_fn(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            plan.step()
            total += loss.item()
        val = {k: scores(*logits_of(net, d, args.device)) for k, d in vals.items()}
        score = (val["lab_val"]["f1_macro"] + val["field_val"]["f1_macro"]) / 2
        print(f"  epoch {epoch}/{args.epochs}  loss {total / len(data):.3f}  lab F1 {val['lab_val']['f1_macro']:.3f}  "
              f"field F1 {val['field_val']['f1_macro']:.3f}  ({time.time() - start:.0f}s)", flush=True)
        if score > best["score"]:
            best = {"score": score, "val": val, "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
    net.load_state_dict(best["state"])
    return net, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--samples", type=int, default=36000, help="عدد الصور في كل epoch")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(42), np.random.seed(42), torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True

    classes, parts = load_splits(args.data)
    if args.quick:
        args.epochs, args.samples, args.out = 1, 640, args.out.with_name("models_quick")
        parts = {k: random.sample(v, min(300, len(v))) if isinstance(v, list) else v for k, v in parts.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    print("الجهاز:", torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU (هيبقى بطيء جدًا)")
    print({k: len(v) for k, v in parts.items() if isinstance(v, list)})

    results, best = [], None
    for arch, use_field in RUNS:
        name = f"{arch} ({'lab + field' if use_field else 'lab only'})"
        print(f"\n{name}")
        net, run = train_one(arch, use_field, classes, parts, args)
        results.append({"model": name, "selection_score": round(run["score"], 4), "lab_val": run["val"]["lab_val"],
                        "field_val": run["val"]["field_val"]})
        for k in ("lab_test", "field_test"):
            results[-1][k] = scores(*logits_of(net, loader(parts[k], eval_transform(), args), args.device))
        if best is None or run["score"] > best["score"]:
            temperature = fit_temperature(*logits_of(net, loader(parts["field_val"], eval_transform(), args), args.device))
            best = {"score": run["score"], "name": name}
            torch.save({"arch": arch, "classes": classes, "temperature": temperature,
                        "state": {k: v.half() if v.is_floating_point() else v for k, v in run["state"].items()}},
                       args.out / "crop_health.pt")
        metrics = {"chosen": best["name"], "results": results, "epochs": args.epochs, "samples_per_epoch": args.samples,
                   "sizes": {k: len(v) for k, v in parts.items() if isinstance(v, list)}}
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'model':32s} {'score':>6s} {'lab acc':>8s} {'lab F1':>7s} {'field acc':>10s} {'field F1':>9s}   (test)")
    for r in results:
        print(f"{r['model']:32s} {r['selection_score']:6.3f} {r['lab_test']['accuracy']:8.3f} {r['lab_test']['f1_macro']:7.3f} "
              f"{r['field_test']['accuracy']:10.3f} {r['field_test']['f1_macro']:9.3f}{'   <-- المختار' if r['model'] == best['name'] else ''}")
    print(f"\nاتحفظ في {args.out / 'crop_health.pt'}")


if __name__ == "__main__":
    main()
