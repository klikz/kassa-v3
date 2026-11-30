"""Qo'l harakati modeli rasm bo'yicha: pul berdi / so'rashdi / boshqa narsa / hodisa emas.

Ma'lumot: admin panelda (`/labeling`) belgilagan rasm namunalari (`label_samples` jadvali).
Har namuna - kontakt atrofidan 3 kadr kesmasi (oldin, kontakt payti, keyin), kanallar bo'yicha
birlashtiriladi (9 kanal). Bo'linish namuna yaratilganda qotirilgan (hodisa bo'yicha).

    python -m train.hand_image --epochs 40 [--register]
    python -m train.hand_image --synthetic 400 --epochs 5      # quvurni sinash (soxta ma'lumot)

Natija: `models/hand_action_<sana>.onnx` va hisobot (har sinf precision/recall/F1, chalkashlik
matritsasi). Asosiy ko'rsatkich: test to'plamidagi macro F1.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from app.logic import handfeat as hf
from app.logic.trainmetrics import classification_report
from train.common import check_onnx, device, export_onnx, finish, seed_all

C_IN = 3 * hf.N_FRAMES


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.res = (
            nn.Identity()
            if cin == cout and stride == 1
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(y)) + self.res(x))


class HandImageNet(nn.Module):
    """Kichik ResNet: 3 kadr kanallar bo'yicha (harakat farqi ham ko'rinadi)."""

    def __init__(self, n_classes: int = len(hf.HAND_CLASSES), w: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(C_IN, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)
        )
        self.body = nn.Sequential(
            Block(w, w, 1),
            Block(w, 2 * w, 2),
            Block(2 * w, 2 * w, 1),
            Block(2 * w, 4 * w, 2),
            Block(4 * w, 4 * w, 1),
            Block(4 * w, 8 * w, 2),
            Block(8 * w, 8 * w, 1),
        )
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(8 * w, n_classes)

    def forward(self, x):
        return self.head(self.drop(self.body(self.stem(x)).mean(dim=(2, 3))))


# --- ma'lumot ---------------------------------------------------------------------------


def load_db() -> list[dict]:
    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.models import LabelSample

    with SessionLocal() as db:
        rows = db.scalars(
            select(LabelSample).where(
                LabelSample.kind == "hand", LabelSample.label.in_(hf.HAND_CLASSES)
            )
        ).all()
        return [
            {"file": r.data_path, "label": r.label, "split": r.split, "id": r.id}
            for r in rows
            if Path(r.data_path).is_file()
        ]


class HandDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], augment: bool):
        self.rows, self.augment = rows, augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        c = np.load(r["file"])["crops"]  # (N, S, S, 3) uint8
        if self.augment:
            if np.random.rand() < 0.5:  # ko'zgu
                c = c[:, :, ::-1]
            # biroz siljitish va masshtab (kontakt markazi aniq emas)
            s = hf.SIZE
            k = np.random.uniform(0.85, 1.0)
            cs = int(s * k)
            x0, y0 = np.random.randint(0, s - cs + 1, 2)
            c = np.stack([cv2.resize(f[y0 : y0 + cs, x0 : x0 + cs], (s, s)) for f in c])
            c = np.clip(
                c.astype(np.float32) * np.random.uniform(0.7, 1.3) + np.random.uniform(-25, 25),
                0,
                255,
            ).astype(np.uint8)
            if np.random.rand() < 0.1:  # vaqt teskari (oldin/keyin) - tasodifiy
                c = c[::-1]
        x = hf.to_input(np.ascontiguousarray(c))
        return torch.from_numpy(x), hf.HAND_CLASSES.index(r["label"])


def make_synthetic(root: Path, n: int, seed: int = 0) -> list[dict]:
    """Soxta namunalar: sinfga xos rangli dog' va uning kadrlar bo'yicha harakati."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    colors = {0: (40, 160, 40), 1: (190, 160, 140), 2: (235, 235, 235), 3: None}
    rows = []
    for i in range(n):
        y = int(rng.integers(0, len(hf.HAND_CLASSES)))
        c = rng.integers(60, 120, (hf.N_FRAMES, hf.SIZE, hf.SIZE, 3)).astype(np.uint8)
        if colors[y] is not None:
            for f in range(hf.N_FRAMES):
                x = 40 + f * (25 if y != 1 else 5)
                c[f, 60:100, x : x + 40] = colors[y]
        np.savez_compressed(root / f"s{i}.npz", crops=c)
        rows.append(
            {
                "file": str(root / f"s{i}.npz"),
                "label": hf.HAND_CLASSES[y],
                "split": "train" if i % 10 < 7 else "val" if i % 10 < 9 else "test",
            }
        )
    return rows


# --- o'qitish -----------------------------------------------------------------------------


def evaluate(model: nn.Module, loader, dev) -> tuple[list[int], list[int]]:
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for x, y in loader:
            yt += y.tolist()
            yp += model(x.to(dev)).argmax(1).cpu().tolist()
    return yt, yp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--synthetic", type=int, default=0, help="soxta namunalar soni (sinov)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--register", action="store_true")
    args = ap.parse_args()
    seed_all(0)
    if args.synthetic:  # vaqtinchalik papkada, model ham o'sha yerga (reyestrga qo'shilmaydi)
        import tempfile

        root = Path(tempfile.mkdtemp(prefix="kassa_hand_"))
        rows = make_synthetic(root, args.synthetic)
        args.out = args.out or root / "hand_action_synthetic.onnx"
    else:
        rows = load_db()
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    counts = {
        s: {c: sum(r["label"] == c for r in v) for c in hf.HAND_CLASSES} for s, v in parts.items()
    }
    print(json.dumps(counts, ensure_ascii=False))
    if not parts["train"] or not parts["val"]:
        raise SystemExit("train yoki val to'plami bo'sh: /labeling da ko'proq rasm belgilang")
    dev = device()
    cnt = np.array([counts["train"][c] for c in hf.HAND_CLASSES], np.float32)
    weights = torch.tensor(
        np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1) / len(cnt), 0.0),
        dtype=torch.float32,
        device=dev,
    )

    def mk(part: str, aug: bool, shuffle: bool):
        return torch.utils.data.DataLoader(
            HandDataset(parts[part], aug),
            batch_size=args.batch,
            shuffle=shuffle,
            num_workers=args.workers,
            drop_last=shuffle and len(parts[part]) > args.batch,
        )

    train_dl, val_dl = mk("train", True, True), mk("val", False, False)
    model = HandImageNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * max(len(train_dl), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1)))
    )
    best, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y, weight=weights, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        yt, yp = evaluate(model, val_dl, dev)
        f1 = classification_report(yt, yp, hf.HAND_CLASSES)["macro_f1"]
        print(
            f"davr {ep + 1}/{args.epochs}: loss {tot / max(len(train_dl), 1):.3f}, "
            f"val macro F1 {f1:.3f}"
        )
        if f1 > best:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_part = "test" if parts["test"] else "val"
    yt, yp = evaluate(model, mk(test_part, False, False), dev)
    rep = classification_report(yt, yp, hf.HAND_CLASSES)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    out = args.out or Path(__file__).resolve().parents[1] / "models" / (
        f"hand_action_{datetime.now():%Y%m%d_%H%M}.onnx"
    )
    model.eval().cpu()
    x0 = torch.zeros(2, C_IN, hf.SIZE, hf.SIZE)
    with torch.no_grad():
        ref = model(x0).numpy()
    export_onnx(
        model,
        (x0,),
        out,
        ["frames"],
        ["action"],
        {"classes": ",".join(hf.HAND_CLASSES), "size": hf.SIZE, "frames": hf.N_FRAMES},
    )
    check_onnx(out, {"frames": x0.numpy()}, [ref])
    metrics = {"macro_f1": rep["macro_f1"], "accuracy": rep["accuracy"], "val_macro_f1": best}
    finish(
        "hand_action",
        out,
        metrics,
        {"test_split": test_part, "report": rep, "samples": counts},
        args.register and not args.synthetic,
        "admin belgilagan rasmlarda o'qitilgan",
    )


if __name__ == "__main__":
    main()
