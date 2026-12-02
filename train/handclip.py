"""Qo'l uchrashuvi videosi: muzlatilgan V-JEPA 2.1 ustida kichik e'tibor qatlamini o'qitish.

Ma'lumot: Telegram tugmalari va panelda belgilangan uchrashuvlar (`label_samples`, `kind="hand"`,
`data_path` dagi `clip`). Bo'linish hodisa bo'yicha qotirilgan (train/val/test). Bosqichlar:

    python -m train.handclip features               # tayanch ONNX bilan xususiyatlar (bir marta)
    python -m train.handclip fit --epochs 60        # qatlam va hisobot
    python -m train.handclip fit --register         # shart bajarilsa reyestrga qo'shish
    uv run python -m tools.models activate handclip <fayl>    # yoqish (qo'lda)

Reyestrga faqat test to'plamida salomlashishni pul deyish ≤3% bo'lsa qo'shiladi. Belgilangan
uchrashuv `MIN_LABELS` dan kam bo'lsa o'qitilmaydi.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from app.logic import handclip as hc
from app.logic import handfeat as hf
from app.logic.trainmetrics import classification_report

MIN_LABELS = 300
TASK = "handclip"


def cache_dir() -> Path:
    from app.config import get_settings

    return get_settings().data_dir / "labeling" / "handclip"


def load_rows() -> list[dict]:
    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.models import LabelSample

    with SessionLocal() as db:
        rows = db.scalars(select(LabelSample).where(
            LabelSample.kind == "hand", LabelSample.label.in_(hc.CLASSES),
            LabelSample.event_id.is_not(None)).order_by(LabelSample.id))  # fmt: skip
        return [{"id": r.id, "event": r.event_id, "label": r.label, "split": r.split,
                 "path": r.data_path} for r in rows]  # fmt: skip


def cmd_features(_args) -> None:
    from app.vision.handclip import BACKBONE, HandClipModel

    out = cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    model = HandClipModel.__new__(HandClipModel)
    from app.vision.models import _session

    model.backbone = _session(BACKBONE, use_trt=False)
    done = skipped = 0
    for r in load_rows():
        dst = out / f"{r['id']}.npy"
        if dst.is_file():
            continue
        try:
            with np.load(r["path"]) as z:
                if "clip" not in z:
                    skipped += 1
                    continue
                np.save(dst, model.features(z["clip"])[0].astype(np.float16))
            done += 1
        except OSError:
            skipped += 1
    print(f"xususiyatlar: {done} yangi, {skipped} ta namunada video kesmasi yo'q")


def build(dim: int, n_classes: int):
    """E'tibor qatlami: bitta so'rov tokenlarni o'qiydi, keyin chiziqli sinflagich."""
    import torch
    from torch import nn

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.query = nn.Parameter(torch.zeros(1, 1, 128))
            nn.init.normal_(self.query, std=0.02)
            self.key, self.value = nn.Linear(dim, 128), nn.Linear(dim, 128)
            self.drop = nn.Dropout(0.5)
            self.head = nn.Linear(128, n_classes)

        def forward(self, x):
            x = self.norm(x)
            a = (self.query @ self.key(x).transpose(1, 2)) / 128**0.5
            return self.head(self.drop((a.softmax(-1) @ self.value(x)).squeeze(1)))

    return Probe()


def by_event(rows: list[dict], probs: np.ndarray) -> tuple[list[str], list[str | None]]:
    """Hodisa darajasida: ikki kamera birga hukm qiladi (ishdagi kabi)."""
    groups: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["event"], []).append(i)
    truth = [rows[ix[0]]["label"] for ix in groups.values()]
    guess = [hc.decide([probs[i] for i in ix]).label for ix in groups.values()]
    return truth, guess


def cmd_fit(args) -> None:
    import torch
    import torch.nn.functional as F

    from train.common import check_onnx, device, export_onnx, seed_all

    seed_all(args.seed)
    rows = [r for r in load_rows() if (cache_dir() / f"{r['id']}.npy").is_file()]
    events = {r["event"] for r in rows}
    if len(events) < args.min_labels:
        raise SystemExit(f"Belgilangan uchrashuv yetarli emas: {len(events)} < {args.min_labels}")
    x = torch.stack([torch.from_numpy(np.load(cache_dir() / f"{r['id']}.npy").astype(np.float32))
                     for r in rows])  # fmt: skip
    y = torch.tensor([hc.CLASSES.index(r["label"]) for r in rows])
    part = {s: [i for i, r in enumerate(rows) if r["split"] == s]
            for s in ("train", "val", "test")}  # fmt: skip
    if not all(part.values()):
        raise SystemExit("train, val va test bo'laklarining hammasida namuna bo'lishi kerak")
    dev = device()
    net = build(x.shape[-1], len(hc.CLASSES)).to(dev)
    count = torch.bincount(y[part["train"]], minlength=len(hc.CLASSES)).float().clamp(min=1)
    weight = (count.sum() / count / len(hc.CLASSES)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    best, best_state = -1.0, None
    for epoch in range(args.epochs):
        net.train()
        order = np.random.permutation(part["train"])
        for k in range(0, len(order), args.batch):
            b = order[k : k + args.batch]
            loss = F.cross_entropy(net(x[b].to(dev)), y[b].to(dev), weight=weight,
                                   label_smoothing=0.1)  # fmt: skip
            opt.zero_grad()
            loss.backward()
            opt.step()
        probs = predict(net, x[part["val"]], dev)
        f1 = report([rows[i] for i in part["val"]], probs)["macro_f1"]
        if f1 > best:
            best, best_state = f1, {k: v.cpu().clone() for k, v in net.state_dict().items()}
        print(f"{epoch + 1:3d}: val macro F1 {f1:.3f}")
    net.load_state_dict(best_state)
    test = [rows[i] for i in part["test"]]
    probs = predict(net, x[part["test"]], dev)
    rep = report(test, probs)
    truth, guess = by_event(test, probs)
    ok, rate = hc.gate(truth, guess)
    sure = sum(g is not None for g in guess) / max(len(guess), 1)
    print(json.dumps({**rep, "salomlashish_pul_deyilgan": round(rate, 3),
                      "ishonchli_hukm_ulushi": round(sure, 3), "hodisalar": len(truth)},
                     ensure_ascii=False, indent=2))  # fmt: skip
    from app.vision.models import MODELS_DIR

    path = MODELS_DIR / f"handclip_{datetime.now():%Y%m%d_%H%M}.onnx"
    sample = x[:1]
    export_onnx(net, (sample,), path, ["tokens"], ["logits"], {"classes": ",".join(hc.CLASSES)})
    with torch.no_grad():
        check_onnx(path, {"tokens": sample.numpy()}, [net.cpu().eval()(sample).numpy()])
    print(f"saqlandi: {path}")
    if not ok:
        print(f"Reyestrga qo'shilmadi: salomlashishni pul deyish {rate:.1%} "
              f"(chegara {hc.MAX_SHAKE_AS_MONEY:.0%}).")  # fmt: skip
        return
    if args.register:
        from app.vision import registry

        reg = registry.add(TASK, path, {"macro_f1": rep["macro_f1"], "shake_as_money": rate},
                           f"{len(events)} hodisa")  # fmt: skip
        registry.save(reg)
        print(f"Reyestrga qo'shildi. Yoqish: uv run python -m tools.models activate {TASK} "
              f"{path.name}")  # fmt: skip


def predict(net, x, dev) -> np.ndarray:
    import torch

    net.eval()
    with torch.no_grad():
        out = [net(x[k : k + 32].to(dev)).cpu().numpy() for k in range(0, len(x), 32)]
    return hf.softmax(np.concatenate(out))


def report(rows: list[dict], probs: np.ndarray) -> dict:
    truth = np.array([hc.CLASSES.index(r["label"]) for r in rows])
    return classification_report(truth, probs.argmax(1), list(hc.CLASSES))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("features").set_defaults(fn=cmd_features)
    p = sub.add_parser("fit")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-labels", type=int, default=MIN_LABELS)
    p.add_argument("--register", action="store_true")
    p.set_defaults(fn=cmd_fit)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
