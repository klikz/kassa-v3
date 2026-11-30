"""Pul va buyum detektori (T5.2): stol kesimida pul, hujjat, telefon, boshqa buyum.

CenterNet uslubi (markaz issiqlik xaritasi + o'lcham + siljish, 4 qadam), kichik obyektlar
uchun yuqori aniqlikdagi chiqish (S/4). Tayyor vaznlarsiz, o'z ma'lumotimizda o'qitiladi.

Ma'lumot: `tools.build_datasets money-frames` kesimlari Label Studio'da belgilanadi
(RectangleLabels), JSON eksporti beriladi.

    python -m train.money_det --export data/labeling/money/export.json --epochs 80 [--register]
    python -m train.money_det --synthetic 300 --epochs 5          # quvurni sinash

Ko'rsatkichlar test to'plamida: mAP50, kichik obyektlar mAP50 (ramka < 32 px), sinf bo'yicha AP.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from app.logic.trainmetrics import detection_ap
from app.vision.moneydet import MONEY_CLASSES, decode, letterbox, to_input
from train.common import check_onnx, data_dir, device, export_onnx, finish, seed_all

STRIDE = 4


def cbr(cin: int, cout: int, s: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)
    )


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, s: int):
        super().__init__()
        self.a, self.b = (
            cbr(cin, cout, s),
            nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout)),
        )
        self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, s, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.b(self.a(x)) + self.res(x))


class MoneyNet(nn.Module):
    def __init__(self, n_classes: int = len(MONEY_CLASSES), w: int = 32):
        super().__init__()
        self.stem = nn.Sequential(cbr(3, w, 2), cbr(w, w))  # /2
        self.s4 = nn.Sequential(Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1))  # /4
        self.s8 = nn.Sequential(Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1))  # /8
        self.s16 = nn.Sequential(Block(4 * w, 8 * w, 2), Block(8 * w, 8 * w, 1))  # /16
        self.s32 = nn.Sequential(Block(8 * w, 8 * w, 2), Block(8 * w, 8 * w, 1))  # /32
        self.l16, self.l8, self.l4 = (
            nn.Conv2d(8 * w, 4 * w, 1),
            nn.Conv2d(4 * w, 4 * w, 1),
            nn.Conv2d(2 * w, 4 * w, 1),
        )
        self.top = nn.Conv2d(8 * w, 4 * w, 1)
        self.smooth = cbr(4 * w, 4 * w)

        def head(c: int) -> nn.Sequential:
            return nn.Sequential(cbr(4 * w, 2 * w), nn.Conv2d(2 * w, c, 1))

        self.heat, self.wh, self.off = head(n_classes), head(2), head(2)
        nn.init.constant_(self.heat[-1].bias, -2.19)  # boshlang'ich ehtimollik ~0.1

    def forward(self, x):
        c4 = self.s4(self.stem(x))
        c8 = self.s8(c4)
        c16 = self.s16(c8)
        p = self.top(self.s32(c16))
        p = F.interpolate(p, scale_factor=2.0, mode="nearest") + self.l16(c16)
        p = F.interpolate(p, scale_factor=2.0, mode="nearest") + self.l8(c8)
        p = F.interpolate(p, scale_factor=2.0, mode="nearest") + self.l4(c4)
        p = self.smooth(p)
        return self.heat(p), self.wh(p), self.off(p)


class Exported(nn.Module):
    """ONNX uchun: issiqlik xaritasi sigmoiddan keyin, o'lcham piksel (S o'lchamida)."""

    def __init__(self, net: MoneyNet):
        super().__init__()
        self.net = net

    def forward(self, image):
        h, wh, off = self.net(image)
        return torch.sigmoid(h), F.relu(wh) * STRIDE, torch.sigmoid(off)


# --- ma'lumot ---------------------------------------------------------------------------


def load_ls(export: Path, root: Path) -> list[dict]:
    """Label Studio rasm eksporti -> [{image, boxes (K, 5) piksel, split}]."""
    out = []
    for t in json.loads(export.read_text()):
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue
        url = t["data"]["image"]
        path = root / parse_qs(urlparse(url).query).get("d", [url])[0]
        boxes = []
        for r in anns[-1].get("result", []):
            if r.get("type") != "rectanglelabels":
                continue
            v, w, h = r["value"], r["original_width"], r["original_height"]
            lab = v["rectanglelabels"][0]
            if lab not in MONEY_CLASSES:
                continue
            x1, y1 = v["x"] / 100 * w, v["y"] / 100 * h
            boxes.append(
                [
                    x1,
                    y1,
                    x1 + v["width"] / 100 * w,
                    y1 + v["height"] / 100 * h,
                    MONEY_CLASSES.index(lab),
                ]
            )
        out.append(
            {
                "image": str(path),
                "boxes": np.array(boxes, np.float32).reshape(-1, 5),
                "split": t["data"].get("split", "train"),
            }
        )
    return out


def make_synthetic(root: Path, n: int, seed: int = 0) -> list[dict]:
    """Soxta stol kesimlari: sinfga xos rang va o'lchamdagi to'rtburchaklar."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    look = {
        0: ((60, 150, 60), (30, 60)),
        1: ((235, 235, 235), (60, 110)),
        2: ((20, 20, 20), (25, 50)),
        3: ((40, 90, 200), (20, 70)),
    }
    items = []
    for i in range(n):
        h, w = int(rng.integers(300, 500)), int(rng.integers(500, 800))
        img = np.full((h, w, 3), rng.integers(100, 160, 3), np.uint8)
        img = cv2.add(img, rng.integers(0, 20, (h, w, 3)).astype(np.uint8))
        boxes = []
        for _ in range(int(rng.integers(0, 4))):
            c = int(rng.integers(0, 4))
            col, (a, b) = look[c]
            bw, bh = int(rng.integers(a, b)), int(rng.integers(a // 2, b))
            x, y = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
            cv2.rectangle(img, (x, y), (x + bw, y + bh), col, -1)
            boxes.append([x, y, x + bw, y + bh, c])
        p = root / f"m{i}.jpg"
        cv2.imwrite(str(p), img)
        items.append(
            {
                "image": str(p),
                "boxes": np.array(boxes, np.float32).reshape(-1, 5),
                "split": "train" if i % 10 < 7 else "val" if i % 10 < 9 else "test",
            }
        )
    return items


def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1**2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2**2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3**2 - 4 * a3 * c3)) / 2
    return max(0.0, min(r1, r2, r3))


class MoneyDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict], size: int, augment: bool, max_obj: int = 64):
        self.items, self.size, self.augment, self.max_obj = items, size, augment, max_obj

    def __len__(self) -> int:
        return len(self.items)

    def load(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Letterbox qilingan rasm (BGR) va ramkalar (S o'lchamida)."""
        it = self.items[i]
        img = cv2.imread(it["image"])
        boxes = it["boxes"].copy()
        if self.augment:
            h, w = img.shape[:2]
            s = np.random.uniform(0.7, 1.0)  # tasodifiy kesim
            cw, ch = int(w * s), int(h * s)
            x0, y0 = np.random.randint(0, w - cw + 1), np.random.randint(0, h - ch + 1)
            img = img[y0 : y0 + ch, x0 : x0 + cw]
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] - x0, 0, cw)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] - y0, 0, ch)
            keep = ((boxes[:, 2] - boxes[:, 0]) > 3) & ((boxes[:, 3] - boxes[:, 1]) > 3)
            boxes = boxes[keep]
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
                boxes[:, [0, 2]] = cw - boxes[:, [2, 0]]
            img = np.clip(
                img.astype(np.float32) * np.random.uniform(0.7, 1.3) + np.random.uniform(-20, 20),
                0,
                255,
            ).astype(np.uint8)
        out, k = letterbox(np.ascontiguousarray(img), self.size)
        boxes[:, :4] *= k
        return out, boxes

    def __getitem__(self, i: int):
        img, boxes = self.load(i)
        o = self.size // STRIDE
        heat = np.zeros((len(MONEY_CLASSES), o, o), np.float32)
        reg = np.zeros((self.max_obj, 4), np.float32)  # wh (katakda), offset
        ind = np.zeros(self.max_obj, np.int64)
        mask = np.zeros(self.max_obj, np.float32)
        for j, (x1, y1, x2, y2, c) in enumerate(boxes[: self.max_obj]):
            bw, bh = (x2 - x1) / STRIDE, (y2 - y1) / STRIDE
            cx, cy = (x1 + x2) / 2 / STRIDE, (y1 + y2) / 2 / STRIDE
            ix, iy = min(int(cx), o - 1), min(int(cy), o - 1)
            r = max(0, int(gaussian_radius(bh, bw)))
            ys, xs = np.ogrid[-r : r + 1, -r : r + 1]
            g = np.exp(-(xs * xs + ys * ys) / (2 * ((2 * r + 1) / 6) ** 2))
            t, b = min(iy, r), min(o - iy, r + 1)
            lft, rt = min(ix, r), min(o - ix, r + 1)
            hm = heat[int(c), iy - t : iy + b, ix - lft : ix + rt]
            np.maximum(hm, g[r - t : r + b, r - lft : r + rt], out=hm)
            reg[j] = [bw, bh, cx - ix, cy - iy]
            ind[j] = iy * o + ix
            mask[j] = 1
        return (
            torch.from_numpy(to_input([img])[0]),
            torch.from_numpy(heat),
            torch.from_numpy(reg),
            torch.from_numpy(ind),
            torch.from_numpy(mask),
        )


def focal(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(pred).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pos_l = torch.log(p) * (1 - p) ** 2 * pos
    neg_l = torch.log(1 - p) * p**2 * (1 - gt) ** 4 * neg
    n = pos.sum()
    return -(pos_l.sum() + neg_l.sum()) / torch.clamp(n, min=1.0)


def gather(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    n, c = feat.shape[:2]
    f = feat.view(n, c, -1).permute(0, 2, 1)
    return f.gather(1, ind[..., None].expand(-1, -1, c))


def predict(model: nn.Module, ds: MoneyDataset, dev, thr: float = 0.05):
    exp = Exported(model).eval()
    preds, gts = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            img, boxes = ds.load(i)
            h, wh, off = exp(torch.from_numpy(to_input([img])).to(dev))
            preds.append(
                decode(
                    h[0].cpu().numpy(),
                    wh[0].cpu().numpy(),
                    off[0].cpu().numpy(),
                    STRIDE,
                    thr=thr,
                    topk=100,
                )
            )
            gts.append(boxes)
    return preds, gts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, help="Label Studio JSON eksporti (rasm vazifalar)")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--register", action="store_true")
    args = ap.parse_args()
    seed_all(0)
    if args.synthetic:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix="kassa_money_"))
        items = make_synthetic(root, args.synthetic)
        args.out = args.out or root / "money_det_synthetic.onnx"
    elif args.export:
        items = load_ls(args.export, data_dir())
    else:
        raise SystemExit("--export yoki --synthetic kerak")
    parts = {s: [it for it in items if it["split"] == s] for s in ("train", "val", "test")}
    print(
        {k: len(v) for k, v in parts.items()},
        "obyektlar:",
        int(sum(len(it["boxes"]) for it in items)),
    )
    dev = device()
    dl = torch.utils.data.DataLoader(
        MoneyDataset(parts["train"], args.size, True),
        batch_size=args.batch,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
    )
    model = MoneyNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * max(len(dl), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1)))
    )
    val_ds = MoneyDataset(parts["val"], args.size, False)
    best, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for img, heat, reg, ind, mask in dl:
            img, heat, reg, ind, mask = (t.to(dev) for t in (img, heat, reg, ind, mask))
            h, wh, off = model(img)
            m = mask[..., None]
            l_wh = (F.l1_loss(gather(wh, ind), reg[..., :2], reduction="none") * m).sum()
            l_off = (
                F.l1_loss(torch.sigmoid(gather(off, ind)), reg[..., 2:], reduction="none") * m
            ).sum()
            loss = focal(h, heat) + (0.1 * l_wh + l_off) / torch.clamp(mask.sum(), min=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            tot += float(loss)
        if (ep + 1) % max(1, args.epochs // 10) == 0 or ep == args.epochs - 1:
            res = detection_ap(*predict(model, val_ds, dev), len(MONEY_CLASSES))
            print(
                f"davr {ep + 1}/{args.epochs}: loss {tot / max(len(dl), 1):.3f}, "
                f"val mAP50 {res['map50']:.3f}"
            )
            if res["map50"] > best:
                best = res["map50"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_part = "test" if parts["test"] else "val"
    res = detection_ap(
        *predict(model, MoneyDataset(parts[test_part], args.size, False), dev), len(MONEY_CLASSES)
    )
    print(json.dumps(res, indent=1))
    out = args.out or Path(__file__).resolve().parents[1] / "models" / (
        f"money_det_{datetime.now():%Y%m%d_%H%M}.onnx"
    )
    exp = Exported(model).eval().cpu()
    x0 = torch.zeros(1, 3, args.size, args.size)
    with torch.no_grad():
        ref = [t.numpy() for t in exp(x0)]
    export_onnx(
        exp,
        (x0,),
        out,
        ["image"],
        ["heatmap", "wh", "offset"],
        {"classes": ",".join(MONEY_CLASSES), "input_size": args.size, "stride": STRIDE},
    )
    check_onnx(out, {"image": x0.numpy()}, ref)
    metrics = {"map50": res["map50"], "val_map50": best}
    if res.get("map50_small") is not None:
        metrics["map50_small"] = res["map50_small"]
    ap50 = {c: a for c, a in zip(MONEY_CLASSES, res["ap50"], strict=True)}
    finish(
        "money_detector",
        out,
        metrics,
        {"test_split": test_part, "ap50": ap50, "samples": {k: len(v) for k, v in parts.items()}},
        args.register and not args.synthetic,
        "stol kesimida o'qitilgan",
    )


if __name__ == "__main__":
    main()
