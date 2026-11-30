"""Pul va buyum detektori (T5.2): stol zonasi kesimida pul, hujjat, telefon, boshqa buyum.

Model (`tools/train` dagi `train.money_det`, CenterNet uslubidagi, o'zimiz o'qitamiz) ONNX:
- kirish `image` (N, 3, S, S): stol kesimi letterbox bilan S ga, RGB, ImageNet normallash;
- chiqish `heatmap` (N, C, S/4, S/4) sigmoiddan keyin, `wh` (N, 2, S/4, S/4) piksel (S
  o'lchamida), `offset` (N, 2, S/4, S/4) katak ulushi;
- metadata: `classes` (vergul bilan), `input_size`, `stride`.
Kesim va letterbox o'qitishda ham shu funksiyalar bilan qilinadi (`desk_crop`, `letterbox`).
Ikki kassa kamerasi natijalari sinf bo'yicha eng yuqori ball bilan birlashtiriladi (`fuse`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

MONEY_CLASSES = ["pul", "hujjat", "telefon", "boshqa"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def desk_crop(img: np.ndarray, desk: np.ndarray, expand: float = 0.15
              ) -> tuple[np.ndarray, tuple[int, int]]:  # fmt: skip
    """Stol (kadrga nisbiy ko'pburchak) atrofidagi to'rtburchak kesim va uning chap-yuqori
    burchagi (piksel)."""
    h, w = img.shape[:2]
    pts = np.asarray(desk, np.float64) * [w, h]
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    dx, dy = (x2 - x1) * expand, (y2 - y1) * expand
    x1, y1 = int(max(0, x1 - dx)), int(max(0, y1 - dy))
    x2, y2 = int(min(w, x2 + dx)), int(min(h, y2 + dy))
    return img[y1:y2, x1:x2], (x1, y1)


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Kvadrat S x S ga (chap-yuqoriga joylab, qolgani 114). Qaytaradi (rasm, masshtab)."""
    h, w = img.shape[:2]
    k = size / max(h, w, 1)
    out = np.full((size, size, 3), 114, np.uint8)
    if h and w:
        r = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))),
                       interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)  # fmt: skip
        out[: r.shape[0], : r.shape[1]] = r
    return out, k


def to_input(imgs: list[np.ndarray]) -> np.ndarray:
    x = np.stack(imgs)[..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(((x - MEAN) / STD).transpose(0, 3, 1, 2))


def decode(heat: np.ndarray, wh: np.ndarray, off: np.ndarray, stride: int, thr: float = 0.3,
           topk: int = 50) -> np.ndarray:  # fmt: skip
    """Bitta rasm: heat (C, H, W), wh (2, H, W), off (2, H, W) -> (K, 6) x1 y1 x2 y2 ball sinf
    (S o'lchamidagi pikselda). 3x3 lokal maksimumlar (NMS o'rniga)."""
    c, h, w = heat.shape
    peaks = np.stack([cv2.dilate(heat[i], np.ones((3, 3), np.float32)) for i in range(c)])
    keep = (heat == peaks) & (heat >= thr)
    ci, yi, xi = np.nonzero(keep)
    if len(ci) == 0:
        return np.zeros((0, 6), np.float32)
    s = heat[ci, yi, xi]
    order = np.argsort(-s)[:topk]
    ci, yi, xi, s = ci[order], yi[order], xi[order], s[order]
    cx = (xi + off[0, yi, xi]) * stride
    cy = (yi + off[1, yi, xi]) * stride
    bw, bh = wh[0, yi, xi], wh[1, yi, xi]
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, s, ci], 1).astype(
        np.float32
    )


def fuse(per_camera: dict[str, np.ndarray], classes: list[str]) -> dict[str, float]:
    """Kameralar natijalari: sinf -> eng yuqori ball (bir kamerada to'silsa ikkinchisi)."""
    out = {c: 0.0 for c in classes}
    for dets in per_camera.values():
        for d in dets:
            name = classes[int(d[5])]
            out[name] = max(out[name], round(float(d[4]), 3))
    return out


class MoneyDetector:
    def __init__(self, path: Path, use_trt: bool = True, thr: float = 0.3):
        from app.vision.models import _session

        self.sess = _session(path, use_trt=use_trt)
        self.name = path.stem
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.classes = meta.get("classes", ",".join(MONEY_CLASSES)).split(",")
        self.size = int(meta.get("input_size", self.sess.get_inputs()[0].shape[2]))
        self.stride = int(meta.get("stride", 4))
        self.thr = thr

    def __call__(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        """Stol kesimlari -> har biri uchun (K, 6), kesim pikselida."""
        if not crops:
            return []
        boxed = [letterbox(c, self.size) for c in crops]
        heat, wh, off = self.sess.run(["heatmap", "wh", "offset"],
                                      {"image": to_input([b for b, _ in boxed])})  # fmt: skip
        out = []
        for i, (_b, k) in enumerate(boxed):
            d = decode(heat[i], wh[i], off[i], self.stride, self.thr)
            d[:, :4] /= k
            out.append(d)
        return out

    def detect_desk(self, frames: dict[str, list[np.ndarray]], desks: dict[str, np.ndarray]
                    ) -> dict[str, Any]:  # fmt: skip
        """Kamera -> kadrlar; har kamera kadrlari natijasi, keyin kameralarni birlashtirish."""
        per: dict[str, np.ndarray] = {}
        for cam, imgs in frames.items():
            if cam not in desks or not imgs:
                continue
            dets = self([desk_crop(im, desks[cam])[0] for im in imgs])
            per[cam] = np.concatenate(dets) if dets else np.zeros((0, 6), np.float32)
        return {
            "model": self.name,
            "scores": fuse(per, self.classes),
            "cameras": {c: int(len(d)) for c, d in per.items()},
        }
