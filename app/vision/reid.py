"""Kiyim: re-ID vektori va kiyim rangi (tana nuqtalari bo'yicha ustki/pastki qism).

Re-ID modeli almashtiriladigan interfeys (`ReidModel`) ortida. Boshlang'ich model:
`reid_youtu_2021nov.onnx` (OpenCV Zoo, Tencent Youtu, Apache-2.0), kirish 256x128 RGB
(ImageNet mean/std), chiqish 768. OSNet yoki OpenVINO re-ID shu interfeysni bajarsa,
`vision` o'zgarmaydi; solishtirish 5-bosqichda (o'z ma'lumotimizda o'qitish bilan).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.logic.appearance import AppearanceObs
from app.vision.models import MODELS_DIR, _session, box_to_center_scale, crop_affine

# COCO nuqtalari
NOSE, L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
KP_THR = 0.35


class ReidModel(Protocol):
    name: str
    dim: int

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """BGR kesmalar (istalgan o'lcham) -> (N, dim) L2 normallangan."""
        ...


class YoutuReid:
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(
        self,
        path: Path = MODELS_DIR / "reid_youtu_2021nov.onnx",
        max_batch: int = 32,
        use_trt: bool = True,
    ):
        self.name = path.stem
        self.wh = (128, 256)
        shape = lambda b: f"{b}x3x256x128"  # noqa: E731
        self.sess = _session(
            path, use_trt=use_trt, profile={"input": (shape(1), shape(8), shape(max_batch))}
        )
        self.input = self.sess.get_inputs()[0].name
        self.dim = int(self.sess.get_outputs()[0].shape[1])
        self.max_batch = max_batch

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        out = []
        for k in range(0, len(crops), self.max_batch):
            part = [cv2.resize(c, self.wh, interpolation=cv2.INTER_LINEAR) for c in
                    crops[k : k + self.max_batch]]  # fmt: skip
            x = np.stack(part)[..., ::-1].astype(np.float32) / 255.0
            x = ((x - self.MEAN) / self.STD).transpose(0, 3, 1, 2)
            (f,) = self.sess.run(None, {self.input: np.ascontiguousarray(x)})
            out.append(f.reshape(len(part), -1))
        v = np.concatenate(out).astype(np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


# --- Tana qismlari ------------------------------------------------------------------


def _vis(kps: np.ndarray | None, *idx: int) -> bool:
    return kps is not None and all(kps[i, 2] >= KP_THR for i in idx)


def body_regions(box: np.ndarray, kps: np.ndarray | None, shape: tuple[int, ...]):
    """(ustki, pastki | None, ustki_reid_kesma, butun_tana_ko'rinadimi) - (x1, y1, x2, y2).

    Rang uchun qismlar torsning o'rtasidan (fon va qo'llar kam tushsin), re-ID uchun ustki
    kesma boshdan songacha butun kenglikda.
    """
    h, w = shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = x2 - x1, y2 - y1
    if _vis(kps, L_SH, R_SH):
        sx = sorted([kps[L_SH, 0], kps[R_SH, 0]])
        sy = (kps[L_SH, 1] + kps[R_SH, 1]) / 2
        if _vis(kps, L_HIP, R_HIP):
            hy = (kps[L_HIP, 1] + kps[R_HIP, 1]) / 2
        else:
            hy = min(sy + max(sx[1] - sx[0], bw * 0.4) * 1.3, y2)
        width = max(sx[1] - sx[0], bw * 0.25)
        cx = (sx[0] + sx[1]) / 2
        upper = (cx - width * 0.35, sy + (hy - sy) * 0.12, cx + width * 0.35, hy - (hy - sy) * 0.08)
        upper_reid = (x1, y1, x2, min(hy + (hy - sy) * 0.1, y2))
    else:
        hy = y1 + bh * 0.55
        upper = (x1 + bw * 0.3, y1 + bh * 0.25, x2 - bw * 0.3, hy)
        upper_reid = (x1, y1, x2, hy)
    lower = None
    if _vis(kps, L_HIP, R_HIP) and (_vis(kps, L_KNEE) or _vis(kps, R_KNEE)):
        hx = sorted([kps[L_HIP, 0], kps[R_HIP, 0]])
        knees = [kps[i, 1] for i in (L_KNEE, R_KNEE) if kps[i, 2] >= KP_THR]
        ky = max(knees)
        hw = max(hx[1] - hx[0], bw * 0.2)
        cx = (hx[0] + hx[1]) / 2
        lower = (cx - hw * 0.6, hy + (ky - hy) * 0.1, cx + hw * 0.6, ky)
    full = False
    if _vis(kps, L_SH, R_SH, L_HIP, R_HIP) and (_vis(kps, L_ANK) or _vis(kps, R_ANK)):
        ay = max(kps[i, 1] for i in (L_ANK, R_ANK) if kps[i, 2] >= KP_THR)
        # tik turgan odam: son-to'piq oralig'i tors uzunligidan kam emas (o'tirganda qisqa)
        full = ay - hy >= 0.9 * (hy - sy) and bh >= 1.6 * bw and y2 < h - 3 and y1 > 2

    def clip(r):
        if r is None:
            return None
        a = (max(int(r[0]), 0), max(int(r[1]), 0), min(int(r[2]), w), min(int(r[3]), h))
        return a if a[2] - a[0] >= 4 and a[3] - a[1] >= 4 else None

    return clip(upper), clip(lower), clip(upper_reid), bool(full)


def body_view(kps: np.ndarray | None) -> str:
    """Yelkalar tartibi: oldidan chap yelka (5) tasvirning o'ng tomonida."""
    if not _vis(kps, L_SH, R_SH):
        return ""
    dx = kps[L_SH, 0] - kps[R_SH, 0]
    torso = None
    if _vis(kps, L_HIP, R_HIP):
        torso = abs((kps[L_HIP, 1] + kps[R_HIP, 1]) / 2 - (kps[L_SH, 1] + kps[R_SH, 1]) / 2)
    if torso and abs(dx) < 0.3 * torso:
        return "yon"
    return "old" if dx > 0 else "orqa"


# Rang: 12 ta tus x 3 ta to'yinganlik (rangli piksellar) + 5 ta yorug'lik (oq/kulrang/qora)
H_BINS, S_BINS, V_BINS = 12, 3, 5
COLOR_DIM = H_BINS * S_BINS + V_BINS


def color_hist(img: np.ndarray) -> np.ndarray | None:
    if img.size == 0:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    chroma = (s >= 60) & (v >= 50)
    out = np.zeros(COLOR_DIM, np.float32)
    hb = np.minimum(h[chroma] * H_BINS // 180, H_BINS - 1)
    sb = np.minimum((s[chroma] - 60) * S_BINS // 196, S_BINS - 1)
    np.add.at(out, hb * S_BINS + sb, 1)
    vb = np.minimum(v[~chroma] * V_BINS // 256, V_BINS - 1)
    np.add.at(out, H_BINS * S_BINS + vb, 1)
    tot = out.sum()
    if tot < 20:
        return None
    # qo'shni tuslar orasida yumshatish (yorug'lik va kamera rang farqi)
    ch = out[: H_BINS * S_BINS].reshape(H_BINS, S_BINS)
    ch = 0.6 * ch + 0.2 * np.roll(ch, 1, 0) + 0.2 * np.roll(ch, -1, 0)
    z = np.zeros((H_BINS, 1), np.float32)
    ch = 0.7 * ch + 0.15 * np.hstack([ch[:, 1:], z]) + 0.15 * np.hstack([z, ch[:, :-1]])
    ach = out[H_BINS * S_BINS :]
    ach = 0.7 * ach + 0.15 * np.r_[ach[1:], 0] + 0.15 * np.r_[0, ach[:-1]]
    out = np.concatenate([ch.reshape(-1), ach]).astype(np.float32)
    return out / out.sum()


def dominant_hex(img: np.ndarray) -> str:
    if img.size == 0:
        return ""
    b, g, r = np.median(img.reshape(-1, 3), axis=0).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def occlusion(box: np.ndarray, others: np.ndarray) -> float:
    """Boshqa ramkalar bu ramkaning qancha qismini qoplaydi (0..1, eng kattasi)."""
    if not len(others):
        return 0.0
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)
    return float((inter / area).max())


def sample_quality(box: np.ndarray, kps: np.ndarray | None, occ: float, shape) -> float:
    h, w = shape[:2]
    bh = float(box[3] - box[1])
    size_f = float(np.clip((bh - 60) / 140, 0.0, 1.0))
    edge = box[0] <= 2 or box[2] >= w - 3 or box[1] <= 2
    edge_f = 0.6 if edge else 1.0
    occ_f = float(np.clip(1.0 - occ / 0.25, 0.0, 1.0))  # 25% dan ko'p qoplangan = 0
    kp_f = 1.0
    if kps is not None:
        kp_f = float(np.clip((min(kps[L_SH, 2], kps[R_SH, 2]) - 0.2) / 0.4, 0.0, 1.0))
    return round(size_f * edge_f * occ_f * (0.4 + 0.6 * kp_f), 4)


class FeatureCenter:
    """Re-ID vektorlarining o'rtachasi ayirib tashlanadi (markazlash).

    Model boshqa sohada (piyodalar) o'qitilgan: bizning xonada (yuqoridan, o'tirgan odamlar)
    hamma vektor bir-biriga o'xshab ketadi, kosinus farqi kichik. O'rtacha vektorni ayirish
    bir odam / boshqa odam farqini oshiradi (sinov: bir odam 0.51 -> 0.55, fon 0.74 -> 0.34).
    O'rtacha shu joyning o'zidan yig'iladi (dastlab oddiy o'rtacha, keyin sekin EMA).
    """

    def __init__(self, dim: int, warmup: int = 50, alpha: float = 0.005):
        self.sum = np.zeros(dim, np.float64)
        self.n = 0
        self.mean: np.ndarray | None = None
        self.warmup, self.alpha = warmup, alpha

    def update(self, v: np.ndarray) -> None:
        for x in np.atleast_2d(v):
            if self.n < self.warmup:
                self.sum += x
                self.n += 1
                self.mean = (self.sum / self.n).astype(np.float32)
            else:
                assert self.mean is not None
                self.mean = ((1 - self.alpha) * self.mean + self.alpha * x).astype(np.float32)

    def apply(self, v: np.ndarray) -> np.ndarray:
        if self.mean is None or self.n < min(10, self.warmup):
            return v
        x = v - self.mean
        return (x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)

    def state(self) -> dict:
        return {"n": self.n, "mean": None if self.mean is None else self.mean.tolist()}

    def load(self, st: dict) -> None:
        if st.get("mean") is not None:
            self.mean = np.asarray(st["mean"], np.float32)
            self.n = int(st.get("n", 0))
            self.sum = self.mean.astype(np.float64) * min(self.n, self.warmup)


class ReidAdapter:
    """O'z kameralarimizda o'qitilgan proyeksiya (T5.4, `train.reid_adapter`): markazlangan
    re-ID vektori -> yangi fazo (L2 normallangan). ONNX: `x` (N, D) -> `y` (N, D2)."""

    def __init__(self, path: Path):
        from app.vision.models import _session

        self.sess = _session(path, use_trt=False)
        self.name = path.stem
        self.dim = int(self.sess.get_outputs()[0].shape[1])

    def __call__(self, v: np.ndarray) -> np.ndarray:
        if not len(v):
            return np.zeros((0, self.dim), np.float32)
        (y,) = self.sess.run(["y"], {"x": np.ascontiguousarray(v, np.float32)})
        return (y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


class AppearanceExtractor:
    """Bir nechta kadrdagi ko'p odam uchun namunalar; re-ID bitta paketda."""

    def __init__(self, model: ReidModel, thumb_h: int = 160, adapter: ReidAdapter | None = None):
        self.model = model
        self.adapter = adapter
        # bazadagi namunalar shu nom bilan: adapter almashsa eski vektorlar bilan solishtirilmaydi
        self.space_name = model.name + (f"+{adapter.name}" if adapter is not None else "")
        self.thumb_h = thumb_h
        self.center_full = FeatureCenter(model.dim)
        self.center_upper = FeatureCenter(model.dim)

    def __call__(
        self, items: list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]]
    ) -> list[AppearanceObs | None]:
        """items: (kadr, ramka, nuqtalar | None, shu kadrdagi boshqa ramkalar)."""
        crops: list[np.ndarray] = []
        plan: list[tuple | None] = []
        for frame, box, kps, others in items:
            upper, lower, upper_reid, full = body_regions(box, kps, frame.shape)
            if upper is None or upper_reid is None:
                plan.append(None)
                continue
            occ = occlusion(box, others)
            q = sample_quality(box, kps, occ, frame.shape)
            c, s = box_to_center_scale(box, 0.5, padding=1.05)
            full_crop = crop_affine(frame, c, s, (128, 256))
            ux1, uy1, ux2, uy2 = upper_reid
            up_crop = frame[uy1:uy2, ux1:ux2]
            i_full = len(crops)
            crops.append(full_crop)
            crops.append(up_crop)
            plan.append((i_full, upper, lower, full, q, kps, full_crop))
        vecs = self.model(crops)
        if len(vecs):
            # o'rtacha faqat sifatli (to'silmagan) namunalardan
            good = [p for p in plan if p is not None and p[4] >= 0.3]
            self.center_full.update(vecs[[p[0] for p in good]])
            self.center_upper.update(vecs[[p[0] + 1 for p in good]])
            vecs = vecs.copy()
            vecs[0::2] = self.center_full.apply(vecs[0::2])
            vecs[1::2] = self.center_upper.apply(vecs[1::2])
            if self.adapter is not None:
                vecs = self.adapter(vecs)
        out: list[AppearanceObs | None] = []
        for (frame, _box, _kps, _o), p in zip(items, plan, strict=True):
            if p is None:
                out.append(None)
                continue
            i_full, upper, lower, full, q, kps, full_crop = p
            ui = frame[upper[1] : upper[3], upper[0] : upper[2]]
            li = frame[lower[1] : lower[3], lower[0] : lower[2]] if lower else None
            k = self.thumb_h / full_crop.shape[0]
            out.append(
                AppearanceObs(
                    vec_full=vecs[i_full],
                    vec_upper=vecs[i_full + 1],
                    upper_color=color_hist(ui),
                    lower_color=color_hist(li) if li is not None else None,
                    full_body=full,
                    view=body_view(kps),
                    quality=q,
                    upper_hex=dominant_hex(ui),
                    lower_hex=dominant_hex(li) if li is not None else "",
                    image=cv2.resize(full_crop, None, fx=k, fy=k) if k < 1 else full_crop,
                )
            )
        return out
