"""Qo'l harakati (pul berdi / so'rashdi / boshqa narsa) uchun rasm namunalari.

Qo'l kontakti hodisasida kadrlar buferidan avtomatik namuna olinadi:
- model kirishi: kontakt atrofidan kvadrat kesma, 3 kadr (oldin, kontakt payti, keyin), kontursiz;
- admin uchun rasm: kontakt payti kattaroq, ikki odamning qo'llari (yelka-tirsak-bilak) chizilgan
  va e'tibor beriladigan joy sariq kontur bilan belgilangan, pastida oldin/keyin kadrlari.
Admin rasmni ko'rib sinfni belgilaydi; model shu belgilar bilan o'qitiladi (`train.hand_image`).
Ish jarayonida (2-bosqich) aynan shu funksiyalar bilan kesma olinadi.

Kadrlar: `(vaqt, BGR kadr, odamlar)`, odamlar `[(trek, rol, nuqtalar (17, 3) kadrga nisbiy)]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

HAND_CLASSES = ["pul_berish", "qol_berish", "boshqa_buyum", "hodisa_emas"]
SKIP_LABEL = "yaroqsiz"  # rasm yaroqsiz (to'silgan, xira): o'qitishga kirmaydi
LABELS = [*HAND_CLASSES, SKIP_LABEL]
LABEL_UZ = {"pul_berish": "Pul berdi", "qol_berish": "So'rashdi", "boshqa_buyum": "Boshqa narsa",
            "hodisa_emas": "Hodisa emas", "yaroqsiz": "Yaroqsiz"}  # fmt: skip
WRISTS = (9, 10)
ARMS = ((5, 7, 9), (6, 8, 10))
KP_THR = 0.3
SIZE = 160  # model kirishidagi har kadr o'lchami
N_FRAMES = 3
OFFSETS_S = (-0.4, 0.0, 0.4)  # kontakt paytiga nisbatan
CROP_K = 3.0  # kesma tomoni = yelka eni x CROP_K
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COLORS = {"cashier": (235, 140, 30), "customer": (30, 140, 255), None: (200, 200, 200)}  # BGR

Person = tuple[int, str | None, np.ndarray]  # (trek, rol, (17, 3))
FrameItem = tuple[float, np.ndarray, list[Person]]


@dataclass
class Pair:
    a: int  # kassir (yoki chapdagi)
    b: int | None
    center: np.ndarray  # kadrga nisbiy (x, y)
    scale: float  # yelka eni, kadr eni ulushida
    dist: float  # eng yaqin bilaklar masofasi / yelka eni
    key: int = 0  # eng yaqin kelgan kadr indeksi


def _shoulder(k: np.ndarray) -> float:
    if min(k[5, 2], k[6, 2]) >= KP_THR:
        return float(np.linalg.norm(k[5, :2] - k[6, :2]))
    return 0.0


def _wrists(k: np.ndarray) -> list[np.ndarray]:
    return [k[i, :2] for i in WRISTS if k[i, 2] >= KP_THR]


def pick_pair(frames: list[FrameItem]) -> Pair | None:
    """Oynada bilaklari eng yaqin kelgan ikki trek; bitta odam bo'lsa faqat u."""
    best: tuple[float, int, int, np.ndarray, int] | None = None
    scales: dict[int, list[float]] = {}
    roles: dict[int, str | None] = {}
    xs: dict[int, list[float]] = {}
    for fi, (_ts, _img, people) in enumerate(frames):
        for tid, role, k in people:
            if s := _shoulder(k):
                scales.setdefault(tid, []).append(s)
            if role:
                roles[tid] = role
            xs.setdefault(tid, []).append(float(np.mean(k[[5, 6], 0])))
        for i, (ta, _ra, ka) in enumerate(people):
            for tb, _rb, kb in people[i + 1 :]:
                if ta == tb:
                    continue
                sc = max(_shoulder(ka), _shoulder(kb), 1e-3)
                for wa in _wrists(ka):
                    for wb in _wrists(kb):
                        d = float(np.linalg.norm(wa - wb)) / sc
                        if best is None or d < best[0]:
                            best = (d, ta, tb, (wa + wb) / 2, fi)
    if not xs:
        return None
    if best is None:  # juftlik yo'q: eng ko'p ko'ringan odam, markaz bilaklari o'rtasi
        tid = max(xs, key=lambda t: len(xs[t]))
        pts = [w for _t, _i, ps in frames for t, _r, k in ps if t == tid for w in _wrists(k)]
        if not pts:
            pts = [k[[5, 6], :2].mean(0) for _t, _i, ps in frames for t, _r, k in ps if t == tid]
        sc = float(np.median(scales.get(tid, [0.08])))
        return Pair(tid, None, np.mean(pts, axis=0), sc, 99.0, len(frames) // 2)
    d, ta, tb, c, fi = best

    def order(t: int) -> tuple[int, float]:
        r = roles.get(t)
        return (0 if r == "cashier" else 2 if r == "customer" else 1, float(np.mean(xs[t])))

    a, b = sorted((ta, tb), key=order)
    sc = float(np.median(scales.get(a, []) + scales.get(b, []) or [0.08]))
    return Pair(a, b, c, sc, d, fi)


def frame_indices(frames: list[FrameItem], key: int) -> list[int]:
    """Kontakt payti va undan `OFFSETS_S` oldin/keyingi eng yaqin kadrlar."""
    t0 = frames[key][0]
    ts = np.array([f[0] for f in frames])
    return [int(np.argmin(np.abs(ts - (t0 + o)))) for o in OFFSETS_S]


def square(pair: Pair, w: int, h: int, k: float = CROP_K) -> tuple[int, int, int]:
    """Kontakt markazi atrofidagi kvadrat: (x1, y1, tomon) piksel."""
    side = max(int(pair.scale * w * k), 96)
    return int(pair.center[0] * w) - side // 2, int(pair.center[1] * h) - side // 2, side


def _crop(img: np.ndarray, x1: int, y1: int, side: int, out: int) -> np.ndarray:
    s = out / side
    m = np.float32([[s, 0, -x1 * s], [0, s, -y1 * s]])
    return cv2.warpAffine(img, m, (out, out), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)  # fmt: skip


def crops(frames: list[FrameItem], pair: Pair, idx: list[int]) -> np.ndarray:
    """(N_FRAMES, SIZE, SIZE, 3) uint8 BGR, kontursiz (model kirishi)."""
    h, w = frames[0][1].shape[:2]
    x1, y1, side = square(pair, w, h)
    return np.stack([_crop(frames[i][1], x1, y1, side, SIZE) for i in idx])


def to_input(c: np.ndarray) -> np.ndarray:
    """(..., N_FRAMES, S, S, 3) uint8 BGR -> (..., 3*N_FRAMES, S, S) float32 (RGB, ImageNet)."""
    x = (c[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD
    x = np.moveaxis(x, -1, -3)  # (..., N, 3, S, S)
    return np.ascontiguousarray(x.reshape(*x.shape[:-4], -1, *x.shape[-2:]))


def _focus_polygon(people: dict[int, np.ndarray], pair: Pair, w: int, h: int) -> np.ndarray:
    """E'tibor beriladigan joy: ikki odamning tirsak va bilaklarini o'rovchi to'g'ri to'rtburchak
    (biroz kengaytirilgan), 4 burchak pikselda."""
    pts = []
    for tid in (pair.a, pair.b):
        k = people.get(tid) if tid is not None else None
        if k is None:
            continue
        pts += [k[i, :2] for i in (7, 8, 9, 10) if k[i, 2] >= KP_THR]
    pts.append(pair.center)
    p = np.array(pts) * [w, h]
    r = pair.scale * w * 0.35
    ring = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
    cloud = (p[:, None, :] + ring[None] * r).reshape(-1, 2)
    (x1, y1), (x2, y2) = cloud.min(0), cloud.max(0)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)


def _draw(frame: FrameItem, pair: Pair, x1: int, y1: int, side: int, out: int) -> np.ndarray:
    """Kadr bo'lagi: qo'llar (rol rangida) va sariq kontur."""
    _ts, img, people = frame
    h, w = img.shape[:2]
    canvas = _crop(img, x1, y1, side, out)
    s = out / side
    pmap = {tid: k for tid, _r, k in people}
    rmap = {tid: r for tid, r, _k in people}

    def tp(xy: np.ndarray) -> tuple[int, int]:
        return int((xy[0] * w - x1) * s), int((xy[1] * h - y1) * s)

    poly = _focus_polygon(pmap, pair, w, h)
    cv2.polylines(canvas, [((poly - [x1, y1]) * s).astype(np.int32)], True, (0, 230, 255),
                  max(2, out // 200), cv2.LINE_AA)  # fmt: skip
    for tid in (pair.a, pair.b):
        k = pmap.get(tid) if tid is not None else None
        if k is None:
            continue
        col = COLORS.get(rmap.get(tid), COLORS[None])
        for arm in ARMS:
            vis = [j for j in arm if k[j, 2] >= KP_THR]
            for j1, j2 in zip(vis, vis[1:], strict=False):
                cv2.line(canvas, tp(k[j1]), tp(k[j2]), col, max(2, out // 160), cv2.LINE_AA)
            if k[arm[2], 2] >= KP_THR:
                cv2.circle(canvas, tp(k[arm[2]]), max(4, out // 90), col, -1, cv2.LINE_AA)
    return canvas


def annotate(frames: list[FrameItem], pair: Pair, idx: list[int], width: int = 720) -> np.ndarray:
    """Admin uchun rasm: tepada kontakt payti (katta), pastda oldin va keyin kadrlari."""
    h, w = frames[0][1].shape[:2]
    x1, y1, side = square(pair, w, h, CROP_K * 1.6)
    big = _draw(frames[idx[1]], pair, x1, y1, side, width)
    half = width // 2
    small = [_draw(frames[idx[i]], pair, x1, y1, side, half) for i in (0, 2)]
    for im, txt in zip(small, ("oldin", "keyin"), strict=True):
        cv2.putText(im, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA)  # fmt: skip
    bottom = np.hstack(small)
    if bottom.shape[1] != width:
        bottom = cv2.resize(bottom, (width, half))
    return np.vstack([big, bottom])


def make_sample(frames: list[FrameItem]) -> dict[str, Any] | None:
    """Oynadagi kadrlardan namuna: {crops, image (BGR), pair, idx, meta}. Juftlik bo'lmasa None
    (bitta odamning qo'li kontakt emas)."""
    frames = [f for f in frames if f[1] is not None]
    if len(frames) < 2:
        return None
    pair = pick_pair(frames)
    if pair is None or pair.b is None:
        return None
    idx = frame_indices(frames, pair.key)
    roles = {tid: r for _t, _i, ps in frames for tid, r, _k in ps if r}
    meta = {"tracks": [pair.a, pair.b], "roles": [roles.get(pair.a), roles.get(pair.b)],
            "center": [round(float(v), 4) for v in pair.center], "scale": round(pair.scale, 4),
            "dist": round(pair.dist, 3), "ts": [round(frames[i][0], 3) for i in idx]}  # fmt: skip
    return {"crops": crops(frames, pair, idx), "image": annotate(frames, pair, idx), "pair": pair,
            "idx": idx, "meta": meta}  # fmt: skip


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
