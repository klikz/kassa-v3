"""Qo'l uchrashuvi videosi (V-JEPA 2.1 + o'qitiladigan qatlam): kesma, me'yorlash va hukm qoidasi.

Uchrashuv atrofidan `N_FRAMES` kadr (`SPAN_S` soniya) qo'llar markazidan kvadrat kesiladi.
Muzlatilgan V-JEPA xususiyatlari ustida kichik qatlam o'qitiladi (`train/handclip.py`). Hukm ikki
kamera o'rtachasidan; salomlashishni pul deyish eng yomon xato, shuning uchun "pul" uchun talab
qattiqroq.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.logic import handfeat as hf

N_FRAMES = 16
SPAN_S = 2.0
SIZE = 256
CROP_K = 3.6  # kesma tomoni = yelka eni x CROP_K
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CLASSES = hf.HAND_CLASSES  # pul_berish, qol_berish, boshqa_buyum, hodisa_emas
TYPES = {"pul_berish": "money_transfer", "qol_berish": "handshake",
         "boshqa_buyum": "item_transfer"}  # fmt: skip
MAX_SHAKE_AS_MONEY = 0.03  # shundan ko'p bo'lsa model yoqilmaydi


def clip_times(start: float, end: float) -> list[float]:
    """Uchrashuv o'rtasi atrofidagi kadr vaqtlari."""
    mid = (start + end) / 2
    return [float(t) for t in mid + np.linspace(-SPAN_S / 2, SPAN_S / 2, N_FRAMES)]


def build_clip(frames: list[hf.FrameItem]) -> np.ndarray | None:
    """(N_FRAMES, SIZE, SIZE, 3) uint8 BGR; juftlik topilmasa None. Kam bo'lsa kadr takrorlanadi."""
    frames = sorted((f for f in frames if f[1] is not None), key=lambda f: f[0])
    if len(frames) < N_FRAMES // 2:
        return None
    pair = hf.pick_pair(frames)
    if pair is None or pair.b is None:
        return None
    h, w = frames[0][1].shape[:2]
    x1, y1, side = hf.square(pair, w, h, CROP_K)
    ts = np.array([f[0] for f in frames])
    grid = np.linspace(ts[0], ts[-1], N_FRAMES)
    idx = [int(np.argmin(np.abs(ts - g))) for g in grid]
    return np.stack([hf._crop(frames[i][1], x1, y1, side, SIZE) for i in idx])


def to_input(clip: np.ndarray) -> np.ndarray:
    """(T, S, S, 3) uint8 BGR -> (1, 3, T, S, S) float32 (RGB, ImageNet)."""
    x = (clip[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(3, 0, 1, 2)[None])


@dataclass
class Verdict:
    label: str | None  # sinf yoki None (ishonchsiz)
    probs: dict[str, float]


def decide(probs: list[np.ndarray], sure: float = 0.6, money_sure: float = 0.75) -> Verdict:
    """Kameralar ehtimollari -> hukm. Kameralar har xil sinf desa ishonchsiz."""
    if not probs:
        return Verdict(None, {})
    mean = np.mean(probs, axis=0)
    out = {c: round(float(p), 3) for c, p in zip(CLASSES, mean, strict=True)}
    best = int(np.argmax(mean))
    if len({int(np.argmax(p)) for p in probs}) > 1:
        return Verdict(None, out)
    need = money_sure if CLASSES[best] == "pul_berish" else sure
    return Verdict(CLASSES[best] if mean[best] >= need else None, out)


def combine(clip: str | None, judge: str | None) -> str | None:
    """Video hukmi va qo'l o'lchovlari taxmini (`judge`: money | handshake | uncertain | None)
    birga: zid bo'lsa hukm yo'q. Qaytaradi: hodisa turi yoki None."""
    if clip is None or clip not in TYPES:
        return None
    if clip == "pul_berish" and judge == "handshake":
        return None
    if clip == "qol_berish" and judge == "money":
        return None
    return TYPES[clip]


def gate(truth: list[str], guess: list[str | None]) -> tuple[bool, float]:
    """Yoqish mumkinmi: salomlashishlarning qancha ulushi pul deyilgan (test to'plamida)."""
    shakes = [g for t, g in zip(truth, guess, strict=True) if t == "qol_berish"]
    if not shakes:
        return False, 1.0
    rate = sum(g == "pul_berish" for g in shakes) / len(shakes)
    return rate <= MAX_SHAKE_AS_MONEY, rate
