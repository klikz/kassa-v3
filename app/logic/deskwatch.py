"""Stol kataklarini o'rganilgan fon bilan **tuzilma** bo'yicha solishtirish (cv_grok
`cv/scene_change.py` asosida).

Katak yorqinligi emas, ichidagi qirralar solishtiriladi (o'rtachasi ayirilgan normallangan
korrelyatsiya): chiroq, avtomatik ekspozitsiya yoki IR rejim yorqinlikni o'zgartiradi, qirralar
joyida qoladi, narsa esa o'z qirralarini olib keladi. Yo'nalish (`direction_score`, -1..1):
tuzilma ko'paygan bo'lsa narsa qo'yilgan (+), kamaygan bo'lsa stolda turgan narsa olingan (-).
"""

from __future__ import annotations

import cv2
import numpy as np

CELL = 10  # katak tomoni (kesilgan rasm pikselida)
TEXTURE = 4.0  # shundan kam yoyilgan katakda tuzilma yo'q
NCC_CHANGED = 0.5
SPREAD_RATIO = 2.5
CLIPPED_SHARE = 0.3
DIR_MIN = 0.1  # shundan kichik yo'nalish bahosi - noaniq


def direction_score(cur: np.ndarray, bg: np.ndarray) -> float:
    """Narsa paydo bo'ldimi (+) yoki ketdimi (-): ikki kulrang kesim (bir xil o'lcham).
    Yoyilish va qirralar kuchining normallangan farqlari o'rtachasi, -1..1."""
    cur, bg = np.asarray(cur, np.float32), np.asarray(bg, np.float32)

    def grad(x: np.ndarray) -> float:
        gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.sqrt(gx * gx + gy * gy).mean())

    sa, sb = float(cur.std()), float(bg.std())
    ga, gb = grad(cur), grad(bg)
    return 0.5 * (sa - sb) / (sa + sb + 1e-6) + 0.5 * (ga - gb) / (ga + gb + 1e-6)


def _cells(image: np.ndarray) -> np.ndarray:
    rows, cols = image.shape[0] // CELL, image.shape[1] // CELL
    return image.reshape(rows, CELL, cols, CELL).transpose(0, 2, 1, 3).reshape(rows, cols, -1)


def structure(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Har katak piksellari o'rtachasiz va ularning yoyilishi (yorqinlik olib tashlangan)."""
    c = _cells(image)
    centred = c - c.mean(axis=2, keepdims=True)
    return centred, centred.std(axis=2)


def changed_cells(cur: np.ndarray, bg: np.ndarray, clipped: np.ndarray | None = None
                  ) -> np.ndarray:  # fmt: skip
    """Tuzilmasi fondan farq qiladigan kataklar. Oqarib yoki qorayib ketgan kataklar olinmaydi."""
    a, sa = structure(cur)
    b, sb = structure(bg)
    ncc = (a * b).mean(axis=-1) / np.maximum(sa * sb, 1e-6)
    textured = np.minimum(sa, sb) >= TEXTURE
    appeared = np.maximum(sa, sb) >= TEXTURE * 2
    ratio = np.maximum(sa, sb) / np.maximum(np.minimum(sa, sb), 1.0)
    out = (textured & (ncc < NCC_CHANGED)) | (appeared & (ratio > SPREAD_RATIO))
    if clipped is not None:
        out &= _cells(clipped).mean(axis=2) <= CLIPPED_SHARE
    return out
