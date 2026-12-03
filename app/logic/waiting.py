"""Kutish joyi: shu zonada o'tirgan odamga sessiya ochilmaydi.

Odam zonada deb tanasining pastki qismi (son) bo'yicha hisoblanadi: zona oldidan o'tayotgan
yoki faqat boshi/qo'li zonaga tushgan odam hisoblanmaydi. Holat `dwell_s` davomida saqlansagina
o'zgaradi (chegarada o'chib-yonmasligi uchun).

Kutayotgan odam yuzidan tanilsa ismi ko'rinadi, lekin: yangi "Mehmon" ochilmaydi, galereyaga
rasm qo'shilmaydi, yangi sessiya ochilmaydi, stol oldidagi mijoz hisoblanmaydi (kassirning qo'l
uchrashuvi bundan mustasno: u baribir yoziladi). Ishdan tashqari vaqt
ogohlantirishi va video yozuvga ta'sir qilmaydi.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

L_HIP, R_HIP = 11, 12
KP_THR = 0.3


def hip_point(box: np.ndarray, kps: np.ndarray | None) -> np.ndarray:
    """Son nuqtasi (kadr pikselida); ko'rinmasa ramkaning pastroq qismidan taxmin."""
    if kps is not None:
        hips = [kps[i, :2] for i in (L_HIP, R_HIP) if kps[i, 2] >= KP_THR]
        if hips:
            return np.mean(hips, axis=0)
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return np.array([(x1 + x2) / 2, y1 + 0.65 * (y2 - y1)])


def inside(p: np.ndarray, polygons: Sequence[np.ndarray]) -> bool:
    x, y = float(p[0]), float(p[1])
    for poly in polygons:
        hit = False
        for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                hit = not hit
        if hit:
            return True
    return False


@dataclass
class WaitingState:
    waiting: bool = False
    since: float | None = None  # joriy holatga zid kuzatuv boshlangan vaqt

    def update(self, in_zone: bool, ts: float, dwell_s: float) -> bool:
        if in_zone == self.waiting:
            self.since = None
        else:
            self.since = ts if self.since is None else self.since
            if ts - self.since >= dwell_s:
                self.waiting, self.since = in_zone, None
        return self.waiting
