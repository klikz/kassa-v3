"""Kameralar orasidagi kechikishni o'lchash (T3.4).

Usul: hamma kamera bir vaqtda ko'radigan yorug'lik o'zgarishi (xona chirog'ini yoqish/o'chirish
yoki telefon chirog'i). Har kamerada o'rtacha yorqinlikning keskin sakrashi topiladi va
`vision` qo'yadigan vaqt (kadr kelgan vaqt) bo'yicha solishtiriladi. Natija: har kamera
tayanch kameraga nisbatan necha ms kech keladi; `vision` shu qiymatni kadr vaqtidan ayiradi.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

SETTINGS_KEY = "camera_sync"


class SyncSettings(BaseModel):
    delays_ms: dict[str, float] = Field(default_factory=dict)  # kamera -> kechikish (ms)
    measured_at: str | None = None
    events: int = 0


def find_steps(
    ts: np.ndarray, lum: np.ndarray, min_jump: float = 12.0, rel: float = 0.15,
    refractory_s: float = 1.0,
) -> list[tuple[float, int]]:  # fmt: skip
    """Yorqinlik sakrashlari: (vaqt, ishora). Sakrash qo'shni kadrlar orasida emas, 3 kadrlik
    oyna bo'yicha (kamera ekspozitsiyasi 1-2 kadrda moslashadi); vaqt = eng katta farq."""
    if len(lum) < 4:
        return []
    d = lum[2:] - lum[:-2]
    base = np.maximum(np.minimum(lum[2:], lum[:-2]), 1.0)
    cand = np.where((np.abs(d) >= min_jump) & (np.abs(d) / base >= rel))[0]
    out: list[tuple[float, int]] = []
    i = 0
    while i < len(cand):
        j = i
        while j + 1 < len(cand) and ts[cand[j + 1] + 1] - ts[cand[j] + 1] < refractory_s:
            j += 1
        grp = cand[i : j + 1]
        k = grp[np.argmax(np.abs(d[grp]))]
        # 1-kadrlik farqlar ichida sakrash qayerda: oynadagi eng katta qo'shni farq
        a, b = int(k), int(k) + 2
        step = a + int(np.argmax(np.abs(np.diff(lum[a : b + 1]))))
        out.append((float(ts[step + 1]), int(np.sign(d[k]))))
        i = j + 1
    return out


@dataclass
class SyncResult:
    delays_ms: dict[str, float]
    events: int
    spread_ms: dict[str, float]  # hodisalar bo'yicha tarqoqlik (aniqlik)


def match_offsets(steps: dict[str, list[tuple[float, int]]], ref: str,
                  window_s: float = 1.0) -> SyncResult:  # fmt: skip
    """Har kamera sakrashlarini tayanch kamera sakrashlariga (bir xil ishora, `window_s` ichida)
    moslab, farqlar medianasini oladi."""
    delays, spread = {ref: 0.0}, {ref: 0.0}
    n_events = len(steps.get(ref, []))
    for cam, ss in steps.items():
        if cam == ref:
            continue
        diffs = []
        for t, sgn in steps.get(ref, []):
            near = [x for x, s in ss if s == sgn and abs(x - t) <= window_s]
            if near:
                diffs.append(min(near, key=lambda x: abs(x - t)) - t)
        if diffs:
            delays[cam] = round(float(np.median(diffs)) * 1000, 1)
            spread[cam] = round(float(np.std(diffs)) * 1000, 1)
    return SyncResult(delays, n_events, spread)
