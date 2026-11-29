"""Ishonch foizini kalibrlash (T5.5): "80%" deyilgan hodisalarning ~80% i haqiqatan to'g'ri bo'lsin.

Usul: izotonik regressiya (PAV) — ishonch bo'yicha tartiblangan operator belgilaridan monoton
o'suvchi "xom ishonch -> to'g'ri bo'lish ehtimoli" bog'lanishi. Har hodisa turi uchun alohida;
belgilar kam bo'lsa (`min_n`) kalibrlanmaydi (xom qiymat qoladi).
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

SETTINGS_KEY = "confidence_calibration"


class Calibration(BaseModel):
    """{hodisa turi: [[xom, kalibrlangan], ...]} — o'suvchi nuqtalar, oraliqda chiziqli."""

    curves: dict[str, list[list[float]]] = Field(default_factory=dict)

    def apply(self, kind: str, conf: float) -> float:
        pts = self.curves.get(kind)
        if not pts:
            return conf
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        return float(np.interp(conf, x, y))


def fit_isotonic(conf: np.ndarray, correct: np.ndarray) -> list[list[float]]:
    """Pool-adjacent-violators: (xom, ehtimol) nuqtalari."""
    order = np.argsort(conf)
    x, y = np.asarray(conf, float)[order], np.asarray(correct, float)[order]
    blocks = [[xi, yi, 1.0] for xi, yi in zip(x, y, strict=True)]  # [x yig'indi, y yig'indi, n]
    merged: list[list[float]] = []
    for b in blocks:
        merged.append(b)
        while len(merged) > 1 and merged[-2][1] / merged[-2][2] > merged[-1][1] / merged[-1][2]:
            b2 = merged.pop()
            b1 = merged.pop()
            merged.append([b1[0] + b2[0], b1[1] + b2[1], b1[2] + b2[2]])
    return [[round(sx / n, 4), round(sy / n, 4)] for sx, sy, n in merged]


def reliability(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> list[dict]:
    """Kalibrovka grafigi uchun: har oraliqda o'rtacha ishonch va haqiqiy to'g'ri ulush."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    out = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = (conf >= lo) & ((conf < hi) | (i == bins - 1) & (conf <= hi))
        if m.any():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                        "confidence": round(float(conf[m].mean()), 3),
                        "accuracy": round(float(correct[m].mean()), 3)})  # fmt: skip
    return out


def ece(rows: list[dict]) -> float:
    """O'rtacha kalibrovka xatosi (oraliqlar og'irligi bilan)."""
    n = sum(r["n"] for r in rows)
    return round(sum(r["n"] * abs(r["confidence"] - r["accuracy"]) for r in rows) / max(n, 1), 4)
