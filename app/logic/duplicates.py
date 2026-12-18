"""Yuzi o'xshash shaxs juftlari: dublikatni admin ko'rib hal qiladi.

Juft bali - ikki shaxs vektorlari orasidagi eng katta o'xshashlik. Ball faqat taklif: egizaklar va
qarindoshlar ham yuqori ball oladi, shuning uchun hech narsa avtomatik birlashtirilmaydi.
"""

from __future__ import annotations

import numpy as np

from app.logic.faces import Gallery


def similar_pairs(g: Gallery, min_score: float, block: int = 1024) -> list[tuple[float, int, int]]:
    """(ball, kichik id, katta id), balli yuqorisi oldin. Xotira uchun bo'laklab hisoblanadi."""
    best: dict[tuple[int, int], float] = {}
    for start in range(0, len(g), block):
        sims = g.vectors[start : start + block] @ g.vectors.T
        rows, cols = np.nonzero(sims >= min_score)
        a, b = g.person_ids[start + rows], g.person_ids[cols]
        keep = a < b
        for x, y, s in zip(a[keep].tolist(), b[keep].tolist(),
                           sims[rows[keep], cols[keep]].tolist(), strict=True):  # fmt: skip
            if s > best.get((x, y), -1.0):
                best[x, y] = s
    return sorted(((s, a, b) for (a, b), s in best.items()), key=lambda p: (-p[0], p[1], p[2]))
