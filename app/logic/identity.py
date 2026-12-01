"""Yagonalik qoidasi: bir kamerada bir vaqtda bitta shaxs faqat bitta trekda bo'ladi.

Bir nechta trek bitta shaxsga da'vo qilsa, dalili kuchlisi qoladi: yangi yuz > eski yuz >
sessiya > pol xaritasi (POL) > kiyim, tengida ishonchi yuqorisi. Qolganlari noma'lum
bo'ladi. Bitta odamga tushgan ustma-ust ikki ramka bundan mustasno.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

SAME_BOX_IOU = 0.6


def strength(person: dict[str, Any]) -> tuple[int, float]:
    method = person.get("method")
    if method == "YUZ":
        rank = 4 if person.get("fresh", True) else 3
    else:
        rank = {"TANA": 3, "SESSIYA": 2, "POL": 1}.get(method, 0)
    return rank, float(person.get("conf") or 0.0)


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def resolve(tracks: Iterable[Any]) -> list[Any]:
    """Bitta kameraning treklari; ortiqcha da'vogarlardan `person` olinadi (ro'yxati qaytadi)."""
    claims: dict[int, list[Any]] = {}
    for t in tracks:
        p = t.data.get("person")
        if p and p.get("person_id") is not None:
            claims.setdefault(p["person_id"], []).append(t)
    removed = []
    for group in claims.values():
        if len(group) < 2:
            continue
        # hozir ko'rinayotgan trek faqat bashorat qilinayotganidan ustun
        group.sort(key=lambda t: (t.det_index >= 0, strength(t.data["person"])), reverse=True)
        winner = group[0]
        for t in group[1:]:
            if _iou(t.box, winner.box) < SAME_BOX_IOU:
                del t.data["person"]
                removed.append(t)
    return removed
