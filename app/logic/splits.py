"""O'qitish to'plamlari bo'linishi: train/val/test (70/15/15) guruh bo'yicha, barqaror.

Guruh (masalan `event-12`, `reid-<sessiya>`) nomining xeshi bo'yicha: bir hodisaning barcha
kameradagi namunalari bitta to'plamda. Namuna yaratilganda bo'linish bazaga yoziladi va
o'zgarmaydi (test to'plami qotirilgan, yangi modellar shu to'plamda solishtiriladi).
"""

from __future__ import annotations

import hashlib


def assign(group: str, split: dict[str, str] | None = None) -> str:
    """Barqaror bo'linish; `split` lug'atida avval berilgan bo'lsa o'zgarmaydi."""
    if split is not None and group in split:
        return split[group]
    h = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    s = "train" if h < 70 else "val" if h < 85 else "test"
    if split is not None:
        split[group] = s
    return s
