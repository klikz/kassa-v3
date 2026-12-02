"""HOI-DETR (qo'ldagi buyum) bilan aloqa: papka orqali so'rov va javob.

HOI-DETR eski kutubxonalar talab qiladi (Python 3.7, torch 1.11), shuning uchun alohida muhit va
jarayonda ishlaydi (`app/hoi/worker.py`, `deploy/hoi_env.sh`). Aloqa fayl orqali:
    <DATA_DIR>/hoi/in/<hodisa>.json  ->  <DATA_DIR>/hoi/out/<hodisa>.json
Soya rejimi: natija hodisaga dalil bo'lib yoziladi (`data.hoi`), hukmga ta'sir qilmaydi. Ishchi
o'chiq bo'lsa hech narsa kutilmaydi, eski so'rovlar o'chiriladi.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

KEEP_S = 6 * 3600.0
MAX_QUEUE = 100
NEAR = 1.2  # qo'l ramkasi markazi bilakdan (yelka eni ulushida) shuncha yaqin bo'lsa o'shaniki


class HoiSpool:
    def __init__(self, data_dir: Path) -> None:
        self.inbox = Path(data_dir) / "hoi" / "in"
        self.outbox = Path(data_dir) / "hoi" / "out"

    @property
    def enabled(self) -> bool:
        """Ishchi bir marta ishga tushgan bo'lsa papkasi bor."""
        return self.inbox.is_dir()

    def submit(self, event_id: int, frames: list[dict[str, Any]]) -> bool:
        """`frames`: [{camera, t, path, people: [[trek, rol, 17 nuqta kadrga nisbiy]]}]."""
        if not self.enabled or not frames:
            return False
        if len(list(self.inbox.glob("*.json"))) >= MAX_QUEUE:
            return False  # ishchi to'xtagan: to'planib ketmasin
        tmp = self.inbox / f"{event_id}.part"
        tmp.write_text(json.dumps({"event_id": event_id, "frames": frames}), encoding="utf-8")
        tmp.replace(self.inbox / f"{event_id}.json")
        return True

    def results(self) -> list[tuple[int, dict[str, Any]]]:
        out = []
        for p in sorted(self.outbox.glob("*.json")) if self.outbox.is_dir() else []:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                out.append((int(p.stem), data))
            except (OSError, ValueError):
                pass
            p.unlink(missing_ok=True)
        return out

    def prune(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        for d in (self.inbox, self.outbox):
            for p in d.glob("*") if d.is_dir() else []:
                if now - p.stat().st_mtime > KEEP_S:
                    p.unlink(missing_ok=True)


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    """Ishchi javobidan hodisaga yoziladigan dalil: har kadrda qaysi rolning qo'lida buyum bor."""
    frames = []
    for f in result.get("frames") or []:
        w, h = f["size"]
        hands = []
        for d in f.get("hands") or []:
            x1, y1, x2, y2 = d["box"]
            center = np.array([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h])
            hands.append({
                "role": _owner(center, f.get("people") or []), "score": round(d["score"], 2),
                "object": round(float(d.get("object") or 0.0), 2),
                "box": [round(v, 4) for v in (x1 / w, y1 / h, x2 / w, y2 / h)],
            })  # fmt: skip
        frames.append({"camera": f["camera"], "t": f["t"], "hands": hands})
    best = {"cashier": 0.0, "customer": 0.0}
    for f in frames:
        for x in f["hands"]:
            if x["role"] in best:
                best[x["role"]] = max(best[x["role"]], x["object"])
    return {"frames": frames, "object": best, "model": result.get("model")}


def _owner(center: np.ndarray, people: list) -> str | None:
    best = None
    for _track, role, kps in people:
        k = np.asarray(kps, float)
        scale = float(np.linalg.norm(k[5, :2] - k[6, :2])) or 0.05
        for i in (9, 10):
            if k[i, 2] < 0.3:
                continue
            d = float(np.linalg.norm(k[i, :2] - center)) / scale
            if d <= NEAR and (best is None or d < best[0]):
                best = (d, role)
    return best[1] if best else None
