"""O'qitish uchun rasm namunalarini avtomatik olish (qo'l kontaktida).

Har qo'l kontakti hodisasida (2-bosqich natijasidan qat'i nazar, rad etilganlari ham - ular
"hodisa emas" uchun kerak) har kassa kamerasidan bitta namuna: admin uchun konturli rasm va
model kirishi (`app/logic/handfeat.py`). Taklif (admin tezroq belgilashi uchun): shu payt
sahnalashtirilgan yozuv bo'lsa ssenariy sinfi, aks holda model natijasi.
Fayllar: `<DATA_DIR>/labeling/hand/<sana>/<uuid>.jpg|.npz`; jadval `label_samples`.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import cv2
import numpy as np
from loguru import logger

from app.logic import handfeat as hf
from app.logic.splits import assign


def staged_label(db, at: datetime) -> str | None:
    """Shu payt davom etayotgan sahnalashtirilgan yozuv ssenariysining qo'l sinfi."""
    from sqlalchemy import or_, select

    from app.logic.scenarios import BY_ID
    from app.storage.models import StagedTake

    t = db.scalar(select(StagedTake).where(
        StagedTake.valid.is_(True), StagedTake.started_at <= at,
        or_(StagedTake.ended_at.is_(None), StagedTake.ended_at >= at)))  # fmt: skip
    sc = BY_ID.get(t.scenario) if t else None
    return sc.label if sc and sc.label in hf.HAND_CLASSES else None


def capture_hand(session_factory: Callable[[], Any], event_id: int | None, ev, history: dict,
                 result: dict[str, Any] | None = None) -> int:  # fmt: skip
    """Namunalarni saqlaydi; qaytaradi: saqlangan namunalar soni."""
    from app.config import get_settings
    from app.storage.models import LabelSample
    from app.vision.handaction import window_frames

    at = datetime.fromtimestamp((ev.start + ev.end) / 2, UTC)
    root = get_settings().data_dir / "labeling" / "hand" / datetime.now().strftime("%Y-%m-%d")
    saved = []
    for cam, hist in history.items():
        s = hf.make_sample(window_frames(hist, ev.start, ev.end))
        if s is None:
            continue
        root.mkdir(parents=True, exist_ok=True)
        name = uuid.uuid4().hex[:12]
        img_path, data_path = root / f"{name}.jpg", root / f"{name}.npz"
        cv2.imwrite(str(img_path), s["image"], [cv2.IMWRITE_JPEG_QUALITY, 90])
        np.savez_compressed(data_path, crops=s["crops"])
        saved.append((cam, img_path, data_path, s["meta"]))
    if not saved:
        return 0
    with session_factory() as db:
        sug, src, score = staged_label(db, at), "ssenariy", None
        if sug is None and result and result.get("action") in hf.HAND_CLASSES:
            sug, src, score = result["action"], "model", result.get("score")
        group = f"event-{event_id}" if event_id else f"t-{int(ev.start)}"
        for cam, img_path, data_path, meta in saved:
            db.add(LabelSample(
                kind="hand", event_id=event_id or None, camera_id=cam, at=at,
                image_path=str(img_path), data_path=str(data_path),
                suggestion=sug, suggestion_source=src if sug else None, suggestion_score=score,
                split=assign(group), meta=meta,
            ))  # fmt: skip
        db.commit()
    logger.info("O'qitish uchun {} ta rasm saqlandi (hodisa {})", len(saved), event_id)
    return len(saved)
