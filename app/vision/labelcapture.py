"""O'qitish uchun rasm namunalari (qo'l uchrashuvida).

Har uchrashuvdan har kassa kamerasiga bitta namuna: admin uchun konturli rasm va model kirishi
(`app/logic/handfeat.py`). Kadrlarni `app/desk/media.py` beradi. Taklif (admin tezroq belgilashi
uchun): shu payt sahnalashtirilgan yozuv bo'lsa ssenariy sinfi, aks holda `judge` taxmini.
Fayllar: `<DATA_DIR>/labeling/hand/<sana>/<uuid>.jpg|.npz`; jadval `label_samples`.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import cv2
import numpy as np
from loguru import logger

from app.logic import handfeat as hf
from app.logic.splits import assign

JUDGE_LABELS = {"money": "pul_berish", "handshake": "qol_berish"}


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


def save_samples(db, e, samples: list[tuple[str, dict[str, Any]]]) -> int:
    """Uchrashuv namunalarini saqlaydi (commit chaqiruvchida): (kamera, `hf.make_sample`)."""
    from app.config import get_settings
    from app.storage.models import LabelSample

    if not samples:
        return 0
    root = get_settings().data_dir / "labeling" / "hand" / datetime.now().strftime("%Y-%m-%d")
    root.mkdir(parents=True, exist_ok=True)
    sug, src, score = staged_label(db, e.at), "ssenariy", None
    judge = (e.data or {}).get("judge") or {}
    if sug is None and (guess := JUDGE_LABELS.get(judge.get("verdict"))):
        sug, src, score = guess, "model", judge.get("p_money")
    for cam, s in samples:
        name = uuid.uuid4().hex[:12]
        img_path, data_path = root / f"{name}.jpg", root / f"{name}.npz"
        cv2.imwrite(str(img_path), s["image"], [cv2.IMWRITE_JPEG_QUALITY, 90])
        extra = {} if s.get("clip") is None else {"clip": s["clip"]}  # V-JEPA o'qitish uchun
        np.savez_compressed(data_path, crops=s["crops"], **extra)
        db.add(LabelSample(
            kind="hand", event_id=e.id, camera_id=cam, at=e.at, image_path=str(img_path),
            data_path=str(data_path), suggestion=sug, suggestion_source=src if sug else None,
            suggestion_score=score, split=assign(f"event-{e.id}"), meta=s["meta"],
        ))  # fmt: skip
    logger.info("O'qitish uchun {} ta rasm saqlandi (hodisa {})", len(samples), e.id)
    return len(samples)
