"""Baholash uchun avtomatik yig'iladigan hodisa videolari.

Stol va qo'l hodisasining kassa kameralari kliplari tayyor bo'lgach `data/labeling/video/<hodisa>/`
ga nusxalanadi (hodisa kliplarining saqlash muddati ularga tegmaydi) va `label_samples` ga
`kind="video"` yozuvi qo'shiladi. Belgilanmaganlari `video_days` dan keyin o'chiriladi.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.logic.splits import assign
from app.storage.models import Event, LabelSample

KIND = "video"
HAND_EVENTS = ("hand_contact", "money_transfer", "handshake", "item_transfer")
DESK_EVENTS = ("desk_take", "desk_put", "desk_pass", "desk_cross")


def video_root() -> Path:
    return get_settings().data_dir / "labeling" / "video"


def add_video_sample(db: Session, e: Event) -> LabelSample | None:
    """Hodisa kliplaridan baholash yozuvi (bo'lmasa yoki klip yo'q bo'lsa None; commit
    chaqiruvchida)."""
    kind = e.type.value
    if kind not in HAND_EVENTS + DESK_EVENTS:
        return None
    if db.scalar(select(LabelSample.id).where(LabelSample.kind == KIND,
                                              LabelSample.event_id == e.id)):  # fmt: skip
        return None
    sources = {cam: Path(p) for cam, p in ((e.data or {}).get("clips") or {}).items()
               if Path(p).is_file()}  # fmt: skip
    if not sources:
        return None
    folder = video_root() / str(e.id)
    folder.mkdir(parents=True, exist_ok=True)
    clips = {}
    for cam, src in sorted(sources.items()):
        target = folder / f"{cam}.mp4"
        shutil.copy2(src, target)
        clips[cam] = str(target)
    sample = LabelSample(
        kind=KIND, event_id=e.id, camera_id=None, at=e.at, image_path=next(iter(clips.values())),
        data_path=str(folder), split=assign(f"event-{e.id}"),
        meta={"clips": clips, "event_type": kind, "status": e.status.value},
    )  # fmt: skip
    db.add(sample)
    db.flush()
    return sample


def purge_videos(db: Session, days: float, now: datetime | None = None) -> int:
    """Belgilanmagan eski videolar (fayllari bilan); belgilanganlari qoladi."""
    limit = (now or datetime.now(UTC)) - timedelta(days=days)
    unlabeled = (LabelSample.kind == KIND, LabelSample.label.is_(None))
    old = db.scalars(select(LabelSample).where(*unlabeled, LabelSample.at < limit)).all()
    for s in old:
        folder = Path(s.data_path)
        if folder.parent == video_root():
            shutil.rmtree(folder, ignore_errors=True)
        db.delete(s)
    return len(old)
