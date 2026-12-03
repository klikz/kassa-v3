"""Baholash uchun avtomatik yig'iladigan hodisa videolari.

Stol va qo'l hodisasining kassa kameralari kliplari tayyor bo'lgach `data/labeling/video/<hodisa>/`
ga nusxalanadi (hodisa kliplarining saqlash muddati ularga tegmaydi) va `label_samples` ga
`kind="video"` yozuvi qo'shiladi. Belgilanmaganlari `video_days` dan keyin o'chiriladi.

Stol aniqlagichi bitta harakatni bir necha hodisa qilib yozadi (har narsa guruhiga bittadan):
ketma-ket takrorlanganiga bitta video yetadi (`group_repeats` qoidasi). Hodisalarning o'zi qoladi.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.desk.candidates import GROUP_GAP_S
from app.logic.splits import assign
from app.storage.models import Event, LabelSample

KIND = "video"
HAND_EVENTS = ("hand_contact", "money_transfer", "handshake", "item_transfer")
DESK_EVENTS = ("desk_take", "desk_put", "desk_pass", "desk_cross")


def video_root() -> Path:
    return get_settings().data_dir / "labeling" / "video"


# zanjir shundan uzoqqa cho'zilmaydi: qidiruv shu oraliq bilan cheklanadi
CHAIN_MAX = timedelta(hours=1)


def _span(e: Event) -> list[float]:
    return [e.at.timestamp(), (e.ended_at or e.at).timestamp()]


def _absorb(db: Session, e: Event) -> bool:
    """Shu harakatning videosi bor bo'lsa (sessiya, tur va rollar bir xil, oraliq `GROUP_GAP_S`
    ichida), uning oralig'i kengaytiriladi va True. Tartibga bog'liq emas: kliplar hodisa
    vaqti tartibida tayyor bo'lmasligi mumkin."""

    def roles(x: Event) -> tuple:
        return (x.data or {}).get("from_role"), (x.data or {}).get("to_role")

    start, end = _span(e)
    rows = db.execute(
        select(LabelSample, Event).join(Event, Event.id == LabelSample.event_id)
        .where(LabelSample.kind == KIND, Event.id != e.id, Event.type == e.type,
               Event.session_id == e.session_id,
               LabelSample.at.between(e.at - CHAIN_MAX, e.at + CHAIN_MAX))
    ).all()  # fmt: skip
    for sample, other in rows:
        first, last = (sample.meta or {}).get("span") or _span(other)
        if roles(other) == roles(e) and start <= last + GROUP_GAP_S and end >= first - GROUP_GAP_S:
            sample.meta = {**(sample.meta or {}), "span": [min(first, start), max(last, end)]}
            db.flush()
            return True
    return False


def add_video_sample(db: Session, e: Event) -> LabelSample | None:
    """Hodisa kliplaridan baholash yozuvi (klip yo'q, yozuv bor yoki shu harakatning videosi
    allaqachon olingan bo'lsa None; commit chaqiruvchida)."""
    kind = e.type.value
    if kind not in HAND_EVENTS + DESK_EVENTS:
        return None
    if db.scalar(select(LabelSample.id).where(LabelSample.kind == KIND,
                                              LabelSample.event_id == e.id)):  # fmt: skip
        return None
    sources = {cam: Path(p) for cam, p in ((e.data or {}).get("clips") or {}).items()
               if Path(p).is_file()}  # fmt: skip
    if not sources or _absorb(db, e):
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
        meta={"clips": clips, "event_type": kind, "status": e.status.value, "span": _span(e)},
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
