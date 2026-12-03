"""Qo'l uchrashuvini belgilash (panel).

💵 pul / 🤝 salomlashish / 📦 boshqa / ❌ xato. Belgi hodisa turini o'zgartiradi, aniqlik
hisobotiga (`event_reviews`) va o'qitish namunalariga (`label_samples`) yoziladi. Qayta
belgilansa oxirgisi qoladi.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.storage.models import (
    Event,
    EventReview,
    EventStatus,
    EventType,
    LabelSample,
)

# kod -> (tugma, hodisa turi yoki None = xato, namuna belgisi)
CHOICES: dict[str, tuple[str, str | None, str]] = {
    "m": ("💵 Pul", "money_transfer", "pul_berish"),
    "h": ("🤝 Salomlashish", "handshake", "qol_berish"),
    "o": ("📦 Boshqa", "item_transfer", "boshqa_buyum"),
    "x": ("❌ Xato", None, "hodisa_emas"),
}
SAMPLE_KINDS = ("hand", "video")


def apply_label(db: Session, e: Event, code: str, who: str, user_id: int) -> None:
    """Belgini hodisaga, baholashga va namunalarga yozadi (commit chaqiruvchida).
    `user_id`: panel foydalanuvchisi."""
    _name, kind, sample = CHOICES[code]
    data = dict(e.data or {})
    data.setdefault("retyped_from", e.type.value)
    data["labelled_by"] = who
    e.data = data
    if kind is None:
        e.type = EventType(data["retyped_from"])
        e.status = EventStatus.rejected
    else:
        e.type = EventType(kind)
        e.status = EventStatus.changed
    db.add(EventReview(
        event_id=e.id, user_id=user_id, correct=kind is not None,
        corrected_type=EventType(kind) if kind else None, comment=f"panel: {who}"[:2000],
    ))  # fmt: skip
    rows = select(LabelSample).where(LabelSample.event_id == e.id,
                                     LabelSample.kind.in_(SAMPLE_KINDS))  # fmt: skip
    for s in db.scalars(rows):
        s.label, s.labeled_at, s.labeled_by_user_id = sample, datetime.now(UTC), user_id
        s.meta = {**(s.meta or {}), "labelled_via": f"panel: {who}"}
