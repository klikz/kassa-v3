"""Hodisaga "to'g'ri / noto'g'ri" belgisi: aniqlik hisoboti va qayta o'qitish uchun."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.storage.models import Event, EventReview, EventStatus


def apply_review(db: Session, e: Event, user_id: int, correct: bool, comment: str = "") -> None:
    db.add(EventReview(event_id=e.id, user_id=user_id, correct=correct, comment=comment))
    if not correct and e.status is EventStatus.confirmed:
        e.status = EventStatus.rejected
    elif correct and e.status is EventStatus.rejected:
        e.status = EventStatus.confirmed
