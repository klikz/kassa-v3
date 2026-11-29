"""Aniqlik hisoboti va chegaralar (T6.2, T6.4)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.logic.accuracy import (
    THRESHOLDS_KEY,
    EventThresholds,
    Review,
    report,
    suggest,
    threshold_curve,
)
from app.storage.audit import audit
from app.storage.models import Event, EventReview, EventType
from app.storage.settings import get_setting, put_setting
from app.web.deps import AdminUser, CurrentUser, Db

router = APIRouter(prefix="/api/accuracy", tags=["accuracy"])
SKIP = (EventType.session_open, EventType.session_close)


def load_reviews(db: Session, since: datetime, kind: str | None = None,
                 camera: str | None = None) -> list[Review]:  # fmt: skip
    """Har hodisaning oxirgi belgisi (ko'chirilganlar "noto'g'ri" hisoblanadi)."""
    q = (select(Event, EventReview).join(EventReview, EventReview.event_id == Event.id)
         .where(Event.at >= since, Event.type.not_in(SKIP)).order_by(EventReview.id))  # fmt: skip
    if kind:
        q = q.where(Event.type == EventType(kind))
    if camera:
        q = q.where(Event.camera_id == camera)
    last: dict[int, Review] = {}
    for e, r in db.execute(q):
        last[e.id] = Review(e.type.value, e.camera_id, e.at, e.confidence, r.correct)
    return list(last.values())


@router.get("")
def accuracy(_: CurrentUser, db: Db, weeks: Annotated[int, Query(ge=1, le=52)] = 8) -> dict:
    now = datetime.now(UTC)
    rows = load_reviews(db, now - timedelta(weeks=weeks))
    return report(rows, weeks, now)


@router.get("/thresholds")
def thresholds(_: CurrentUser, db: Db) -> dict:
    return get_setting(db, THRESHOLDS_KEY, EventThresholds).model_dump()


@router.get("/curve")
def curve(
    _: CurrentUser,
    db: Db,
    type: str,
    camera: str | None = None,  # noqa: A002
    days: Annotated[int, Query(ge=1, le=365)] = 60,
) -> dict:
    rows = load_reviews(db, datetime.now(UTC) - timedelta(days=days), type, camera)
    c = threshold_curve(rows)
    cur = get_setting(db, THRESHOLDS_KEY, EventThresholds).get(type, camera)
    return {"reviews": len(rows), "curve": c, "suggested": suggest(c), "current": cur}


class ThresholdIn(EventThresholds):
    pass


@router.put("/thresholds")
def put_thresholds(body: ThresholdIn, p: AdminUser, db: Db) -> dict:
    put_setting(db, THRESHOLDS_KEY, EventThresholds(values=body.values))
    audit(db, p.user, "settings_thresholds", "settings", THRESHOLDS_KEY, body.model_dump())
    db.commit()
    return body.model_dump()
