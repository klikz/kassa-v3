"""Boshqaruv paneli va amallar jurnali."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel
from sqlalchemy import func, or_, select

from app.storage.models import AuditLog, Camera, Event, EventReview, EventType, PersonSession
from app.web.deps import AdminUser, CurrentUser, Db
from app.web.security import get_redis

router = APIRouter(prefix="/api", tags=["dashboard"])
CAMERA_EVENTS = [EventType.camera_offline, EventType.camera_blocked, EventType.camera_frozen,
                 EventType.camera_moved]  # fmt: skip


@router.get("/dashboard")
def dashboard(_: CurrentUser, db: Db) -> dict[str, Any]:
    """Bugungi (server mahalliy vaqti) sessiyalar, hodisalar, kameralar holati."""
    now = datetime.now().astimezone()
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    sessions_today = db.scalar(select(func.count()).where(PersonSession.started_at >= day)) or 0
    open_now = db.scalar(select(func.count()).where(PersonSession.status == "open")) or 0
    ambiguous = (
        db.scalar(
            select(func.count()).where(
                PersonSession.started_at >= day, PersonSession.ambiguous.is_(True)
            )
        )
        or 0
    )
    by_type = dict(db.execute(select(Event.type, func.count()).where(Event.at >= day)
                              .group_by(Event.type)).all())  # fmt: skip
    reviewed = select(EventReview.id).where(EventReview.event_id == Event.id).exists()
    unreviewed = (
        db.scalar(
            select(func.count()).where(
                Event.at >= day - timedelta(days=7),
                ~reviewed,
                Event.type.not_in([EventType.session_open, EventType.session_close]),
            )
        )
        or 0
    )
    hours = [0] * 24
    for (h,) in db.execute(select(PersonSession.started_at).where(PersonSession.started_at >= day)):
        hours[h.astimezone(now.tzinfo).hour] += 1
    r = get_redis()
    cams = []
    for c in db.scalars(select(Camera).order_by(Camera.till.nulls_first(), Camera.id)):
        st = r.get(f"kassa:vision_status:{c.id}")
        hl = r.get(f"kassa:cam_health:{c.id}")
        st = json.loads(st) if st else None
        cams.append({
            "id": c.id, "name": c.name, "role": c.role.value, "enabled": c.enabled,
            "analysing": bool(st and now.timestamp() - st.get("updated", 0) < 10),
            "fps": st.get("fps") if st else None, "persons": st.get("persons") if st else None,
            "problems": (json.loads(hl).get("active", []) if hl else []),
        })  # fmt: skip
    from app.config import get_settings
    from app.logic.sysmon import GPU_KEY, disk_stats, warnings
    from app.storage.models import User
    from app.web.security import verify_password

    gpus = json.loads(r.get(GPU_KEY) or "[]")
    disk = disk_stats(get_settings().data_dir)
    admin = db.scalar(select(User).where(User.username == "admin", User.is_active.is_(True)))
    default_admin = bool(admin and verify_password(admin.password_hash, "admin123"))
    recorders = {c["id"]: json.loads(r.get(f"kassa:cam_status:{c['id']}") or "{}") for c in cams}
    recorders = {k: v for k, v in recorders.items() if "recording" in v}
    system = {"gpu": gpus, "disk": disk,
              "warnings": warnings(disk, gpus, default_admin, recorders)}  # fmt: skip
    recent = db.scalars(
        select(Event)
        .where(Event.type.not_in([EventType.session_open, EventType.session_close]))
        .order_by(Event.at.desc())
        .limit(8)
    )
    return {
        "now": now.isoformat(),
        "sessions_today": sessions_today, "open_sessions": open_now,
        "ambiguous_today": ambiguous, "unreviewed_events": unreviewed,
        "events_today": {k.value: v for k, v in by_type.items()},
        "sessions_by_hour": hours, "cameras": cams, "system": system,
        "recent_events": [{"id": e.id, "type": e.type.value, "at": e.at.isoformat(),
                           "camera_id": e.camera_id, "session_id": e.session_id,
                           "status": e.status.value} for e in recent],
    }  # fmt: skip


class AuditOut(BaseModel):
    id: int
    at: datetime
    username: str
    action: str
    entity: str
    entity_id: str | None
    details: dict[str, Any] | None
    ip: str | None


class AuditPage(BaseModel):
    total: int
    items: list[AuditOut]
    actions: list[str]


@router.get("/audit", response_model=AuditPage)
def list_audit(
    _: AdminUser,
    db: Db,
    username: str = "",
    action: str = "",
    q: str = "",
    since: Annotated[datetime | None, Query(alias="from")] = None,
    until: Annotated[datetime | None, Query(alias="to")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AuditPage:
    conds = []
    if username:
        conds.append(AuditLog.username == username)
    if action:
        conds.append(AuditLog.action == action)
    if q:
        conds.append(or_(AuditLog.entity_id == q, AuditLog.entity.ilike(f"%{q}%")))
    if since:
        conds.append(AuditLog.at >= since)
    if until:
        conds.append(AuditLog.at < until)
    total = db.scalar(select(func.count()).select_from(AuditLog).where(*conds)) or 0
    rows = db.scalars(select(AuditLog).where(*conds).order_by(AuditLog.id.desc()).limit(limit)
                      .offset(offset)).all()  # fmt: skip
    actions = db.scalars(select(AuditLog.action).distinct().order_by(AuditLog.action)).all()
    return AuditPage(total=total, items=[AuditOut.model_validate(r, from_attributes=True)
                                         for r in rows], actions=list(actions))  # fmt: skip
