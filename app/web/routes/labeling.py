"""Rasm orqali belgilash (o'qitish uchun): qo'l kontaktida avtomatik olingan rasmlar.

Admin har rasmni ko'rib (qo'llar va e'tibor beriladigan joy kontur bilan belgilangan) sinfini
tanlaydi: pul berdi, so'rashdi, boshqa narsa, hodisa emas yoki yaroqsiz. Belgilangan rasmlar
bilan model o'qitiladi (`train.hand_image`).
"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import func, select

from app.logic.handfeat import HAND_CLASSES, LABEL_UZ, LABELS
from app.storage.audit import audit
from app.storage.models import LabelSample, User
from app.web.deps import AdminUser, CurrentUser, Db
from app.web.routes.sessions import _file

router = APIRouter(prefix="/api/labeling", tags=["labeling"])
TARGET = 200  # har sinfga maqsad


class SampleOut(BaseModel):
    id: int
    kind: str
    at: datetime
    camera_id: str | None
    event_id: int | None
    suggestion: str | None
    suggestion_source: str | None
    suggestion_score: float | None
    label: str | None
    labeled_at: datetime | None
    labeled_by: str | None
    split: str


class SamplePage(BaseModel):
    items: list[SampleOut]
    total: int


class ClassCount(BaseModel):
    id: str
    name: str
    count: int
    target: int


class Stats(BaseModel):
    classes: list[ClassCount]
    unlabeled: int
    labeled: int
    by_split: dict[str, int]


def _out(s: LabelSample, users: dict[int, str]) -> SampleOut:
    return SampleOut(
        id=s.id, kind=s.kind, at=s.at, camera_id=s.camera_id, event_id=s.event_id,
        suggestion=s.suggestion, suggestion_source=s.suggestion_source,
        suggestion_score=s.suggestion_score, label=s.label, labeled_at=s.labeled_at,
        labeled_by=users.get(s.labeled_by_user_id) if s.labeled_by_user_id else None,
        split=s.split,
    )  # fmt: skip


@router.get("/stats", response_model=Stats)
def stats(_: CurrentUser, db: Db) -> Stats:
    counts = dict(db.execute(select(LabelSample.label, func.count())
                             .where(LabelSample.kind == "hand")
                             .group_by(LabelSample.label)).all())  # fmt: skip
    splits = dict(db.execute(select(LabelSample.split, func.count())
                             .where(LabelSample.kind == "hand", LabelSample.label.in_(HAND_CLASSES))
                             .group_by(LabelSample.split)).all())  # fmt: skip
    unlabeled = counts.pop(None, 0)
    return Stats(
        classes=[ClassCount(id=c, name=LABEL_UZ[c], count=counts.get(c, 0),
                            target=TARGET if c in HAND_CLASSES else 0) for c in LABELS],
        unlabeled=unlabeled, labeled=sum(counts.values()), by_split=splits,
    )  # fmt: skip


@router.get("/samples", response_model=SamplePage)
def samples(_: CurrentUser, db: Db, state: str = "unlabeled", label: str = "",
            limit: int = 50, offset: int = 0) -> SamplePage:  # fmt: skip
    q = select(LabelSample).where(LabelSample.kind == "hand")
    if state == "unlabeled":
        q = q.where(LabelSample.label.is_(None)).order_by(LabelSample.id)
    else:
        q = q.where(LabelSample.label.is_not(None)).order_by(LabelSample.labeled_at.desc())
        if label:
            q = q.where(LabelSample.label == label)
    total = db.scalar(select(func.count()).select_from(q.order_by(None).subquery())) or 0
    rows = db.scalars(q.limit(min(limit, 200)).offset(offset)).all()
    ids = {r.labeled_by_user_id for r in rows if r.labeled_by_user_id}
    users: dict[int, str] = {}
    if ids:
        users = dict(db.execute(select(User.id, User.username).where(User.id.in_(ids))).all())
    return SamplePage(items=[_out(r, users) for r in rows], total=total)


@router.get("/samples/{sid}/image", response_class=FileResponse)
def sample_image(sid: int, _: CurrentUser, db: Db) -> FileResponse:
    s = db.get(LabelSample, sid)
    if s is None:
        raise HTTPException(404, "Namuna topilmadi")
    return _file(s.image_path)


class LabelIn(BaseModel):
    label: str | None


@router.put("/samples/{sid}", response_model=SampleOut)
def set_label(sid: int, body: LabelIn, p: AdminUser, db: Db) -> SampleOut:
    s = db.get(LabelSample, sid)
    if s is None:
        raise HTTPException(404, "Namuna topilmadi")
    if body.label is not None and body.label not in LABELS:
        raise HTTPException(422, "Noma'lum sinf")
    old = s.label
    s.label = body.label
    s.labeled_at = datetime.now(UTC) if body.label else None
    s.labeled_by_user_id = p.user.id if body.label else None
    audit(db, p.user, "label_sample", "label_sample", sid, {"label": body.label, "old": old})
    db.commit()
    return _out(s, {p.user.id: p.user.username})
