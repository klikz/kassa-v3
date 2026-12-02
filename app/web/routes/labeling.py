"""Rasm orqali belgilash (o'qitish uchun): qo'l kontaktida avtomatik olingan rasmlar.

Hodisa videolari (`kind="video"`, `/staged`) ham shu yerda: qo'l hodisasida sinf tanlanadi
(shu hodisaning belgilanmagan rasmlariga ham qo'yiladi), stol hodisasida to'g'ri/noto'g'ri
(hodisa belgisi sifatida aniqlik hisobotiga kiradi).

Admin har rasmni ko'rib (qo'llar va e'tibor beriladigan joy kontur bilan belgilangan) sinfini
tanlaydi: pul berdi, so'rashdi, boshqa narsa, hodisa emas yoki yaroqsiz. Belgilangan rasmlar
bilan model o'qitiladi (`train.hand_image`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import func, select

from app.logic.handfeat import HAND_CLASSES, LABEL_UZ, LABELS
from app.storage.audit import audit
from app.storage.models import Event, EventStatus, EventType, LabelSample, User
from app.storage.reviews import apply_review
from app.storage.videosamples import DESK_EVENTS, HAND_EVENTS, KIND, video_root
from app.web.deps import AdminUser, CurrentUser, Db
from app.web.routes.sessions import _file
from app.web.routes.staged import make_preview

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
    source: str | None = None  # tashqaridan import qilingan namuna manbasi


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
        split=s.split, source=(s.meta or {}).get("source"),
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


# --- Hodisa videolari ---------------------------------------------------------

DESK_LABELS = ("togri", "notogri", "yaroqsiz")


class VideoOut(BaseModel):
    id: int
    at: datetime
    event_id: int | None
    event_type: str
    event_status: str
    group: str  # hand | desk
    cameras: list[str]
    label: str | None
    labeled_at: datetime | None
    labeled_by: str | None


class VideoPage(BaseModel):
    items: list[VideoOut]
    total: int
    unlabeled: dict[str, int]  # guruh -> belgilanmaganlar
    counts: dict[str, dict[str, int]]  # guruh -> belgi -> soni


def _group(event_type: str) -> str:
    return "hand" if event_type in HAND_EVENTS else "desk"


def _video_out(s: LabelSample, events: dict[int, Event], users: dict[int, str]) -> VideoOut:
    meta = s.meta or {}
    e = events.get(s.event_id) if s.event_id else None
    kind = e.type.value if e else meta.get("event_type", "")
    return VideoOut(
        id=s.id, at=s.at, event_id=s.event_id, event_type=kind,
        event_status=e.status.value if e else meta.get("status", ""), group=_group(kind),
        cameras=sorted(meta.get("clips", {})), label=s.label, labeled_at=s.labeled_at,
        labeled_by=users.get(s.labeled_by_user_id) if s.labeled_by_user_id else None,
    )  # fmt: skip


def _video(db: Db, sid: int) -> LabelSample:
    s = db.get(LabelSample, sid)
    if s is None or s.kind != KIND:
        raise HTTPException(404, "Video topilmadi")
    return s


def _lookups(db: Db, rows: list[LabelSample]) -> tuple[dict[int, Event], dict[int, str]]:
    eids = {r.event_id for r in rows if r.event_id}
    uids = {r.labeled_by_user_id for r in rows if r.labeled_by_user_id}
    events = {e.id: e for e in db.scalars(select(Event).where(Event.id.in_(eids)))}
    users = dict(db.execute(select(User.id, User.username).where(User.id.in_(uids))).all())
    return events, users


@router.get("/videos", response_model=VideoPage)
def videos(_: CurrentUser, db: Db, state: str = "unlabeled", group: str = "",
           limit: int = 30, offset: int = 0) -> VideoPage:  # fmt: skip
    rows = db.execute(select(LabelSample.id, LabelSample.label, LabelSample.meta)
                      .where(LabelSample.kind == KIND)).all()  # fmt: skip
    unlabeled = {"hand": 0, "desk": 0}
    counts: dict[str, dict[str, int]] = {"hand": {}, "desk": {}}
    ids = []
    for sid, label, meta in rows:
        g = _group((meta or {}).get("event_type", ""))
        if label is None:
            unlabeled[g] += 1
        else:
            counts[g][label] = counts[g].get(label, 0) + 1
        if (label is None) == (state == "unlabeled") and (not group or g == group):
            ids.append(sid)
    q = select(LabelSample).where(LabelSample.id.in_(ids))
    # navbat: eng yangisi birinchi (esda qolgan voqea, eskilari muddat bilan o'chadi)
    order = LabelSample.at.desc() if state == "unlabeled" else LabelSample.labeled_at.desc()
    page = db.scalars(q.order_by(order, LabelSample.id.desc())
                      .limit(min(limit, 100)).offset(offset)).all()  # fmt: skip
    events, users = _lookups(db, list(page))
    return VideoPage(items=[_video_out(r, events, users) for r in page], total=len(ids),
                     unlabeled=unlabeled, counts=counts)  # fmt: skip


@router.get("/videos/{sid}/{camera_id}", response_class=FileResponse)
def video_file(sid: int, camera_id: str, _: CurrentUser, db: Db) -> FileResponse:
    s = _video(db, sid)
    path = (s.meta or {}).get("clips", {}).get(camera_id)
    root = video_root().resolve()
    if not path or root not in Path(path).resolve().parents or not Path(path).is_file():
        raise HTTPException(404, "Video yo'q")
    db.close()  # qayta kodlash paytida baza ulanishi band turmasin
    try:
        out = make_preview(Path(path))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, "Videoni ko'rishga tayyorlab bo'lmadi") from e
    return FileResponse(out, media_type="video/mp4", headers={"Cache-Control": "private"})


class TypeIn(BaseModel):
    event_type: str


# hodisa turi o'zgartirilganda videoning belgisi (qo'l hodisasi bo'lib qolsa)
TYPE_LABEL = {"money_transfer": "pul_berish", "handshake": "qol_berish",
              "item_transfer": "boshqa_buyum"}  # fmt: skip
SEVERITY = {"desk_cross": 3, "desk_take": 2, "desk_put": 1, "hand_contact": 2,
            "money_transfer": 3}  # fmt: skip


@router.put("/videos/{sid}/type", response_model=VideoOut)
def retype_video(sid: int, body: TypeIn, p: AdminUser, db: Db) -> VideoOut:
    """Hodisa noto'g'ri aniqlangan bo'lsa: haqiqiy turini belgilash (masalan stol chegarasidan
    o'tish -> pul uzatish). Hodisa tasdiqlangan holatga o'tadi, eski turi `data.retyped_from`
    da qoladi; qo'l hodisasi bo'lib qolsa videoga mos belgi qo'yiladi."""
    s = _video(db, sid)
    e = db.get(Event, s.event_id) if s.event_id else None
    if e is None:
        raise HTTPException(409, "Videoning hodisasi yo'q")
    if body.event_type not in HAND_EVENTS + DESK_EVENTS:
        raise HTTPException(422, "Noma'lum hodisa turi")
    old = e.type.value
    if body.event_type != old:
        e.type = EventType(body.event_type)
        e.severity = SEVERITY.get(body.event_type, 1)
        e.status = EventStatus.changed
        e.data = {**(e.data or {}), "retyped_from": (e.data or {}).get("retyped_from", old)}
        apply_review(db, e, p.user.id, True, f"tur o'zgartirildi: {old} -> {body.event_type}")
        e.status = EventStatus.changed
    s.meta = {**(s.meta or {}), "event_type": body.event_type, "status": e.status.value}
    label = TYPE_LABEL.get(body.event_type)
    group = _group(body.event_type)
    s.label = label if group == "hand" else ("togri" if body.event_type in DESK_EVENTS else None)
    s.labeled_at = datetime.now(UTC) if s.label else None
    s.labeled_by_user_id = p.user.id if s.label else None
    audit(db, p.user, "retype_video", "label_sample", sid, {"from": old, "to": body.event_type})
    db.commit()
    events, users = _lookups(db, [s])
    return _video_out(s, events, users)


@router.put("/videos/{sid}", response_model=VideoOut)
def label_video(sid: int, body: LabelIn, p: AdminUser, db: Db) -> VideoOut:
    s = _video(db, sid)
    e = db.get(Event, s.event_id) if s.event_id else None
    group = _group(e.type.value if e else (s.meta or {}).get("event_type", ""))
    allowed = LABELS if group == "hand" else DESK_LABELS
    if body.label is not None and body.label not in allowed:
        raise HTTPException(422, "Bu video turi uchun noma'lum belgi")
    old = s.label
    now = datetime.now(UTC) if body.label else None
    s.label, s.labeled_at = body.label, now
    s.labeled_by_user_id = p.user.id if body.label else None
    if group == "desk" and e is not None and body.label in ("togri", "notogri"):
        apply_review(db, e, p.user.id, body.label == "togri", "video baholash")
    if group == "hand" and s.event_id:
        # shu hodisaning rasmlari: belgilanmagan yoki avval videodan belgilanganlari
        images = db.scalars(select(LabelSample).where(
            LabelSample.kind == "hand", LabelSample.event_id == s.event_id))  # fmt: skip
        for img in images:
            if img.label is not None and not (img.meta or {}).get("from_video"):
                continue
            img.label, img.labeled_at = body.label, now
            img.labeled_by_user_id = s.labeled_by_user_id
            img.meta = {**(img.meta or {}), "from_video": body.label is not None}
    audit(db, p.user, "label_video", "label_sample", sid, {"label": body.label, "old": old})
    db.commit()
    events, users = _lookups(db, [s])
    return _video_out(s, events, users)
