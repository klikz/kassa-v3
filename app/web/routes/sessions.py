"""Sessiyalar va hodisalar: ro'yxat (filtrlar), sessiya vaqt chizig'i, hodisa tekshiruvi."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.config import get_settings
from app.notify.labels import CHOICES, apply_label
from app.notify.sessionvideo import PART_S
from app.storage.audit import audit
from app.storage.models import (
    AppearanceSample,
    Event,
    EventReview,
    EventStatus,
    EventType,
    Person,
    PersonSession,
    SessionLink,
    SessionStatus,
    TelegramMessage,
    Track,
    User,
)
from app.storage.reviews import apply_review
from app.storage.videosamples import HAND_EVENTS
from app.web.deps import AdminUser, CurrentUser, Db
from app.web.routes.persons import best_photos

router = APIRouter(prefix="/api", tags=["sessions"])


def _file(path: str | None) -> FileResponse:
    """Faqat ma'lumotlar papkasi ichidagi fayl."""
    if not path:
        raise HTTPException(404, "Fayl yo'q")
    root = get_settings().data_dir.resolve()
    p = Path(path).resolve()
    if root not in p.parents or not p.is_file():
        raise HTTPException(404, "Fayl yo'q")
    media = "video/mp4" if p.suffix == ".mp4" else "image/jpeg"
    return FileResponse(p, media_type=media, headers={"Cache-Control": "private"})


def _names(db: Db, ids: set[int | None]) -> dict[int, tuple[str, str]]:
    ids = {i for i in ids if i}
    if not ids:
        return {}
    return {
        p.id: (p.name, p.role.value) for p in db.scalars(select(Person).where(Person.id.in_(ids)))
    }


# --- Sessiyalar ------------------------------------------------------------------


class SessionOut(BaseModel):
    id: int
    status: SessionStatus
    started_at: datetime
    ended_at: datetime | None
    duration_s: int | None
    close_reason: str | None
    person_id: int | None
    person_name: str | None
    person_role: str | None
    photo_face_id: int | None  # shaxsning eng yaxshi yuz rasmi
    faceless: bool
    ambiguous: bool
    split_from_id: int | None
    methods: list[str]
    event_count: int
    till: int | None
    cashier_id: int | None
    cashier_name: str | None
    entered_at: datetime | None
    left_at: datetime | None


def _session_out(s: PersonSession, names, methods, events, photos) -> SessionOut:
    n = names.get(s.person_id or 0)
    dur = int((s.ended_at - s.started_at).total_seconds()) if s.ended_at else None
    return SessionOut(
        id=s.id, status=s.status, started_at=s.started_at, ended_at=s.ended_at, duration_s=dur,
        close_reason=s.close_reason.value if s.close_reason else None, person_id=s.person_id,
        person_name=n[0] if n else None, person_role=n[1] if n else None,
        photo_face_id=photos.get(s.person_id), faceless=s.faceless,
        ambiguous=s.ambiguous, split_from_id=s.split_from_id, methods=methods.get(s.id, []),
        event_count=events.get(s.id, 0), till=s.till, cashier_id=s.cashier_person_id,
        cashier_name=(names.get(s.cashier_person_id or 0) or (None,))[0],
        entered_at=s.entered_at, left_at=s.left_at,
    )  # fmt: skip


class SessionPage(BaseModel):
    total: int
    items: list[SessionOut]


@router.get("/sessions", response_model=SessionPage)
def list_sessions(
    _: CurrentUser,
    db: Db,
    status: SessionStatus | None = None,
    person_id: int | None = None,
    ambiguous: bool | None = None,
    faceless: bool | None = None,
    till: int | None = None,
    since: Annotated[datetime | None, Query(alias="from")] = None,
    until: Annotated[datetime | None, Query(alias="to")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> SessionPage:
    conds = []
    if status:
        conds.append(PersonSession.status == status)
    if person_id:
        conds.append(PersonSession.person_id == person_id)
    if ambiguous is not None:
        conds.append(PersonSession.ambiguous.is_(ambiguous))
    if till is not None:
        conds.append(PersonSession.till == till)
    if faceless is not None:
        conds.append(PersonSession.faceless.is_(faceless))
    if since:
        conds.append(PersonSession.started_at >= since)
    if until:
        conds.append(PersonSession.started_at < until)
    total = db.scalar(select(func.count()).select_from(PersonSession).where(*conds)) or 0
    rows = db.scalars(select(PersonSession).where(*conds).order_by(PersonSession.started_at.desc())
                      .limit(limit).offset(offset)).all()  # fmt: skip
    ids = [r.id for r in rows]
    methods: dict[int, list[str]] = {}
    for sid, ms in db.execute(
        select(SessionLink.session_id, SessionLink.methods).where(
            SessionLink.session_id.in_(ids), SessionLink.superseded_by_id.is_(None)
        )
    ):  # fmt: skip
        cur = methods.setdefault(sid, [])
        for m in ms or []:
            if m not in cur:
                cur.append(m)
    events = dict(db.execute(select(Event.session_id, func.count()).where(Event.session_id.in_(ids))
                             .group_by(Event.session_id)).all())  # fmt: skip
    names = _names(db, {i for r in rows for i in (r.person_id, r.cashier_person_id)})
    photos = best_photos(db, [r.person_id for r in rows if r.person_id])
    items = [_session_out(r, names, methods, events, photos) for r in rows]
    return SessionPage(total=total, items=items)


class LinkOut(BaseModel):
    id: int
    at: datetime
    camera_id: str | None
    person_id: int | None
    methods: list[str]
    confidence: float
    candidates: list[dict[str, Any]] | None
    superseded: bool
    unlinked_reason: str | None
    by_user: str | None
    evidence: dict[str, Any] | None


class SampleOut(BaseModel):
    id: int
    camera_id: str | None
    view: str
    full_body: bool
    captured_at: datetime
    has_image: bool


class TrackOut(BaseModel):
    id: int
    camera_id: str
    local_id: int
    started_at: datetime
    ended_at: datetime | None


class EventOut(BaseModel):
    id: int
    type: EventType
    at: datetime
    ended_at: datetime | None
    camera_id: str | None
    till: int | None
    session_id: int | None
    person_id: int | None
    person_name: str | None
    methods: list[str] | None
    confidence: float
    severity: int
    status: EventStatus
    silent: bool
    has_image: bool
    has_clip: bool
    data: dict[str, Any] | None
    review: dict[str, Any] | None = None


class SessionDetail(SessionOut):
    links: list[LinkOut]
    samples: list[SampleOut]
    tracks: list[TrackOut]
    events: list[EventOut]
    splits: list[int]


def _event_out(e: Event, names, review=None) -> EventOut:
    n = names.get(e.person_id or 0)
    return EventOut(
        id=e.id, type=e.type, at=e.at, ended_at=e.ended_at, camera_id=e.camera_id, till=e.till,
        session_id=e.session_id, person_id=e.person_id, person_name=n[0] if n else None,
        methods=e.methods, confidence=e.confidence, severity=e.severity, status=e.status,
        silent=e.silent, has_image=bool(e.image_path), has_clip=bool(e.clip_path), data=e.data,
        review=review,
    )  # fmt: skip


def _get_session(db: Db, sid: int) -> PersonSession:
    s = db.get(PersonSession, sid)
    if s is None:
        raise HTTPException(404, "Sessiya topilmadi")
    return s


@router.get("/sessions/{sid}", response_model=SessionDetail)
def get_session(sid: int, _: CurrentUser, db: Db) -> SessionDetail:
    s = _get_session(db, sid)
    links = db.scalars(select(SessionLink).where(SessionLink.session_id == sid)
                       .order_by(SessionLink.at, SessionLink.id)).all()  # fmt: skip
    events = db.scalars(select(Event).where(Event.session_id == sid).order_by(Event.at)).all()
    users = {u.id: u.username for u in db.scalars(select(User).where(
        User.id.in_({lk.by_user_id for lk in links if lk.by_user_id})))}  # fmt: skip
    names = _names(db, {s.person_id, s.cashier_person_id} | {e.person_id for e in events})
    methods = {sid: list(dict.fromkeys(m for lk in links if not lk.superseded_by_id
                                       for m in lk.methods or []))}  # fmt: skip
    photos = best_photos(db, [s.person_id] if s.person_id else [])
    base = _session_out(s, names, methods, {sid: len(events)}, photos)
    samples = db.scalars(select(AppearanceSample).where(AppearanceSample.session_id == sid)
                         .order_by(AppearanceSample.captured_at)).all()  # fmt: skip
    tracks = db.scalars(select(Track).where(Track.session_id == sid).order_by(Track.started_at))
    splits = db.scalars(select(PersonSession.id).where(PersonSession.split_from_id == sid)).all()
    return SessionDetail(
        **base.model_dump(),
        links=[LinkOut(
            id=lk.id, at=lk.at, camera_id=lk.camera_id, person_id=lk.person_id,
            methods=lk.methods or [], confidence=lk.confidence, candidates=lk.candidates,
            superseded=lk.superseded_by_id is not None
            or bool((lk.evidence or {}).get("unlinked")),
            unlinked_reason=(lk.evidence or {}).get("unlinked"),
            by_user=users.get(lk.by_user_id or 0), evidence=lk.evidence,
        ) for lk in links],
        samples=[SampleOut(id=x.id, camera_id=x.camera_id, view=x.view, full_body=x.full_body,
                           captured_at=x.captured_at, has_image=bool(x.image_path))
                 for x in samples],
        tracks=[TrackOut(id=t.id, camera_id=t.camera_id, local_id=t.local_id,
                         started_at=t.started_at, ended_at=t.ended_at) for t in tracks],
        events=[_event_out(e, names) for e in events],
        splits=list(splits),
    )  # fmt: skip


class VideoOut(BaseModel):
    name: str
    camera_id: str
    part: int
    size: int
    start: datetime | None = None  # video boshlangan vaqt (hodisaga o'tish uchun)


def _session_videos(sid: int) -> list[Path]:
    d = get_settings().data_dir / "clips" / "sessions" / str(sid)
    return sorted(d.glob("*.mp4")) if d.is_dir() else []


@router.get("/sessions/{sid}/videos", response_model=list[VideoOut])
def session_videos(sid: int, _: CurrentUser, db: Db) -> list[VideoOut]:
    """Sessiya videolari (`data/clips/sessions/<id>/`): kamera va qism bo'yicha."""
    _get_session(db, sid)
    starts = {}
    for meta in db.scalars(select(TelegramMessage.meta).where(
            TelegramMessage.session_id == sid, TelegramMessage.kind == "video")):  # fmt: skip
        if meta and meta.get("camera_id") and meta.get("start"):
            starts[f"{meta['camera_id']}{meta.get('tag', '')}"] = meta["start"]
    out = []
    for p in _session_videos(sid):
        m = re.match(r"^(?P<cam>.+?)(?P<tag>-\d+)?_(?P<part>\d+)\.mp4$", p.name)
        part = int(m["part"]) if m else 0
        t = starts.get(f"{m['cam']}{m['tag'] or ''}") if m else None
        # bir oraliq bir necha faylga bo'lingan: keyingilari `PART_S` dan boshlanadi
        start = None if t is None else datetime.fromtimestamp(t + part * PART_S, UTC)
        out.append(VideoOut(name=p.name, camera_id=m["cam"] if m else p.stem, part=part,
                            size=p.stat().st_size, start=start))  # fmt: skip
    return sorted(out, key=lambda v: (v.camera_id, v.part))


@router.get("/sessions/{sid}/videos/{name}", response_class=FileResponse)
def session_video(sid: int, name: str, _: CurrentUser, db: Db) -> FileResponse:
    _get_session(db, sid)
    p = next((x for x in _session_videos(sid) if x.name == name), None)
    return _file(str(p) if p else None)


@router.get("/sessions/{sid}/samples/{sample_id}/image", response_class=FileResponse)
def sample_image(sid: int, sample_id: int, _: CurrentUser, db: Db) -> FileResponse:
    x = db.get(AppearanceSample, sample_id)
    if x is None or x.session_id != sid:
        raise HTTPException(404, "Namuna topilmadi")
    return _file(x.image_path)


# --- Hodisalar -------------------------------------------------------------------


class EventPage(BaseModel):
    total: int
    items: list[EventOut]


@router.get("/events", response_model=EventPage)
def list_events(
    _: CurrentUser,
    db: Db,
    type: Annotated[list[EventType] | None, Query()] = None,  # noqa: A002
    status: EventStatus | None = None,
    session_id: int | None = None,
    person_id: int | None = None,
    camera_id: str | None = None,
    since: Annotated[datetime | None, Query(alias="from")] = None,
    until: Annotated[datetime | None, Query(alias="to")] = None,
    reviewed: bool | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> EventPage:
    conds = []
    if type:
        conds.append(Event.type.in_(type))
    if status:
        conds.append(Event.status == status)
    if session_id:
        conds.append(Event.session_id == session_id)
    if person_id:
        conds.append(Event.person_id == person_id)
    if camera_id:
        conds.append(Event.camera_id == camera_id)
    if since:
        conds.append(Event.at >= since)
    if until:
        conds.append(Event.at < until)
    has_review = select(EventReview.id).where(EventReview.event_id == Event.id).exists()
    if reviewed is not None:
        conds.append(has_review if reviewed else ~has_review)
    total = db.scalar(select(func.count()).select_from(Event).where(*conds)) or 0
    rows = db.scalars(select(Event).where(*conds).order_by(Event.at.desc()).limit(limit)
                      .offset(offset)).all()  # fmt: skip
    names = _names(db, {e.person_id for e in rows})
    reviews = _last_reviews(db, [e.id for e in rows])
    return EventPage(total=total, items=[_event_out(e, names, reviews.get(e.id)) for e in rows])


def _last_reviews(db: Db, ids: list[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if not ids:
        return out
    rows = db.execute(
        select(EventReview, User.username).outerjoin(User, User.id == EventReview.user_id)
        .where(EventReview.event_id.in_(ids)).order_by(EventReview.id)
    ).all()  # fmt: skip
    for r, username in rows:
        out[r.event_id] = {
            "correct": r.correct, "comment": r.comment, "user": username,
            "at": r.created_at.isoformat() if r.created_at else None,
            "moved_to_session_id": r.moved_to_session_id,
        }  # fmt: skip
    return out


def _get_event(db: Db, eid: int) -> Event:
    e = db.get(Event, eid)
    if e is None:
        raise HTTPException(404, "Hodisa topilmadi")
    return e


class EventDetail(EventOut):
    reviews: list[dict[str, Any]]
    candidate_session_ids: list[int] | None
    counterpart_session_id: int | None
    stage2_result: dict[str, Any] | None


@router.get("/events/{eid}", response_model=EventDetail)
def get_event(eid: int, _: CurrentUser, db: Db) -> EventDetail:
    e = _get_event(db, eid)
    names = _names(db, {e.person_id})
    rows = db.execute(
        select(EventReview, User.username).outerjoin(User, User.id == EventReview.user_id)
        .where(EventReview.event_id == eid).order_by(EventReview.id)
    ).all()  # fmt: skip
    reviews = [{"id": r.id, "correct": r.correct, "comment": r.comment, "user": u,
                "at": r.created_at, "moved_to_session_id": r.moved_to_session_id}
               for r, u in rows]  # fmt: skip
    base = _event_out(e, names, reviews[-1] if reviews else None)
    return EventDetail(**base.model_dump(), reviews=reviews,
                       candidate_session_ids=e.candidate_session_ids,
                       counterpart_session_id=e.counterpart_session_id,
                       stage2_result=e.stage2_result)  # fmt: skip


@router.get("/events/{eid}/image", response_class=FileResponse)
def event_image(eid: int, _: CurrentUser, db: Db) -> FileResponse:
    return _file(_get_event(db, eid).image_path)


@router.get("/events/{eid}/image/{side}", response_class=FileResponse)
def event_side_image(eid: int, side: str, _: CurrentUser, db: Db) -> FileResponse:
    """Hodisaning bitta kameradagi rasmi (`cashier` | `customer` tomoni)."""
    images = (_get_event(db, eid).data or {}).get("images") or {}
    return _file((images.get(side) or {}).get("path"))


@router.get("/events/{eid}/clip", response_class=FileResponse)
def event_clip(eid: int, _: CurrentUser, db: Db) -> FileResponse:
    return _file(_get_event(db, eid).clip_path)


class ReviewIn(BaseModel):
    correct: bool
    comment: str = Field(default="", max_length=2000)


@router.post("/events/{eid}/review", response_model=EventDetail)
def review_event(eid: int, body: ReviewIn, p: AdminUser, db: Db) -> EventDetail:
    """To'g'ri / noto'g'ri belgisi (aniqlik hisoboti va qayta o'qitish uchun)."""
    e = _get_event(db, eid)
    apply_review(db, e, p.user.id, body.correct, body.comment)
    audit(db, p.user, "event_review", "event", eid, body.model_dump())
    db.commit()
    return get_event(eid, p, db)


class LabelIn(BaseModel):
    code: str  # m: pul, h: salomlashish, o: boshqa, x: xato


@router.post("/events/{eid}/label", response_model=EventDetail)
def label_event(eid: int, body: LabelIn, p: AdminUser, db: Db) -> EventDetail:
    """Qo'l uchrashuvini belgilash (Telegram tugmalari bilan bir xil)."""
    e = _get_event(db, eid)
    if body.code not in CHOICES:
        raise HTTPException(422, "Noma'lum belgi")
    if e.type.value not in HAND_EVENTS:
        raise HTTPException(422, "Faqat qo'l uchrashuvi belgilanadi")
    apply_label(db, e, body.code, p.user.username, p.user.id)
    audit(db, p.user, "event_label", "event", eid, {"code": body.code})
    db.commit()
    return get_event(eid, p, db)


class MissedIn(BaseModel):
    at: datetime
    code: str  # m: pul, h: salomlashish, o: boshqa


@router.post("/sessions/{sid}/missed", response_model=EventDetail)
def add_missed(sid: int, body: MissedIn, p: AdminUser, db: Db) -> EventDetail:
    """Tizim topolmagan qo'l uchrashuvi: admin videodan vaqtini ko'rsatadi (recall uchun)."""
    s = _get_session(db, sid)
    kind = (CHOICES.get(body.code) or (None, None, None))[1]
    if kind is None:
        raise HTTPException(422, "Noma'lum belgi")
    if body.at.tzinfo is None:
        raise HTTPException(422, "Vaqt mintaqasi bilan bo'lsin")
    if s.ended_at is not None and not (s.started_at <= body.at <= s.ended_at):
        raise HTTPException(422, "Vaqt sessiya ichida bo'lsin")
    e = Event(type=EventType(kind), at=body.at, ended_at=body.at, session_id=sid, till=s.till,
              person_id=s.person_id, confidence=0.0, status=EventStatus.confirmed, silent=True,
              data={"missed": True, "labelled_by": p.user.username})  # fmt: skip
    db.add(e)
    db.flush()
    audit(db, p.user, "event_missed", "session", sid, {"at": body.at.isoformat(), "kind": kind})
    db.commit()
    return get_event(e.id, p, db)


class MoveIn(BaseModel):
    session_id: int
    comment: str = Field(default="", max_length=2000)


@router.post("/events/{eid}/move", response_model=EventDetail)
def move_event(eid: int, body: MoveIn, p: AdminUser, db: Db) -> EventDetail:
    """Hodisani boshqa sessiyaga ko'chirish (masalan noto'g'ri odamga yozilgan bo'lsa)."""
    e = _get_event(db, eid)
    target = _get_session(db, body.session_id)
    old = e.session_id
    if old == target.id:
        raise HTTPException(422, "Hodisa allaqachon shu sessiyada")
    e.session_id = target.id
    e.person_id = target.person_id
    if e.status is EventStatus.confirmed:
        e.status = EventStatus.changed
    db.add(EventReview(event_id=eid, user_id=p.user.id, correct=False, comment=body.comment,
                       moved_to_session_id=target.id))  # fmt: skip
    audit(db, p.user, "event_move", "event", eid, {"from": old, "to": target.id})
    db.commit()
    return get_event(eid, p, db)
