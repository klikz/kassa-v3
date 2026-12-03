"""Shaxslar va yuz vektorlari: ro'yxat, xodimni ro'yxatga olish (rasm yuklash yoki kameradan
olish), ism va rol, dublikatlarni birlashtirish (sessiya va hodisalari bilan), o'chirish."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.postgresql import distinct_on

from app.capture.cameras import grab_snapshot, source_config
from app.config import get_settings
from app.storage import faces as repo
from app.storage.audit import audit
from app.storage.models import (
    Camera,
    Event,
    FaceEmbedding,
    Person,
    PersonRole,
    PersonSession,
    SessionLink,
)
from app.web.deps import AdminUser, CurrentUser, Db
from app.web.security import get_redis

router = APIRouter(prefix="/api/persons", tags=["persons"])

MAX_UPLOAD = 15 * 1024 * 1024
POSES = ("old", "chap", "o'ng", "yuqori", "past", "ko'zoynak")
MIN_UPLOAD_QUALITY = 0.15


class PersonOut(BaseModel):
    id: int
    name: str
    role: PersonRole
    note: str
    face_threshold: float | None
    face_count: int
    photo_face_id: int | None = None  # ro'yxatda ko'rsatiladigan eng yaxshi yuz rasmi
    merged_into_id: int | None = None
    enrollment_complete: bool | None = None
    first_seen_at: datetime | None
    last_seen_at: datetime | None
    created_at: datetime | None


class PersonIn(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    role: PersonRole = PersonRole.guest
    note: str = Field(default="", max_length=2000)


class PersonPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    role: PersonRole | None = None
    note: str | None = Field(default=None, max_length=2000)
    face_threshold: float | None = Field(default=None, ge=0.2, le=0.9)
    clear_threshold: bool = False


class FaceOut(BaseModel):
    id: int
    quality: float
    pose: str
    camera_id: str | None
    source: str
    has_image: bool
    created_at: datetime | None


class SessionBrief(BaseModel):
    id: int
    started_at: datetime
    ended_at: datetime | None
    status: str
    ambiguous: bool


class PersonDetail(PersonOut):
    faces: list[FaceOut]
    enrollment: dict
    sessions: list[SessionBrief] = []
    session_count: int = 0
    event_count: int = 0


def _get(db: Db, pid: int) -> Person:
    p = db.get(Person, pid)
    if p is None or p.is_deleted:
        raise HTTPException(404, "Shaxs topilmadi")
    return p


def best_photos(db: Db, ids: list[int]) -> dict[int, int]:
    """Har shaxsning eng yaxshi rasmli yuzi: avval old rakurs, keyin sifat bo'yicha."""
    f = FaceEmbedding
    rows = db.execute(
        select(f.person_id, f.id)
        .ext(distinct_on(f.person_id))
        .where(f.person_id.in_(ids), f.image_path.is_not(None))
        .order_by(f.person_id, (f.pose == "old").desc(), f.quality.desc(), f.id)
    ).all()
    return dict(rows)


def _out(db: Db, p: Person, count: int | None = None,
         photos: dict[int, int] | None = None) -> PersonOut:  # fmt: skip
    if photos is None:
        photos = best_photos(db, [p.id])
    if count is None:
        count = db.scalar(select(func.count()).where(FaceEmbedding.person_id == p.id)) or 0
    complete = None
    if p.role is not PersonRole.guest:
        complete = repo.enrollment(db, p.id)["complete"]
    return PersonOut(
        id=p.id, name=p.name, role=p.role, note=p.note, face_threshold=p.face_threshold,
        face_count=count, photo_face_id=photos.get(p.id), merged_into_id=p.merged_into_id,
        enrollment_complete=complete,
        first_seen_at=p.first_seen_at,
        last_seen_at=p.last_seen_at, created_at=p.created_at,
    )  # fmt: skip


def _face_out(f: FaceEmbedding) -> FaceOut:
    return FaceOut(
        id=f.id, quality=f.quality, pose=f.pose, camera_id=f.camera_id, source=f.source,
        has_image=bool(f.image_path), created_at=f.created_at,
    )  # fmt: skip


def _detail(db: Db, p: Person) -> PersonDetail:
    faces = db.scalars(
        select(FaceEmbedding).where(FaceEmbedding.person_id == p.id).order_by(FaceEmbedding.id)
    ).all()
    base = _out(db, p, len(faces))
    sessions = db.scalars(
        select(PersonSession).where(PersonSession.person_id == p.id)
        .order_by(PersonSession.started_at.desc()).limit(20)
    ).all()  # fmt: skip
    return PersonDetail(
        **base.model_dump(), faces=[_face_out(f) for f in faces],
        enrollment=repo.enrollment(db, p.id),
        sessions=[SessionBrief(id=x.id, started_at=x.started_at, ended_at=x.ended_at,
                               status=x.status.value, ambiguous=x.ambiguous) for x in sessions],
        session_count=db.scalar(select(func.count()).where(PersonSession.person_id == p.id)) or 0,
        event_count=db.scalar(select(func.count()).where(Event.person_id == p.id)) or 0,
    )  # fmt: skip


@router.get("", response_model=list[PersonOut])
def list_persons(
    _: CurrentUser,
    db: Db,
    role: Annotated[list[PersonRole] | None, Query()] = None,
    q: str = "",
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> list[PersonOut]:
    stmt = select(Person).where(Person.is_deleted.is_(False), Person.merged_into_id.is_(None))
    if role:
        stmt = stmt.where(Person.role.in_(role))
    if q:
        stmt = stmt.where(or_(Person.name.ilike(f"%{q}%"), Person.note.ilike(f"%{q}%")))
    rows = db.scalars(stmt.order_by(Person.last_seen_at.desc().nullslast(), Person.id.desc())
                      .limit(limit)).all()  # fmt: skip
    counts = dict(
        db.execute(
            select(FaceEmbedding.person_id, func.count())
            .where(FaceEmbedding.person_id.in_([p.id for p in rows]))
            .group_by(FaceEmbedding.person_id)
        ).all()
    )
    photos = best_photos(db, [p.id for p in rows])
    return [_out(db, p, counts.get(p.id, 0), photos) for p in rows]


@router.post("", response_model=PersonDetail, status_code=201)
def create_person(body: PersonIn, p: AdminUser, db: Db) -> PersonDetail:
    person = Person(name=body.name.strip(), role=body.role, note=body.note)
    db.add(person)
    db.flush()
    audit(db, p.user, "person_create", "person", person.id, body.model_dump(mode="json"))
    db.commit()
    repo.bump_version(get_redis())
    return _detail(db, person)


class StaffSuggestion(PersonOut):
    seat_seconds: float
    seat_days: int


@router.get("/staff-suggestions", response_model=list[StaffSuggestion])
def staff_suggestions(_: CurrentUser, db: Db) -> list[StaffSuggestion]:
    """Kassir joyida oxirgi kunlarda uzoq turgan mehmonlar (`app/logic/staffhint.py`)."""
    from app.logic.staffhint import MIN_SECONDS, totals

    tot = {pid: r for pid, r in totals(get_redis()).items() if r["seconds"] >= MIN_SECONDS}
    if not tot:
        return []
    rows = db.scalars(select(Person).where(
        Person.id.in_(tot), Person.role == PersonRole.guest, Person.is_deleted.is_(False),
        Person.merged_into_id.is_(None))).all()  # fmt: skip
    photos = best_photos(db, [p.id for p in rows])
    out = [StaffSuggestion(**_out(db, p, None, photos).model_dump(),
                           seat_seconds=round(tot[p.id]["seconds"]),
                           seat_days=tot[p.id]["days"]) for p in rows]  # fmt: skip
    return sorted(out, key=lambda s: -s.seat_seconds)


@router.get("/{pid}", response_model=PersonDetail)
def get_person(pid: int, _: CurrentUser, db: Db) -> PersonDetail:
    return _detail(db, _get(db, pid))


@router.patch("/{pid}", response_model=PersonDetail)
def update_person(pid: int, body: PersonPatch, p: AdminUser, db: Db) -> PersonDetail:
    person = _get(db, pid)
    changes = body.model_dump(exclude_none=True, mode="json")
    if body.name is not None:
        person.name = body.name.strip()
    if body.role is not None:
        person.role = body.role
    if body.note is not None:
        person.note = body.note
    if body.face_threshold is not None:
        person.face_threshold = body.face_threshold
    if body.clear_threshold:
        person.face_threshold = None
    audit(db, p.user, "person_update", "person", pid, changes)
    db.commit()
    repo.bump_version(get_redis())
    return _detail(db, person)


class MergeIn(BaseModel):
    source_ids: list[int] = Field(min_length=1, max_length=50)


@router.post("/{pid}/merge", response_model=PersonDetail)
def merge_persons(pid: int, body: MergeIn, p: AdminUser, db: Db) -> PersonDetail:
    """Dublikatlarni shu shaxsga birlashtiradi: yuzlar, sessiyalar, bog'lanishlar va hodisalar
    ko'chadi; manba shaxs `merged_into_id` bilan belgilanadi (tarix uchun o'chirilmaydi)."""
    target = _get(db, pid)
    if target.merged_into_id:
        raise HTTPException(409, "Bu shaxs boshqasiga birlashtirilgan")
    sources = []
    for sid in dict.fromkeys(body.source_ids):
        if sid == pid:
            raise HTTPException(422, "Shaxsni o'zi bilan birlashtirib bo'lmaydi")
        src = _get(db, sid)
        if src.merged_into_id:
            raise HTTPException(409, f"{src.name} allaqachon birlashtirilgan")
        sources.append(src)
    ids = [s.id for s in sources]
    moved = {}
    for model, col in ((FaceEmbedding, FaceEmbedding.person_id),
                       (PersonSession, PersonSession.person_id),
                       (SessionLink, SessionLink.person_id), (Event, Event.person_id)):  # fmt: skip
        r = db.execute(update(model).where(col.in_(ids)).values(person_id=target.id))
        moved[model.__tablename__] = r.rowcount
    db.execute(update(Person).where(Person.merged_into_id.in_(ids))
               .values(merged_into_id=target.id))  # fmt: skip
    for s in sources:
        s.merged_into_id = target.id
        if s.first_seen_at and (not target.first_seen_at or s.first_seen_at < target.first_seen_at):
            target.first_seen_at = s.first_seen_at
        if s.last_seen_at and (not target.last_seen_at or s.last_seen_at > target.last_seen_at):
            target.last_seen_at = s.last_seen_at
        if target.role is PersonRole.guest and s.role is not PersonRole.guest:
            target.role = s.role
    audit(db, p.user, "person_merge", "person", pid,
          {"sources": [{"id": s.id, "name": s.name} for s in sources], "moved": moved})  # fmt: skip
    db.commit()
    repo.bump_version(get_redis())
    return _detail(db, target)


@router.delete("/{pid}", status_code=204)
def delete_person(pid: int, p: AdminUser, db: Db) -> None:
    """Shaxsni o'chiradi: yuz vektorlari va rasmlari butunlay o'chiriladi (endi tanilmaydi),
    sessiya va hodisalar tarix uchun qoladi, shaxs `is_deleted` bilan belgilanadi."""
    person = _get(db, pid)
    faces = db.scalars(select(FaceEmbedding).where(FaceEmbedding.person_id == pid)).all()
    for f in faces:
        repo.delete_face_file(f)
        db.delete(f)
    person.is_deleted = True
    audit(db, p.user, "person_delete", "person", pid, {"name": person.name, "faces": len(faces)})
    db.commit()
    repo.bump_version(get_redis())


# --- Yuzlar -------------------------------------------------------------------


class FaceAddResult(BaseModel):
    filename: str
    ok: bool
    error: str | None = None
    face: FaceOut | None = None


def _engine():
    from app.vision.face import get_engine

    try:
        return get_engine()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e


def _enroll_image(
    db: Db, person: Person, img: np.ndarray | None, pose: str | None, source: str,
    camera_id: str | None = None, max_side: int = 1280,
) -> FaceEmbedding:  # fmt: skip
    if img is None:
        raise ValueError("Rasm o'qilmadi")
    obs = _engine().from_image(img, max_side=max_side)
    if obs is None:
        raise ValueError("Yuz topilmadi")
    if obs.quality < MIN_UPLOAD_QUALITY:
        raise ValueError(
            f"Yuz sifati past ({obs.quality:.2f}): kattaroq, aniqroq va yorug'roq rasm kerak"
        )
    return repo.add_face(
        db, person.id, obs.vector, quality=obs.quality, pose=pose or obs.pose,
        image=obs.aligned, camera_id=camera_id, source=source,
    )  # fmt: skip


def _check_pose(pose: str | None) -> str | None:
    if pose and pose not in POSES:
        raise HTTPException(422, f"Rakurs quyidagilardan biri bo'lishi kerak: {', '.join(POSES)}")
    return pose or None


@router.post("/{pid}/faces", response_model=list[FaceAddResult])
async def upload_faces(
    pid: int,
    p: AdminUser,
    db: Db,
    files: Annotated[list[UploadFile], File()],
    pose: Annotated[str | None, Form()] = None,
) -> list[FaceAddResult]:
    person = _get(db, pid)
    pose = _check_pose(pose)
    out = []
    for uf in files[:20]:
        data = await uf.read(MAX_UPLOAD + 1)
        name = uf.filename or "rasm"
        if len(data) > MAX_UPLOAD:
            out.append(FaceAddResult(filename=name, ok=False, error="Fayl 15 MB dan katta"))
            continue
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        try:
            f = _enroll_image(db, person, img, pose, "upload")
            out.append(FaceAddResult(filename=name, ok=True, face=_face_out(f)))
        except ValueError as e:
            out.append(FaceAddResult(filename=name, ok=False, error=str(e)))
    added = [r.face.id for r in out if r.face]
    if added:
        audit(db, p.user, "face_upload", "person", pid, {"faces": added, "pose": pose})
    db.commit()
    if added:
        repo.bump_version(get_redis())
    return out


class CaptureIn(BaseModel):
    camera_id: str
    pose: str | None = None


@router.post("/{pid}/faces/capture", response_model=FaceAddResult)
def capture_face(pid: int, body: CaptureIn, p: AdminUser, db: Db) -> FaceAddResult:
    """Kameradan to'liq o'lchamli kadr olib, undagi eng katta yuzni qo'shadi.
    Xodim kameraga yaqin turib, boshini burib turadi (old, chap, o'ng, yuqoridan)."""
    person = _get(db, pid)
    pose = _check_pose(body.pose)
    cam = db.get(Camera, body.camera_id)
    if cam is None:
        raise HTTPException(404, "Kamera topilmadi")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "frame.jpg"
        try:
            grab_snapshot(source_config(cam, get_settings()), path, width=4096)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"Kadr olinmadi: {e}") from e
        img = cv2.imread(str(path))
    try:
        f = _enroll_image(db, person, img, pose, "upload", cam.id, max_side=4096)
    except ValueError as e:
        return FaceAddResult(filename=cam.id, ok=False, error=str(e))
    audit(db, p.user, "face_capture", "person", pid, {"face": f.id, "camera": cam.id})
    db.commit()
    repo.bump_version(get_redis())
    return FaceAddResult(filename=cam.id, ok=True, face=_face_out(f))


def _get_face(db: Db, pid: int, fid: int) -> FaceEmbedding:
    f = db.get(FaceEmbedding, fid)
    if f is None or f.person_id != pid:
        raise HTTPException(404, "Yuz topilmadi")
    return f


@router.get("/{pid}/faces/{fid}/image", response_class=FileResponse)
def face_image(pid: int, fid: int, _: CurrentUser, db: Db) -> FileResponse:
    f = _get_face(db, pid, fid)
    if not f.image_path or not Path(f.image_path).is_file():
        raise HTTPException(404, "Rasm yo'q")
    root = repo.faces_dir().resolve()
    path = Path(f.image_path).resolve()
    if root not in path.parents:
        raise HTTPException(404, "Rasm yo'q")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private"})


@router.delete("/{pid}/faces/{fid}", status_code=204)
def delete_face(pid: int, fid: int, p: AdminUser, db: Db) -> None:
    f = _get_face(db, pid, fid)
    repo.delete_face_file(f)
    db.delete(f)
    audit(db, p.user, "face_delete", "person", pid, {"face": fid})
    db.commit()
    repo.bump_version(get_redis())
