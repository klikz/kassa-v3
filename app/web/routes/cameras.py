"""Kameralar va zonalar (admin)."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.capture.cameras import (
    credentials,
    grab_snapshot,
    snapshot_fresh,
    snapshot_path,
    source_config,
)
from app.capture.source import SourceKind, redact_url
from app.config import get_settings
from app.storage.audit import audit
from app.storage.models import Camera, CameraRole, Zone, ZoneKind
from app.web.deps import AdminUser, CurrentUser, Db
from app.web.security import PREFIX, get_redis

router = APIRouter(prefix="/api/cameras", tags=["cameras"])

CAMERA_ID_RE = r"^[a-z0-9][a-z0-9-]{1,63}$"
ZONE_PURPOSES = (
    "door",  # eshik zonasi
    "entry_line",  # kirish/chiqish chizig'i
    "desk",  # stol yuzasi
    "cashier_side",  # kassir tomoni
    "customer_side",  # mijoz tomoni
    "cashier_seat",  # kassir joyi
    "waiting",  # kutish joyi: odam tanilishi mumkin, sessiya va stol hodisalari yo'q
    "ignore",  # tahlil qilinmaydigan joy (televizor, oyna aksi)
    "custom",
)


class CameraBase(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    role: CameraRole
    till: int | None = Field(default=None, ge=1, le=99)
    source_kind: SourceKind = SourceKind.rtsp
    host: str | None = Field(default=None, max_length=255)
    channel: int = Field(default=1, ge=1, le=999)
    port: int = Field(default=554, ge=1, le=65535)
    rtsp_url: str | None = Field(default=None, max_length=512)
    rtsp_path_main: str | None = Field(default=None, max_length=255)
    rtsp_path_sub: str | None = Field(default=None, max_length=255)
    source_path: str | None = Field(default=None, max_length=512)
    enabled: bool = True
    record: bool = True
    description: str = ""

    @field_validator("rtsp_url")
    @classmethod
    def _no_password_in_url(cls, v: str | None) -> str | None:
        if v and "@" in v.split("://", 1)[-1].split("/", 1)[0]:
            raise ValueError("Manzilda login/parol bo'lmasin: ular .env da saqlanadi")
        return v or None

    @model_validator(mode="after")
    def _check_source(self) -> CameraBase:
        if self.source_kind is SourceKind.rtsp and not (self.host or self.rtsp_url):
            raise ValueError("RTSP kamera uchun IP yoki to'liq RTSP manzil kerak")
        if self.source_kind is not SourceKind.rtsp and not self.source_path:
            raise ValueError("Fayl yoki veb-kamera yo'li kerak")
        if self.role is not CameraRole.general and self.till is None:
            raise ValueError("Kassa kamerasi uchun kassa raqami kerak")
        return self


class CameraCreate(CameraBase):
    id: str = Field(pattern=CAMERA_ID_RE)


class CameraOut(CameraBase):
    id: str
    created_at: datetime
    info: dict[str, Any] | None = None
    stream_url: str | None = None  # parolsiz
    credentials_source: str = ""
    status: dict[str, Any] | None = None

    model_config = {"from_attributes": True}


def _status(camera_id: str) -> dict[str, Any] | None:
    raw = get_redis().get(f"{PREFIX}cam_status:{camera_id}")
    return json.loads(raw) if raw else None


def _set_status(camera_id: str, **data: Any) -> None:
    cur = _status(camera_id) or {}
    cur.update(data)
    get_redis().set(f"{PREFIX}cam_status:{camera_id}", json.dumps(cur))


def _out(cam: Camera) -> CameraOut:
    s = get_settings()
    out = CameraOut.model_validate(cam)
    try:
        out.stream_url = redact_url(source_config(cam, s).uri)
    except ValueError:
        out.stream_url = None
    out.credentials_source = credentials(cam, s)[2] if cam.source_kind == "rtsp" else ""
    out.status = _status(cam.id)
    return out


def _get(db: Session, camera_id: str) -> Camera:
    cam = db.get(Camera, camera_id)
    if cam is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Kamera topilmadi")
    return cam


@router.get("", response_model=list[CameraOut])
def list_cameras(_: CurrentUser, db: Db) -> list[CameraOut]:
    cams = db.scalars(select(Camera).order_by(Camera.till.nulls_first(), Camera.id))
    return [_out(c) for c in cams]


@router.get("/{camera_id}", response_model=CameraOut)
def get_camera(camera_id: str, _: CurrentUser, db: Db) -> CameraOut:
    return _out(_get(db, camera_id))


@router.post("", response_model=CameraOut, status_code=201)
def create_camera(body: CameraCreate, p: AdminUser, db: Db) -> CameraOut:
    if db.get(Camera, body.id):
        raise HTTPException(status.HTTP_409_CONFLICT, "Bu ID band")
    cam = Camera(**body.model_dump(mode="python"))
    db.add(cam)
    audit(db, p.user, "camera_create", "camera", cam.id, body.model_dump(mode="json"))
    db.commit()
    return _out(cam)


@router.put("/{camera_id}", response_model=CameraOut)
def update_camera(camera_id: str, body: CameraBase, p: AdminUser, db: Db) -> CameraOut:
    cam = _get(db, camera_id)
    changes = {}
    for k, v in body.model_dump(mode="python").items():
        if getattr(cam, k) != v:
            changes[k] = v
            setattr(cam, k, v)
    if changes:
        audit(db, p.user, "camera_update", "camera", cam.id, _jsonable(changes))
        db.commit()
    return _out(cam)


@router.delete("/{camera_id}", status_code=204)
def delete_camera(camera_id: str, p: AdminUser, db: Db) -> None:
    cam = _get(db, camera_id)
    db.delete(cam)
    audit(db, p.user, "camera_delete", "camera", camera_id)
    db.commit()


@router.get("/{camera_id}/snapshot", response_class=FileResponse)
def snapshot(
    camera_id: str,
    _: CurrentUser,
    db: Db,
    refresh: Annotated[bool, Query()] = False,
) -> FileResponse:
    """Oxirgi kadr (JPEG, eni <=1280). 30 s ichida qayta olinmaydi, `refresh=1` dan tashqari."""
    cam = _get(db, camera_id)
    s = get_settings()
    path = snapshot_path(s.data_dir, cam.id)
    if refresh or not snapshot_fresh(path, 30):
        try:
            grab_snapshot(source_config(cam, s), path)
            _set_status(cam.id, snapshot_ok=True, snapshot_at=time.time(), error=None)
        except Exception as e:  # noqa: BLE001 - xato holatga yoziladi
            _set_status(cam.id, snapshot_ok=False, snapshot_at=time.time(), error=str(e)[-300:])
            if not path.exists():
                raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Kadr olinmadi: {e}") from e
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/{camera_id}/probe", response_model=CameraOut)
def probe(camera_id: str, p: AdminUser, db: Db) -> CameraOut:
    """Kamera ma'lumotini qayta o'qiydi (ISAPI + ffprobe), rejaga nisbatan farqlar bilan.
    Kamera sozlamasini o'zgartirmaydi."""
    from app.capture.isapi import probe_camera

    cam = _get(db, camera_id)
    if cam.source_kind != "rtsp" or not cam.host:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Faqat IP kamera uchun")
    cam.info = probe_camera(cam, get_settings())
    audit(db, p.user, "camera_probe", "camera", camera_id,
          {"findings": len(cam.info.get("findings", []))})  # fmt: skip
    db.commit()
    return _out(cam)


# --- Zonalar ----------------------------------------------------------------


class ZoneIn(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    purpose: Literal[ZONE_PURPOSES]  # type: ignore[valid-type]
    kind: ZoneKind
    points: list[tuple[float, float]]

    @model_validator(mode="after")
    def _check_points(self) -> ZoneIn:
        n = len(self.points)
        if self.kind is ZoneKind.line and n != 2:
            raise ValueError("Chiziq 2 nuqtadan iborat bo'ladi")
        if self.kind is ZoneKind.polygon and n < 3:
            raise ValueError("Zona kamida 3 nuqtadan iborat bo'ladi")
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in self.points):
            raise ValueError("Nuqtalar kadrga nisbiy (0..1) bo'lishi kerak")
        return self


class ZoneOut(BaseModel):
    id: int
    camera_id: str
    name: str
    purpose: str
    kind: ZoneKind
    points: list[list[float]]
    auto: bool

    model_config = {"from_attributes": True}


@router.get("/{camera_id}/zones", response_model=list[ZoneOut])
def list_zones(camera_id: str, _: CurrentUser, db: Db) -> list[Zone]:
    _get(db, camera_id)
    return list(db.scalars(select(Zone).where(Zone.camera_id == camera_id).order_by(Zone.id)))


@router.put("/{camera_id}/zones", response_model=list[ZoneOut])
def replace_zones(camera_id: str, body: list[ZoneIn], p: AdminUser, db: Db) -> list[Zone]:
    """Kameraning qo'lda chizilgan zonalarini to'liq almashtiradi (avtomatiklari qoladi)."""
    _get(db, camera_id)
    old = db.scalars(select(Zone).where(Zone.camera_id == camera_id, Zone.auto.is_(False))).all()
    for z in old:
        db.delete(z)
    for z in body:
        db.add(
            Zone(
                camera_id=camera_id,
                name=z.name,
                purpose=z.purpose,
                kind=z.kind,
                points=[list(pt) for pt in z.points],
            )
        )
    audit(db, p.user, "zones_update", "camera", camera_id, {"count": len(body)})
    db.commit()
    return list_zones(camera_id, p, db)


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.value if hasattr(v, "value") else v) for k, v in d.items()}
