"""Xona chizmasi (versiyali), qamrov va kalibrovka."""

from __future__ import annotations

import contextlib
from datetime import datetime
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.logic import autozones, calibration
from app.logic.floorplan import FloorplanData, coverage, default_plan
from app.storage.audit import audit
from app.storage.models import Calibration, Camera, Floorplan, Plane, Zone
from app.web.deps import AdminUser, CurrentUser, Db

router = APIRouter(prefix="/api", tags=["floorplan"])

MAX_CALIBRATION_ERROR_M = 0.15


class FloorplanOut(BaseModel):
    id: int | None
    version: int
    is_active: bool
    data: FloorplanData
    comment: str = ""
    created_at: datetime | None = None


class FloorplanIn(BaseModel):
    data: FloorplanData
    comment: str = Field(default="", max_length=500)
    # tahrir qaysi versiyadan boshlangan: faol versiya boshqa bo'lsa saqlanmaydi (eski oynadan
    # saqlash yangi kalibrovkani ustidan yozib yubormasin). None - tekshirilmaydi (eski mijozlar)
    base_version: int | None = None


def active_floorplan(db: Session) -> Floorplan | None:
    return db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True)))


def _out(fp: Floorplan) -> FloorplanOut:
    return FloorplanOut(
        id=fp.id,
        version=fp.version,
        is_active=fp.is_active,
        data=FloorplanData.model_validate(fp.data),
        comment=fp.comment,
        created_at=fp.created_at,
    )


@router.get("/floorplan", response_model=FloorplanOut)
def get_floorplan(_: CurrentUser, db: Db) -> FloorplanOut:
    fp = active_floorplan(db)
    if fp is None:
        return FloorplanOut(id=None, version=0, is_active=False, data=default_plan())
    return _out(fp)


@router.get("/floorplan/versions", response_model=list[FloorplanOut])
def list_versions(_: CurrentUser, db: Db) -> list[FloorplanOut]:
    return [_out(f) for f in db.scalars(select(Floorplan).order_by(Floorplan.version.desc()))]


@router.post("/floorplan", response_model=FloorplanOut, status_code=201)
def save_floorplan(body: FloorplanIn, p: AdminUser, db: Db) -> FloorplanOut:
    """Yangi versiya. Eski hodisalar eski versiyaga bog'liq qoladi; kalibrovkalar ko'chiriladi
    (pol koordinatalari metrda, stol surilishi ularni buzmaydi)."""
    prev = active_floorplan(db)
    if body.base_version is not None and body.base_version != (prev.version if prev else 0):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Chizma boshqa joyda o'zgargan (hozir {prev.version if prev else 0}-versiya, "
            f"tahrir {body.base_version}-versiyadan). Sahifani yangilab qayta kiriting.",
        )
    version = (db.scalar(select(func.max(Floorplan.version))) or 0) + 1
    if prev:
        prev.is_active = False
        db.flush()
    fp = Floorplan(
        version=version,
        is_active=True,
        data=body.data.model_dump(mode="json"),
        comment=body.comment,
        by_user_id=p.user.id,
    )
    db.add(fp)
    db.flush()
    if prev:
        for c in db.scalars(select(Calibration).where(Calibration.floorplan_id == prev.id)):
            db.add(
                Calibration(
                    camera_id=c.camera_id,
                    floorplan_id=fp.id,
                    plane=c.plane,
                    plane_height_m=c.plane_height_m,
                    image_points=c.image_points,
                    plan_points=c.plan_points,
                    homography=c.homography,
                    error_m=c.error_m,
                    image_size=c.image_size,
                    reference_image_path=c.reference_image_path,
                )
            )
        db.flush()
    regenerate_auto_zones(db, fp)
    audit(db, p.user, "floorplan_save", "floorplan", fp.id, {"version": version})
    db.commit()
    return _out(fp)


@router.get("/floorplan/coverage")
def get_coverage(_: CurrentUser, db: Db) -> dict[str, Any]:
    fp = active_floorplan(db)
    return coverage(FloorplanData.model_validate(fp.data) if fp else default_plan())


@router.post("/floorplan/coverage")
def preview_coverage(body: FloorplanData, _: AdminUser) -> dict[str, Any]:
    """Saqlamasdan, tahrirlanayotgan chizma uchun qamrov."""
    return coverage(body)


# --- Kalibrovka ---------------------------------------------------------------


class CalibrationIn(BaseModel):
    image_points: list[tuple[float, float]] = Field(min_length=4, max_length=50)  # kadrga nisbiy
    plan_points: list[tuple[float, float]] = Field(min_length=4, max_length=50)  # metr
    check_image_points: list[tuple[float, float]] = Field(default=[], max_length=50)
    check_plan_points: list[tuple[float, float]] = Field(default=[], max_length=50)
    plane_height_m: float = Field(default=0.0, ge=0, le=3)
    image_size: tuple[int, int] | None = None


class CalibrationOut(BaseModel):
    camera_id: str
    plane: Plane
    plane_height_m: float
    image_points: list[list[float]]
    plan_points: list[list[float]]
    homography: list[list[float]]
    error_m: float
    max_error_m: float | None = None
    per_point_m: list[float] | None = None
    method: str | None = None
    ok: bool
    # 4 nuqtada homografiya har doim aniq mos tushadi: xato baholanmaydi (kamida 5 nuqta kerak)
    error_known: bool = True
    floorplan_id: int | None = None


def _compute(body: CalibrationIn) -> calibration.HomographyResult:
    if len(body.image_points) != len(body.plan_points):
        raise HTTPException(422, "Kadr va chizma nuqtalari soni bir xil bo'lishi kerak")
    if len(body.check_image_points) != len(body.check_plan_points):
        raise HTTPException(422, "Tekshiruv nuqtalari soni mos emas")
    try:
        return calibration.compute(
            body.image_points,
            body.plan_points,
            body.check_image_points or None,
            body.check_plan_points or None,
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def _known(c: Calibration, res: calibration.HomographyResult | None) -> bool:
    if res is not None:
        return res.method != "fit"
    return len(c.image_points) >= 5


def _cal_out(c: Calibration, res: calibration.HomographyResult | None = None) -> CalibrationOut:
    return CalibrationOut(
        camera_id=c.camera_id,
        plane=c.plane,
        plane_height_m=c.plane_height_m,
        image_points=c.image_points,
        plan_points=c.plan_points,
        homography=c.homography,
        error_m=c.error_m,
        max_error_m=res.max_error_m if res else None,
        per_point_m=res.per_point_m if res else None,
        method=res.method if res else None,
        ok=_known(c, res) and c.error_m <= MAX_CALIBRATION_ERROR_M,
        error_known=_known(c, res),
        floorplan_id=c.floorplan_id,
    )


@router.get("/calibrations", response_model=list[CalibrationOut])
def list_calibrations(_: CurrentUser, db: Db) -> list[CalibrationOut]:
    fp = active_floorplan(db)
    if fp is None:
        return []
    rows = db.scalars(select(Calibration).where(Calibration.floorplan_id == fp.id))
    return [_cal_out(c) for c in rows]


@router.post("/calibrations/preview", response_model=CalibrationOut)
def preview_calibration(body: CalibrationIn, _: AdminUser) -> CalibrationOut:
    res = _compute(body)
    return CalibrationOut(
        camera_id="",
        plane=Plane.floor,
        plane_height_m=body.plane_height_m,
        image_points=[list(p) for p in body.image_points],
        plan_points=[list(p) for p in body.plan_points],
        homography=res.H.tolist(),
        error_m=res.error_m,
        max_error_m=res.max_error_m,
        per_point_m=res.per_point_m,
        method=res.method,
        ok=res.method != "fit" and res.error_m <= MAX_CALIBRATION_ERROR_M,
        error_known=res.method != "fit",
    )


@router.put("/calibrations/{camera_id}/{plane}", response_model=CalibrationOut)
def save_calibration(
    camera_id: str, plane: Plane, body: CalibrationIn, p: AdminUser, db: Db
) -> CalibrationOut:
    cam = db.get(Camera, camera_id)
    if cam is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Kamera topilmadi")
    fp = active_floorplan(db)
    if fp is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Avval xona chizmasini saqlang")
    res = _compute(body)
    cal = db.scalar(
        select(Calibration).where(
            Calibration.floorplan_id == fp.id,
            Calibration.camera_id == camera_id,
            Calibration.plane == plane,
        )
    )
    if cal is None:
        cal = Calibration(camera_id=camera_id, floorplan_id=fp.id, plane=plane)
        db.add(cal)
    cal.plane_height_m = body.plane_height_m
    cal.image_points = [list(pt) for pt in body.image_points]
    cal.plan_points = [list(pt) for pt in body.plan_points]
    cal.homography = res.H.tolist()
    cal.error_m = res.error_m
    cal.image_size = list(body.image_size) if body.image_size else None
    db.flush()
    regenerate_auto_zones(db, fp, only_camera=camera_id)
    _reset_move_reference(camera_id)
    audit(
        db, p.user, "calibration_save", "camera", camera_id,
        {"plane": plane.value, "error_m": round(res.error_m, 4), "points": len(body.image_points)},
    )  # fmt: skip
    db.commit()
    return _cal_out(cal, res)


def _reset_move_reference(camera_id: str) -> None:
    """Kamera qayta kalibrlandi (ehtimol joyi o'zgargan): surilish tayanchi qaytadan olinsin."""
    from app.config import get_settings
    from app.vision.healthstage import request_reset

    with contextlib.suppress(OSError):
        request_reset(get_settings().data_dir, camera_id)


@router.delete("/calibrations/{camera_id}/{plane}", status_code=204)
def delete_calibration(camera_id: str, plane: Plane, p: AdminUser, db: Db) -> None:
    fp = active_floorplan(db)
    if fp is None:
        return
    for c in db.scalars(
        select(Calibration).where(
            Calibration.floorplan_id == fp.id,
            Calibration.camera_id == camera_id,
            Calibration.plane == plane,
        )
    ):
        db.delete(c)
    db.flush()
    regenerate_auto_zones(db, fp, only_camera=camera_id)
    audit(db, p.user, "calibration_delete", "camera", camera_id, {"plane": plane.value})
    db.commit()


def regenerate_auto_zones(db: Session, fp: Floorplan, only_camera: str | None = None) -> int:
    """Kalibrlangan kameralar uchun avtomatik zonalarni qayta hosil qiladi."""
    data = FloorplanData.model_validate(fp.data)
    q = select(Zone).where(Zone.auto.is_(True))
    if only_camera:
        q = q.where(Zone.camera_id == only_camera)
    for z in db.scalars(q):
        db.delete(z)
    cals: dict[str, dict[str, np.ndarray]] = {}
    for c in db.scalars(select(Calibration).where(Calibration.floorplan_id == fp.id)):
        if only_camera and c.camera_id != only_camera:
            continue
        cals.setdefault(c.camera_id, {})[c.plane.value] = np.array(c.homography)
    n = 0
    for camera_id, hs in cals.items():
        cam = db.get(Camera, camera_id)
        if cam is None:
            continue
        for z in autozones.build(data, hs, cam.till):
            db.add(Zone(camera_id=camera_id, auto=True, floorplan_id=fp.id, **z))
            n += 1
    db.flush()
    return n
