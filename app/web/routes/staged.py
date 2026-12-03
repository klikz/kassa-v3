"""Sahnalashtirilgan yozuvlar (T3.6): ssenariyni boshlash/tugatish, kliplarni kesish."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from loguru import logger
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.capture.ffbin import ffmpeg_bin, nvenc_available
from app.config import get_settings
from app.logic.scenarios import BY_ID, SCENARIOS
from app.storage.audit import audit
from app.storage.db import SessionLocal
from app.storage.models import Camera, StagedTake
from app.web.deps import AdminUser, CurrentUser, Db

router = APIRouter(prefix="/api/staged", tags=["staged"])
PAD_S = 1.0  # klip boshi va oxiriga zaxira
# to'xtatilgandan keyin kutish: oxiridagi zaxira va segment diskka yozilib ulgurishi uchun
EXPORT_DELAY_S = PAD_S + 3.0
PREVIEW_WIDTH = 1280


class ScenarioOut(BaseModel):
    id: str
    name: str
    group: str
    label: str
    hint: str
    target: int
    done: int


class TakeOut(BaseModel):
    id: int
    scenario: str
    started_at: datetime
    ended_at: datetime | None
    duration_s: float | None
    note: str
    valid: bool
    clips: dict[str, str] | None


def _take_out(t: StagedTake) -> TakeOut:
    dur = (t.ended_at - t.started_at).total_seconds() if t.ended_at else None
    clips = {cam: Path(p).name for cam, p in (t.clips or {}).items()}
    return TakeOut(id=t.id, scenario=t.scenario, started_at=t.started_at, ended_at=t.ended_at,
                   duration_s=dur, note=t.note, valid=t.valid, clips=clips or None)  # fmt: skip


@router.get("/scenarios", response_model=list[ScenarioOut])
def scenarios(_: CurrentUser, db: Db) -> list[ScenarioOut]:
    counts = dict(db.execute(
        select(StagedTake.scenario, func.count()).where(
            StagedTake.valid.is_(True), StagedTake.ended_at.is_not(None))
        .group_by(StagedTake.scenario)).all())  # fmt: skip
    return [ScenarioOut(**s.__dict__, done=counts.get(s.id, 0)) for s in SCENARIOS]


@router.get("/takes", response_model=list[TakeOut])
def takes(_: CurrentUser, db: Db, scenario: str = "", limit: int = 50) -> list[TakeOut]:
    q = select(StagedTake).order_by(StagedTake.id.desc()).limit(min(limit, 500))
    if scenario:
        q = q.where(StagedTake.scenario == scenario)
    return [_take_out(t) for t in db.scalars(q)]


class StartIn(BaseModel):
    scenario: str
    note: str = Field(default="", max_length=500)


@router.post("/start", response_model=TakeOut, status_code=201)
def start(body: StartIn, p: AdminUser, db: Db) -> TakeOut:
    if body.scenario not in BY_ID:
        raise HTTPException(422, "Noma'lum ssenariy")
    running = db.scalar(select(StagedTake).where(StagedTake.ended_at.is_(None)))
    if running is not None:
        raise HTTPException(409, f"Avvalgi yozuv tugatilmagan (#{running.id})")
    t = StagedTake(scenario=body.scenario, started_at=datetime.now(UTC), note=body.note,
                   by_user_id=p.user.id)  # fmt: skip
    db.add(t)
    db.flush()
    audit(db, p.user, "staged_start", "staged_take", t.id, {"scenario": body.scenario})
    db.commit()
    return _take_out(t)


def _get(db: Db, tid: int) -> StagedTake:
    t = db.get(StagedTake, tid)
    if t is None:
        raise HTTPException(404, "Yozuv topilmadi")
    return t


@router.post("/{tid}/stop", response_model=TakeOut)
def stop(tid: int, p: AdminUser, db: Db, tasks: BackgroundTasks) -> TakeOut:
    t = _get(db, tid)
    if t.ended_at is None:
        t.ended_at = datetime.now(UTC)
        tasks.add_task(_export_later, tid)
    audit(db, p.user, "staged_stop", "staged_take", tid,
          {"duration_s": round((t.ended_at - t.started_at).total_seconds(), 1)})  # fmt: skip
    db.commit()
    return _take_out(t)


class TakePatch(BaseModel):
    valid: bool | None = None
    note: str | None = Field(default=None, max_length=500)


@router.patch("/{tid}", response_model=TakeOut)
def patch(tid: int, body: TakePatch, p: AdminUser, db: Db) -> TakeOut:
    """Xato olingan yozuvni yaroqsiz deb belgilash: sanoqqa kirmaydi, kliplari diskdan o'chadi
    (yozuv qatori qoladi; xom segmentlar ham keyingi tozalashda saqlanmaydi)."""
    t = _get(db, tid)
    if body.valid is not None:
        t.valid = body.valid
        if not body.valid:
            delete_clips(t)
    if body.note is not None:
        t.note = body.note
    audit(db, p.user, "staged_update", "staged_take", tid, body.model_dump(exclude_none=True))
    db.commit()
    return _take_out(t)


def delete_clips(t: StagedTake) -> None:
    """Yozuv kliplarini va ko'rish nusxalarini o'chiradi, `clips` ni tozalaydi."""
    root = (get_settings().data_dir / "staged").resolve()
    for path in (t.clips or {}).values():
        src = Path(path)
        if root not in src.resolve().parents:
            continue
        src.unlink(missing_ok=True)
        src.with_name(src.stem + ".preview.mp4").unlink(missing_ok=True)
    t.clips = None


def export_take(db, t: StagedTake) -> dict[str, str]:
    """Har kamera yozuvidan klip kesadi: data/staged/<ssenariy>/<id>_<kamera>.mp4."""
    from app.capture.recorder import cut_clip

    if t.ended_at is None:
        raise ValueError("Yozuv hali tugamagan")
    if not t.valid:
        raise ValueError("Yozuv yaroqsiz deb belgilangan")
    s = get_settings()
    start = (t.started_at - timedelta(seconds=PAD_S)).astimezone().replace(tzinfo=None)
    end = (t.ended_at + timedelta(seconds=PAD_S)).astimezone().replace(tzinfo=None)
    clips, errors = {}, {}
    for cam in db.scalars(select(Camera).where(Camera.record.is_(True))):
        out = s.data_dir / "staged" / t.scenario / f"{t.id}_{cam.id}.mp4"
        try:
            clips[cam.id] = str(cut_clip(s.data_dir / "recordings" / cam.id, start, end, out))
        except Exception as e:  # noqa: BLE001
            errors[cam.id] = str(e)[:200]
    t.clips = clips or None
    return errors


def _export_later(tid: int) -> None:
    """To'xtatilgan yozuv kliplarini o'zi kesadi (xato bo'lsa panelda qayta kesish mumkin)."""
    time.sleep(EXPORT_DELAY_S)
    try:
        with SessionLocal() as db:
            t = db.get(StagedTake, tid)
            if t is None:
                return
            errors = export_take(db, t)
            db.commit()
        if errors:
            logger.warning("Yozuv #{}: klip kesilmadi: {}", tid, errors)
    except Exception as e:  # noqa: BLE001
        logger.error("Yozuv #{}: klip kesishda xato: {}", tid, e)


@router.post("/{tid}/export")
def export(tid: int, p: AdminUser, db: Db) -> dict:
    t = _get(db, tid)
    try:
        errors = export_take(db, t)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    audit(db, p.user, "staged_export", "staged_take", tid, {"cameras": list(t.clips or {})})
    db.commit()
    return {"take": _take_out(t), "errors": errors}


def _clip_path(db: Db, tid: int, camera_id: str) -> Path:
    t = _get(db, tid)
    path = (t.clips or {}).get(camera_id)
    root = (get_settings().data_dir / "staged").resolve()
    if not path or root not in Path(path).resolve().parents or not Path(path).is_file():
        raise HTTPException(404, "Klip yo'q")
    return Path(path)


def make_preview(src: Path) -> Path:
    """Brauzerda ko'rish uchun H.264 nusxa (kamera klipi HEVC, o'qitish uchun o'zgarmaydi)."""
    out = src.with_name(src.stem + ".preview.mp4")
    if out.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    fd, name = tempfile.mkstemp(suffix=".part.mp4", dir=src.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        for gpu in (True, False) if nvenc_available() else (False,):
            # GPU: dekodlash, kichraytirish va kodlash (CPU'da libx264 ko'p yadroni band qiladi)
            decode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if gpu else []
            picture = (f"scale_cuda=w='min({PREVIEW_WIDTH},iw)':h=-2:format=nv12" if gpu
                       else f"scale='min({PREVIEW_WIDTH},iw)':-2")  # fmt: skip
            video = (["-c:v", "h264_nvenc", "-cq", "26"] if gpu
                     else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                           "-pix_fmt", "yuv420p"])  # fmt: skip
            cmd = [
                ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *decode,
                "-i", str(src), "-vf", picture, *video, "-an", "-movflags", "+faststart",
                str(tmp),
            ]  # fmt: skip
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode == 0 and tmp.stat().st_size:
                break
        else:
            raise RuntimeError(r.stderr.strip()[-300:] or "ko'rinish tayyorlanmadi")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


@router.get("/{tid}/clip/{camera_id}", response_class=FileResponse)
def clip(tid: int, camera_id: str, _: CurrentUser, db: Db) -> FileResponse:
    path = _clip_path(db, tid, camera_id)
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@router.get("/{tid}/clip/{camera_id}/preview", response_class=FileResponse)
def clip_preview(tid: int, camera_id: str, _: CurrentUser, db: Db) -> FileResponse:
    src = _clip_path(db, tid, camera_id)
    db.close()  # qayta kodlash paytida baza ulanishi band turmasin
    try:
        out = make_preview(src)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        logger.error("Yozuv #{} {}: {}", tid, camera_id, e)
        raise HTTPException(500, "Klipni ko'rishga tayyorlab bo'lmadi") from e
    return FileResponse(out, media_type="video/mp4")
