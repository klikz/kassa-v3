"""Saqlash muddati: video segmentlar, kliplar, kiyim namunalari, treklar, mehmon yuzlari.

`recorder` jarayoni 10 daqiqada bir chaqiradi (fayllar bilan birga bazani ham tozalaydi).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.storage.models import AppearanceSample, FaceEmbedding, Person, PersonRole, Track
from app.storage.videosamples import purge_videos

SETTINGS_KEY = "retention"


class RetentionSettings(BaseModel):
    segments_days: float = Field(default=7, ge=1, le=365)  # sessiyalar videosi
    clips_days: float = Field(default=90, ge=1, le=3650)  # hodisa kliplari
    video_days: float = Field(default=14, ge=1, le=3650)  # belgilanmagan baholash videolari
    samples_days: float = Field(default=30, ge=1, le=3650)  # kiyim namunalari (rasm)
    tracks_days: float = Field(default=30, ge=1, le=3650)
    guest_faces_days: float = Field(default=180, ge=7, le=3650)  # ko'rinmagan mehmon yuzlari
    min_free_ratio: float = Field(default=0.10, ge=0.01, le=0.5)
    max_recordings_gb: float = Field(default=300, ge=10, le=100000)  # sessiyalar videosi hajmi
    # xonada odam bo'lgan vaqtdan oldin va keyin saqlanadigan qism (soniya)
    session_margin_s: float = Field(default=15, ge=0, le=600)


def _unlink(path: str | None) -> None:
    if path:
        Path(path).unlink(missing_ok=True)


def purge_db(db: Session, cfg: RetentionSettings, now: datetime | None = None) -> dict[str, int]:
    now = now or datetime.now(UTC)
    out = {}
    lim = now - timedelta(days=cfg.samples_days)
    old = db.scalars(select(AppearanceSample).where(AppearanceSample.captured_at < lim)).all()
    for s in old:
        _unlink(s.image_path)
        db.delete(s)
    out["samples"] = len(old)
    r = db.execute(delete(Track).where(Track.ended_at < now - timedelta(days=cfg.tracks_days)))
    out["tracks"] = r.rowcount or 0
    # uzoq vaqt ko'rinmagan mehmonlarning yuz vektorlari (shaxsiy ma'lumot): sessiyalar qoladi.
    # Qo'lda yuklangan rasmlar o'chirilmaydi.
    lim = now - timedelta(days=cfg.guest_faces_days)
    guests = select(Person.id).where(Person.role == PersonRole.guest, Person.last_seen_at < lim)
    faces = db.scalars(select(FaceEmbedding).where(
        FaceEmbedding.person_id.in_(guests), FaceEmbedding.source != "upload")).all()
    for f in faces:
        _unlink(f.image_path)
        db.delete(f)
    out["guest_faces"] = len(faces)
    out["videos"] = purge_videos(db, cfg.video_days, now)
    db.commit()
    return out
