"""Yuz vektorlari va shaxslar: bazaga yozish, galereyani yuklash, ro'yxatga olish holati."""

from __future__ import annotations

import contextlib
import uuid
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.logic.faces import SETTINGS_KEY, FaceSettings, Gallery
from app.storage.models import FaceEmbedding, Person, PersonRole
from app.storage.settings import get_setting
from app.vision.face2 import combine

MODEL_NAME = "sface-2021dec"
VERSION_KEY = "kassa3:faces_version"
# Xodimni ro'yxatga olish: kamida 5 ta yuz va shu rakurslar
REQUIRED_POSES = ("old", "chap", "o'ng", "yuqori")
MIN_ENROLL_FACES = 5


def load_face_settings(db: Session) -> FaceSettings:
    return get_setting(db, SETTINGS_KEY, FaceSettings)


def to_bytes(v: np.ndarray) -> bytes:
    return np.asarray(v, np.float32).reshape(-1).tobytes()


def from_bytes(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.float32)


def faces_dir() -> Path:
    return get_settings().data_dir / "faces"


def backfill_vector2(db: Session, model) -> int:
    """Ikkinchi vektori yo'q yuzlarga saqlangan 112x112 rasmdan hisoblaydi."""
    rows = db.scalars(
        select(FaceEmbedding).where(FaceEmbedding.vector2.is_(None),
                                    FaceEmbedding.image_path.is_not(None))
    ).all()  # fmt: skip
    done = 0
    for f in rows:
        img = cv2.imread(f.image_path) if Path(f.image_path).is_file() else None
        if img is None or img.shape[:2] != (112, 112):
            continue
        f.vector2 = to_bytes(model(img))
        done += 1
    return done


def load_gallery(db: Session, gallery: Gallery | None = None,
                 ensemble: bool = False) -> Gallery:  # fmt: skip
    """`ensemble`: ikkala model vektori birga (ikkinchi vektori yo'q yuzlar kirmaydi)."""
    g = gallery if gallery is not None else Gallery()
    persons = {
        p.id: (p.name, p.role.value, p.face_threshold)
        for p in db.scalars(
            select(Person).where(Person.is_deleted.is_(False), Person.merged_into_id.is_(None))
        )
    }
    rows = []
    for f in db.scalars(select(FaceEmbedding).where(FaceEmbedding.model == MODEL_NAME)):
        if not ensemble:
            rows.append((f.id, f.person_id, from_bytes(f.vector)))
        elif f.vector2 is not None:
            vec = combine(from_bytes(f.vector), from_bytes(f.vector2))
            rows.append((f.id, f.person_id, vec))
    g.set(rows, persons)
    return g


def save_face_image(person_id: int, image: np.ndarray) -> str:
    d = faces_dir() / str(person_id)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{uuid.uuid4().hex[:12]}.jpg"
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return str(path)


def add_face(
    db: Session,
    person_id: int,
    vector: np.ndarray,
    *,
    quality: float,
    pose: str,
    image: np.ndarray | None = None,
    camera_id: str | None = None,
    source: str = "auto",
    vector2: np.ndarray | None = None,
) -> FaceEmbedding:
    f = FaceEmbedding(
        person_id=person_id,
        model=MODEL_NAME,
        vector=to_bytes(vector),
        vector2=None if vector2 is None else to_bytes(vector2),
        quality=float(quality),
        pose=pose[:32],
        image_path=save_face_image(person_id, image) if image is not None else None,
        camera_id=camera_id,
        source=source,
    )
    db.add(f)
    db.flush()
    return f


def prune_auto_faces(db: Session, person_id: int, keep: int, min_group: int = 4) -> list[int]:
    """Avtomatik qo'shilgan vektorlar soni chegaradan oshsa o'chiradi: eng ko'p namunali
    (burchak, kamera) guruhining eng past sifatlisini. Shunda ish holatidagi (yon, past) yuzlar
    old tomondan olingan sifatli yuzlar ostida qolib o'chib ketmaydi; har guruhda `min_group`
    tagacha saqlanadi, undan keyin umumiy eng past sifatli o'chadi."""
    rows = list(db.scalars(
        select(FaceEmbedding)
        .where(FaceEmbedding.person_id == person_id, FaceEmbedding.source == "auto")
        .order_by(FaceEmbedding.quality.desc(), FaceEmbedding.id.desc())
    ).all())  # fmt: skip
    removed = []
    while len(rows) > keep:
        groups: dict[tuple, list[FaceEmbedding]] = {}
        for f in rows:
            groups.setdefault((f.pose, f.camera_id), []).append(f)
        big = max(groups.values(), key=len)
        f = big[-1] if len(big) > min_group else rows[-1]  # ro'yxat sifat bo'yicha kamayuvchi
        rows.remove(f)
        removed.append(f.id)
        delete_face_file(f)
        db.delete(f)
    return removed


def delete_face_file(f: FaceEmbedding) -> None:
    if f.image_path:
        Path(f.image_path).unlink(missing_ok=True)


def create_guest(db: Session, now: datetime | None = None) -> Person:
    now = now or datetime.now(UTC)
    p = Person(name="Mehmon", role=PersonRole.guest, first_seen_at=now, last_seen_at=now)
    db.add(p)
    db.flush()
    p.name = f"Mehmon #{p.id}"
    return p


def bump_version(redis) -> None:  # noqa: ANN001
    # Redis yo'q bo'lsa vision 30 s da baribir qayta yuklaydi
    with contextlib.suppress(Exception):
        redis.incr(VERSION_KEY)


def enrollment(db: Session, person_id: int) -> dict:
    rows = db.execute(
        select(FaceEmbedding.pose, func.count())
        .where(FaceEmbedding.person_id == person_id, FaceEmbedding.model == MODEL_NAME)
        .group_by(FaceEmbedding.pose)
    ).all()
    poses = {pose: n for pose, n in rows}
    total = sum(poses.values())
    missing = [p for p in REQUIRED_POSES if not poses.get(p)]
    return {
        "count": total,
        "poses": poses,
        "required_poses": list(REQUIRED_POSES),
        "missing_poses": missing,
        "min_faces": MIN_ENROLL_FACES,
        "complete": total >= MIN_ENROLL_FACES and not missing,
    }
