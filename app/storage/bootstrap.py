"""Birinchi ishga tushishdagi boshlang'ich yozuvlar."""

from __future__ import annotations

from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.storage.models import Camera, CameraRole, User, UserRole

DEFAULT_ADMIN = ("admin", "admin123")


def ensure_default_admin(db: Session) -> bool:
    """Foydalanuvchi umuman yo'q bo'lsa admin/admin123 yaratadi."""
    from app.web.security import hash_password

    if db.scalar(select(func.count()).select_from(User)):
        return False
    username, password = DEFAULT_ADMIN
    db.add(
        User(
            username=username,
            full_name="Administrator",
            password_hash=hash_password(password),
            role=UserRole.admin,
            must_change_password=True,
        )
    )
    db.commit()
    logger.warning("Standart admin yaratildi ({}). Parolni darhol almashtiring!", username)
    return True


def seed_cameras(db: Session, settings: Settings) -> int:
    """`.env` dagi kameralar bazada bo'lmasa qo'shiladi (mavjudlariga tegilmaydi)."""
    n = 0
    for c in settings.camera_seeds():
        if db.get(Camera, c.id) is None:
            db.add(
                Camera(
                    id=c.id,
                    name=c.name,
                    role=CameraRole(c.role),
                    till=c.till,
                    host=c.host,
                    description=c.description,
                )
            )
            n += 1
    if n:
        db.commit()
        logger.info("{} ta boshlang'ich kamera qo'shildi", n)
    return n
