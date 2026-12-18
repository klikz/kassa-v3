"""Ma'lumot yig'ish va video saqlash sozlamalari (Sozlamalar → "Ma'lumot yig'ish va video").

- `label_images`: qo'l uchrashuvida "Rasm belgilash" uchun rasm namunasi olinadi.
- `staged_videos`: stol va qo'l hodisalari videolari "Sahnalashtirish → Avtomatik videolar" ga
  nusxalanadi (hodisa klipi bo'lsagina).
- `session_video`: sessiya va hodisa videolari saqlanadi. O'chiq bo'lsa hodisada faqat rasm
  qoladi; Telegram videosi (yoqiq bo'lsa) tayyorlanib yuboriladi, keyin fayli o'chiriladi.
Eski fayllarga tegilmaydi: sozlama faqat yangi yig'ishni boshqaradi.
"""

from __future__ import annotations

import time

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.storage.settings import get_setting

SETTINGS_KEY = "capture"


class CaptureSettings(BaseModel):
    label_images: bool = True
    staged_videos: bool = True
    session_video: bool = True


def load_capture(db: Session) -> CaptureSettings:
    return get_setting(db, SETTINGS_KEY, CaptureSettings)


class CaptureCache:
    """Jarayon ichida sozlamani `ttl_s` davomida eslab turadi (har hodisada bazaga bormaslik)."""

    def __init__(self, session_factory, ttl_s: float = 30.0, clock=time.monotonic) -> None:
        self.Session = session_factory
        self.ttl_s = ttl_s
        self.clock = clock
        self._value: CaptureSettings | None = None
        self._at = 0.0

    def get(self) -> CaptureSettings:
        now = self.clock()
        if self._value is None or now - self._at > self.ttl_s:
            try:
                with self.Session() as db:
                    self._value = load_capture(db)
            except Exception:  # noqa: BLE001 - baza uzilsa oxirgi (yoki standart) qiymat
                self._value = self._value or CaptureSettings()
            self._at = now
        return self._value
