"""Jonli ko'rinish uchun kadrlar: ramka, ism, sessiya va usul belgisi chizilgan JPEG.

Kadr faqat kimdir shu kamerani ko'rayotgan bo'lsa tayyorlanadi: `web` kadr so'rovi
`kassa3:live_watch:<kamera>` kalitini yangilab turadi. Kadr `kassa3:live_frame:<kamera>` da
(eni 960, sekundiga 10 tagacha). Belgilar shu yerda chiziladi, shuning uchun ramka va tasvir
doim bir kadrga tegishli (brauzerda alohida chizilsa kechikish farqi bo'ladi).
"""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

WATCH = "kassa3:live_watch:"
FRAME = "kassa3:live_frame:"

# usul -> rang (BGR)
COLORS = {
    "YUZ": (80, 180, 40),
    "KIYIM": (230, 140, 30),
    "SESSIYA": (170, 150, 60),
    "POL": (200, 170, 40),
    "KUZATUV": (200, 200, 200),
    "KUTISH": (150, 150, 150),
    "JOY": (200, 120, 220),
    "QO'LDA": (60, 200, 230),
    "NOANIQ": (0, 170, 255),
}
DEFAULT = (160, 160, 160)


def track_label(t) -> tuple[str, str]:
    """(matn, usul): `Ali · S12 · KIYIM 87%`."""
    p = t.data.get("person") or {}
    s = t.data.get("session") or {}
    parts = [p.get("name") or f"#{t.id}"]
    if s.get("id"):
        parts.append(f"S{s['id']}" + ("?" if s.get("ambiguous") else ""))
    method = p.get("method") or s.get("method") or ""
    conf = p.get("conf") if p.get("method") else s.get("conf")
    if not p.get("method") and method == "YUZ":
        method = "SESSIYA"  # YUZ foizi faqat shu trekning yuzi tanilganda
    if method:
        parts.append(f"{method} {round((conf or 0) * 100)}%")
    if t.data.get("waiting"):
        parts = [parts[0], "Kutmoqda"] + ([f"YUZ {round((conf or 0) * 100)}%"]
                                          if p.get("method") == "YUZ" else [])  # fmt: skip
        method = "KUTISH"
    return " · ".join(parts), method


# OpenCV ning eski (Hershey) shrifti faqat ASCII: ismlar kirillcha, shuning uchun TrueType.
# DejaVu da o'zbek kirill harflari (ў қ ғ ҳ) hammasi bor; o'rnatilgan "sans" da ҳ yo'q.
FONT_FILE = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT_PX = 14


@lru_cache(maxsize=1)
def _font() -> cv2.FontFace:
    return cv2.FontFace(str(FONT_FILE) if FONT_FILE.is_file() else "sans")


def render(frame: np.ndarray, tracks: list, width: int = 960) -> np.ndarray:
    k = width / frame.shape[1]
    img = cv2.resize(frame, (width, round(frame.shape[0] * k)), interpolation=cv2.INTER_AREA)
    for t in tracks:
        x1, y1, x2, y2 = (int(v * k) for v in t.box[:4])
        text, method = track_label(t)
        color = COLORS.get(method, DEFAULT)
        thick = 2 if t.det_index >= 0 else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        # (x, y) - boshlanish nuqtasiga nisbatan: y manfiy (asos chizig'idan tepasi)
        _x, top, tw, th = cv2.getTextSize((0, 0), text, (0, 0), _font(), FONT_PX)
        ty = max(y1, th + 4)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty), color, -1)
        cv2.putText(img, text, (x1 + 3, ty - th - 2 - top), (20, 20, 20), _font(), FONT_PX)
    return img


class LivePublisher:
    def __init__(self, redis: Any, fps: float = 10.0, width: int = 960) -> None:
        self.redis = redis
        self.min_dt = 1.0 / fps
        self.width = width
        self.watched: dict[str, bool] = {}
        self.known: set[str] = set()
        self.checked = 0.0
        self.last: dict[str, float] = {}

    def _refresh(self, now: float, cams: list[str]) -> None:
        self.known.update(cams)
        if now - self.checked < 1.0:
            return
        self.checked = now
        names = sorted(self.known)
        try:
            vals = self.redis.mget([WATCH + c for c in names])
        except Exception:  # noqa: BLE001
            vals = [None] * len(names)
        # sikldagi paketda hamma kamera bo'lmasligi mumkin: barcha ma'lum kameralar tekshiriladi
        self.watched = {c: v is not None for c, v in zip(names, vals, strict=True)}

    def publish(self, items: list[tuple[str, np.ndarray, list]]) -> None:
        now = time.monotonic()
        self._refresh(now, [c for c, _f, _t in items])
        pipe = None
        for cam, frame, tracks in items:
            if not self.watched.get(cam) or now - self.last.get(cam, 0.0) < self.min_dt:
                continue
            self.last[cam] = now
            ok, jpg = cv2.imencode(".jpg", render(frame, tracks, self.width),
                                   [cv2.IMWRITE_JPEG_QUALITY, 75])  # fmt: skip
            if ok:
                pipe = pipe or self.redis.pipeline(transaction=False)
                pipe.set(FRAME + cam, jpg.tobytes(), ex=3)
        if pipe is not None:
            pipe.execute()
