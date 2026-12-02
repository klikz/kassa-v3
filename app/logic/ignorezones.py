"""E'tiborsiz joylar (`/cameras` -> Zonalar -> "E'tiborsiz joy"): kameradagi ekranlar (boshqa
kameralar tasviri), oyna va shisha javon aksi.

Bu zonalarda hech narsa aniqlanmaydi: odam ramkasining `COVER` ulushidan ko'pi zonada va
ramkaning pastki o'rtasi (oyoq joyi, balandlikning 12% ga yuqoriroq) ham zonada bo'lsa,
detektordan keyinoq olib tashlanadi.
Kuzatuv, yuz, kiyim, pol xaritasi, sessiya, stol hodisalari va ishdan tashqari nazorat shu
ramkalardan ishlaydi, shuning uchun ularning hech biri bu yerda ishlamaydi. Zona oldida turgan
haqiqiy odam qoladi: uning oyog'i zonadan tashqarida (ekrandagi yoki oynadagi "odam" esa butunlay
zona ichida). Kamera salomatligi (surilish, qotish, to'silish) ham zona ichidagi o'zgarishni
hisobga olmaydi (`camhealth.py`).
"""

from __future__ import annotations

import cv2
import numpy as np
from loguru import logger

PURPOSE = "ignore"
COVER = 0.6  # ramkaning shuncha ulushi zonada bo'lsa - olib tashlanadi
FOOT_TOL = 0.12  # oyoq nuqtasi ramka pastidan shuncha balandlik ulushi yuqorida olinadi:
# zona chetida turgan aks 1-2 px siljisa ham olib tashlanaveradi
SCALE = 8  # niqob kadrdan shuncha marta kichik (tezlik uchun)


class IgnoreMask:
    """Bitta kameraning e'tiborsiz ko'pburchaklari (kadrga nisbiy 0..1)."""

    def __init__(self, polygons: list[np.ndarray]) -> None:
        self.polygons = [np.asarray(p, np.float64).reshape(-1, 2) for p in polygons]
        self._cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def __bool__(self) -> bool:
        return bool(self.polygons)

    def mask(self, width: int, height: int) -> np.ndarray:
        """uint8 niqob shu o'lchamda (255: e'tiborsiz)."""
        m = np.zeros((height, width), np.uint8)
        for p in self.polygons:
            cv2.fillPoly(m, [np.round(p * (width, height)).astype(np.int32)], 255)
        return m

    def _integral(self, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        h, w = shape[:2]
        if (w, h) not in self._cache:
            sw, sh = max(w // SCALE, 1), max(h // SCALE, 1)
            small = (self.mask(sw, sh) > 0).astype(np.float64)
            self._cache[(w, h)] = (cv2.integral(small), np.array([sw / w, sh / h]))
        return self._cache[(w, h)]

    def covered(self, box: np.ndarray, shape: tuple[int, ...]) -> float:
        """Ramkaning qancha ulushi zonada (0..1)."""
        if not self.polygons:
            return 0.0
        ii, k = self._integral(shape)
        sh, sw = ii.shape[0] - 1, ii.shape[1] - 1
        x1, y1 = np.floor(np.asarray(box[:2], float) * k).astype(int)
        x2, y2 = np.ceil(np.asarray(box[2:4], float) * k).astype(int)
        x1, x2 = np.clip([x1, x2], 0, sw)
        y1, y2 = np.clip([y1, y2], 0, sh)
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            return 0.0
        inside = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
        return float(inside / area)

    def foot_inside(self, box: np.ndarray, shape: tuple[int, ...]) -> bool:
        """Ramkaning pastki o'rtasi (oyoqdan `FOOT_TOL` balandlik ulushi yuqori) zonadami."""
        if not self.polygons:
            return False
        ii, k = self._integral(shape)
        x = int(np.clip((box[0] + box[2]) / 2 * k[0], 0, ii.shape[1] - 2))
        foot_y = box[3] - FOOT_TOL * (box[3] - box[1])
        y = int(np.clip(foot_y * k[1] - 1, 0, ii.shape[0] - 2))
        return bool(ii[y + 1, x + 1] - ii[y, x + 1] - ii[y + 1, x] + ii[y, x] > 0)

    def ignored(self, box: np.ndarray, shape: tuple[int, ...], cover: float = COVER) -> bool:
        return self.covered(box, shape) >= cover and self.foot_inside(box, shape)

    def keep(self, dets: np.ndarray, shape: tuple[int, ...], cover: float = COVER) -> np.ndarray:
        """Zonada bo'lmagan ramkalar (N x 5+)."""
        if not self.polygons or dets is None or not len(dets):
            return dets
        ok = [not self.ignored(d, shape, cover) for d in dets]
        return dets[np.asarray(ok, bool)]


def load(db) -> dict[str, IgnoreMask]:
    """Bazadagi e'tiborsiz zonalar: kamera -> niqob."""
    from sqlalchemy import select

    from app.storage.models import Zone

    polys: dict[str, list[np.ndarray]] = {}
    for z in db.scalars(select(Zone).where(Zone.purpose == PURPOSE)):
        if len(z.points) >= 3:
            polys.setdefault(z.camera_id, []).append(np.asarray(z.points, np.float64))
    return {cam: IgnoreMask(p) for cam, p in polys.items()}


class IgnoreZones:
    """Vision uchun: barcha kameralar zonalari, bazadan `reload_s` da bir yangilanadi."""

    def __init__(self, session_factory=None, masks: dict[str, IgnoreMask] | None = None,
                 reload_s: float = 60.0) -> None:  # fmt: skip
        self.Session = session_factory
        self.masks = masks or {}
        self.reload_s = reload_s
        self.loaded = -1e9 if masks is None else float("inf")
        self.dropped = 0  # olib tashlangan ramkalar (hisobot uchun)

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < self.reload_s:
            return
        self.loaded = now
        try:
            with self.Session() as db:
                masks = load(db)
        except Exception as e:  # noqa: BLE001
            logger.warning("e'tiborsiz zonalar o'qilmadi: {}", e)
            return
        if {c: [p.tolist() for p in m.polygons] for c, m in masks.items()} != {
            c: [p.tolist() for p in m.polygons] for c, m in self.masks.items()
        }:
            logger.info("E'tiborsiz zonalar: {}", {c: len(m.polygons) for c, m in masks.items()})
        self.masks = masks

    def get(self, camera_id: str) -> IgnoreMask | None:
        return self.masks.get(camera_id)

    def filter(self, camera_id: str, dets: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        m = self.masks.get(camera_id)
        if not m or dets is None or not len(dets):
            return dets
        out = m.keep(dets, shape)
        self.dropped += len(dets) - len(out)
        return out
