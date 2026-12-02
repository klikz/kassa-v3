"""`vision` ichidagi xodim kuzatuvi bosqichi: yuzi ko'rinmasa ham xodimni tanasi bo'yicha
ushlab turish (`app/logic/stafftrack.py`).

Yuz, kiyim va pol xaritasi bosqichlaridan keyin, sessiyalardan oldin ishlaydi. Qulflangan, lekin
o'z yuz qarori bo'lmagan trekka ism `method="TANA"` bilan yoziladi (yuz qarori bor trekka
tegilmaydi). Belgi har siklda qaytadan qo'yiladi. Keyingi siklda pol xaritasi `TANA` xodimni
umumiy trek shaxsi sifatida oladi: xodim sessiyalarga kirmaydi, boshqa kameralarga o'tadi.

Kiyim xotirasi Redis'da (`kassa3:staffwear`), vision qayta ishga tushsa ham saqlanadi.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from loguru import logger

from app.logic import identity
from app.logic.stafftrack import METHOD, SETTINGS_KEY, StaffSettings, StaffTracker, View
from app.logic.staffwear import StaffWear


def _center(box, width: int) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return np.array([(x1 + x2) / 2 / width, (y1 + y2) / 2 / width])


class StaffStage:
    def __init__(
        self,
        appearance: Any,  # AppearanceStage
        floor: Any | None = None,  # FloorStage
        redis: Any | None = None,
        session_factory: Any | None = None,
    ) -> None:
        self.appearance = appearance
        self.floor = floor
        self.redis = redis
        self.Session = session_factory
        self.tracker = StaffTracker(StaffWear())
        self.widths: dict[str, int] = {}
        self.saved = 0.0
        self.loaded = -1e9
        self.failed = -1e9
        if redis is not None:
            try:
                self.tracker.wear.load(redis)
            except Exception as e:  # noqa: BLE001
                logger.warning("xodim kiyimi xotirasi o'qilmadi: {}", e)

    @property
    def stats(self) -> dict[str, int]:
        return {**self.tracker.stats, "locks": len(self.tracker.locks)}

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < 60:
            return
        self.loaded = now
        from app.storage.settings import get_setting

        try:
            with self.Session() as db:
                self.tracker.cfg = get_setting(db, SETTINGS_KEY, StaffSettings)
        except Exception as e:  # noqa: BLE001
            logger.warning("xodim kuzatuvi sozlamalari o'qilmadi: {}", e)

    def process(self, items: list[tuple[str, np.ndarray, list, Any]], ts: float) -> None:
        """items: (kamera, kadr, faol treklar, nuqtalar | None)."""
        self.reload(time.monotonic())
        fusion = getattr(self.floor, "fusion", None)
        views = []
        for cam, frame, tracks, _k in items:
            w = frame.shape[1]
            self.widths[cam] = w
            for t in tracks:
                p = t.data.get("person")
                fl = t.data.get("floor") or {}
                gid = fusion.gid_of(cam, t.id) if fusion is not None else None
                views.append(View(
                    cam, t.id, _center(t.box, w), t.det_index >= 0,
                    p if p and p.get("method") != METHOD else None,
                    t.data.get("face_revoked"), self.appearance.profile(cam, t.id), gid,
                    (fl.get("desk") or {}).get("side"),
                    bool(fusion is not None and gid in fusion.crowded),
                ))  # fmt: skip
        try:
            locks = self.tracker.step(views, ts, self.appearance.cfg)
        except Exception:  # noqa: BLE001 - xodim kuzatuvi xatosi vision'ni to'xtatmasin
            if ts - self.failed >= 60:
                self.failed = ts
                logger.exception("xodim kuzatuvi xatosi")
            locks = {}
        for cam, _frame, tracks, _k in items:
            for t in tracks:
                p = t.data.get("person")
                if p and p.get("method") == METHOD:
                    del t.data["person"]
                    p = None
                lk = locks.get((cam, t.id))
                if lk is None or (p and p.get("method") == "YUZ"):
                    continue
                t.data["person"] = self.tracker.label(lk)
            identity.resolve(tracks)
        if ts - self.saved >= 60:
            self.saved = ts
            self.tracker.wear.expire(ts)
            try:
                self.tracker.wear.save(self.redis)
            except Exception as e:  # noqa: BLE001
                logger.warning("xodim kiyimi xotirasi yozilmadi: {}", e)

    def forget(self, camera_id: str, track, ts: float) -> None:
        """Kamera treki tugadi (`track`: oxirgi ramkasi bilan)."""
        w = self.widths.get(camera_id)
        center = _center(track.box, w) if w else None
        self.tracker.forget(camera_id, track.id, ts, center)
