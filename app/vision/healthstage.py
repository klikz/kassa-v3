"""`vision` ichidagi kamera salomatligi: holatni kuzatish, hodisa yozish, Telegram navbati.

Kadr kelmasa ham (uzilish) har siklda tekshiriladi. Hodisa boshlanganda `events` ga yoziladi
(`ended_at` tiklanganda to'ldiriladi) va shu turdagi xabarni oladigan chatlarga navbatga
qo'yiladi. Joriy holat Redis `kassa3:cam_health:<kamera>` da (panel uchun).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import cv2
import numpy as np
from loguru import logger

from app.logic.camhealth import CameraHealth, HealthChange, HealthSettings

KEY = "kassa3:cam_health:"


class HealthStage:
    def __init__(
        self,
        camera_ids: list[str],
        session_factory: Callable[[], Any] | None = None,
        redis: Any | None = None,
        cfg: HealthSettings | None = None,
        ignore: Any | None = None,  # IgnoreZones: e'tiborsiz joylar tekshirilmaydi
    ) -> None:
        cfg = cfg or HealthSettings()
        self.ignore = ignore
        self.cams = {c: CameraHealth(c, cfg) for c in camera_ids}
        self.Session = session_factory
        self.redis = redis
        self.pending: dict[str, np.ndarray] = {}
        self.event_ids: dict[tuple[str, str], int] = {}
        self.last_tick = 0.0
        self.changes: list[tuple[str, HealthChange]] = []
        self._load_refs()

    def _load_refs(self) -> None:
        """Surilishni aniqlash uchun tayanch: kalibrovka paytidagi kadr (bo'lsa)."""
        if self.Session is None:
            return
        from sqlalchemy import select

        from app.storage.models import Calibration, Floorplan, Plane

        try:
            with self.Session() as db:
                fp = db.scalar(select(Floorplan).where(Floorplan.is_active.is_(True)))
                if fp is None:
                    return
                for c in db.scalars(
                    select(Calibration).where(
                        Calibration.floorplan_id == fp.id, Calibration.plane == Plane.floor
                    )
                ):
                    img = cv2.imread(c.reference_image_path) if c.reference_image_path else None
                    if img is not None and c.camera_id in self.cams:
                        self.cams[c.camera_id].set_reference(img)
        except Exception as e:  # noqa: BLE001
            logger.warning("kalibrovka kadrlari o'qilmadi: {}", e)

    def observe(self, camera_id: str, frame: np.ndarray) -> None:
        self.pending[camera_id] = frame

    def tick(self, connected: dict[str, bool], now: float | None = None) -> None:
        now = time.time() if now is None else now
        if now - self.last_tick < 0.5:
            return
        self.last_tick = now
        self.changes = []
        for cam, h in self.cams.items():
            frame = self.pending.pop(cam, None)
            if self.ignore is not None:
                h.set_ignore(self.ignore.get(cam))
            for ch in h.tick(
                now, connected.get(cam, False), frame, now if frame is not None else None
            ):
                self.changes.append((cam, ch))
        if self.changes:
            self._persist()
        if self.redis is not None:
            try:
                pipe = self.redis.pipeline(transaction=False)
                for cam, h in self.cams.items():
                    pipe.set(KEY + cam, json.dumps({"active": h.active(), "updated": now}), ex=30)
                pipe.execute()
            except Exception:  # noqa: BLE001
                pass

    def _persist(self) -> None:
        for cam, ch in self.changes:
            (logger.warning if ch.started else logger.info)(
                "{}: {} {}", cam, ch.kind, "boshlandi" if ch.started else "tugadi"
            )
        if self.Session is None:
            return
        from app.notify.messages import notify_event
        from app.storage.models import Event, EventType

        try:
            with self.Session() as db:
                for cam, ch in self.changes:
                    at = datetime.fromtimestamp(ch.at, UTC)
                    if ch.started:
                        e = Event(type=EventType(ch.kind), at=at, camera_id=cam, severity=2,
                                  data={"value": round(ch.value, 4)})  # fmt: skip
                        db.add(e)
                        db.flush()
                        self.event_ids[(cam, ch.kind)] = e.id
                        notify_event(db, e)
                    else:
                        eid = self.event_ids.pop((cam, ch.kind), None)
                        e = db.get(Event, eid) if eid else None
                        if e is not None:
                            e.ended_at = at
                            notify_event(db, e, recovered=True)
                db.commit()
        except Exception as e:  # noqa: BLE001 - tahlil to'xtamasin
            logger.exception("kamera holati yozilmadi: {}", e)
