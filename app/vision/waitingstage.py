"""`vision` ichidagi kutish joyi bosqichi: zonadagi treklarga `waiting` belgisi.

Zonalar kamera kadri ustida chiziladi (`/cameras/<id>/zones`, "Kutish joyi") va 30 s da bir
qayta yuklanadi.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from loguru import logger

from app.logic.waiting import WaitingState, hip_point, inside

PURPOSE = "waiting"


class WaitingStage:
    def __init__(
        self,
        session_factory: Callable[[], Any] | None = None,
        zones: dict[str, list[np.ndarray]] | None = None,
        dwell_s: float = 3.0,
        reload_s: float = 30.0,
    ) -> None:
        self.Session = session_factory
        self.zones = zones or {}  # kamera -> ko'pburchaklar (kadrga nisbiy 0..1)
        self.dwell_s, self.reload_s = dwell_s, reload_s
        self.loaded = -1e9
        self.states: dict[tuple[str, int], WaitingState] = {}

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < self.reload_s:
            return
        self.loaded = now
        from sqlalchemy import select

        from app.storage.models import Zone

        try:
            with self.Session() as db:
                zones: dict[str, list[np.ndarray]] = {}
                for z in db.scalars(select(Zone).where(Zone.purpose == PURPOSE)):
                    if len(z.points) >= 3:
                        zones.setdefault(z.camera_id, []).append(np.asarray(z.points, float))
        except Exception as e:  # noqa: BLE001
            logger.warning("kutish zonalari o'qilmadi: {}", e)
            return
        self.zones = zones

    def process(self, camera_id: str, frame: np.ndarray, tracks: list, kps, ts: float) -> None:
        self.reload(time.monotonic())
        polys = self.zones.get(camera_id)
        h, w = frame.shape[:2]
        for t in tracks:
            if not polys:
                t.data.pop("waiting", None)
                continue
            st = self.states.setdefault((camera_id, t.id), WaitingState())
            if t.det_index >= 0:
                k = kps[t.det_index] if kps is not None and t.det_index < len(kps) else None
                p = hip_point(t.box, k) / (w, h)
                st.update(inside(p, polys), ts, self.dwell_s)
            if st.waiting:
                t.data["waiting"] = True
            else:
                t.data.pop("waiting", None)

    def forget(self, camera_id: str, track_id: int) -> None:
        self.states.pop((camera_id, track_id), None)
