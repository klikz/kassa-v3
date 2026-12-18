"""`vision` ichidagi ishdan tashqari nazorat (T2.9 qoidalari: `app/logic/schedule.py`).

Jadval va bayramlar bazadan 60 s da bir o'qiladi. Ish vaqtidan tashqarida har ko'ringan odam
`AfterHoursGuard` ga beriladi: kalit umumiy trek (bir odamni ko'rgan kameralar birga) yoki
kamera treki. Tasdiqlangach (3 s uzluksiz yoki 2 kamera) hodisa darhol yoziladi (ramka
chizilgan kadr bilan). Bitta kamerada tasdiq uchun ramka qimirlagan bo'lishi kerak
(`min_move`): tungi IR da odam deb olingan stol yoki stul treki uzilib-qayta ochilgani sari
yangi hodisa bermaydi. 5 s dan keyin har odamga Telegram ogohlantirish, xodim bo'lsa ham
(xabarda kimligi). Xodim = yuz bo'yicha (yoki sessiyasi orqali) kassir/kassa xodimi deb
tanilgan. Xodim deb tanilmagan odamga sessiya yaratiladi (`activator` =
`SessionStage.activate`): uning zanjiri (rasmlar, video) sessiya tugagach yuboriladi.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import cv2
import numpy as np
from loguru import logger

from app.logic.schedule import AfterHoursConfig, AfterHoursGuard, is_work_time

STAFF_ROLES = {"kassir", "kassa_xodimi"}


def track_key(camera_id: str, t) -> str:
    fl = t.data.get("floor")
    return f"g{fl['gid']}" if fl else f"{camera_id}:{t.id}"


def is_staff(t) -> bool:
    p = t.data.get("person") or {}
    return p.get("role") in STAFF_ROLES and bool(p.get("method"))


class AfterHoursStage:
    def __init__(
        self,
        session_factory: Callable[[], Any] | None,
        cfg: AfterHoursConfig | None = None,
        clock: Callable[[], datetime] | None = None,
        models: dict[str, str] | None = None,
        activator: Callable[[list[int], float], dict[int, int]] | None = None,
        resolver: Callable[[int | None], int | None] | None = None,
    ) -> None:
        self.Session = session_factory
        # vaqtinchalik mehmon -> bazadagi shaxs: ishdan tashqari kelgan odam doim yoziladi
        self.resolver = resolver or (lambda pid: pid)
        self.activator = activator
        self.seen_at: dict[str, float] = {}  # kalit -> hodisa yozilgan vaqt
        # (kalit, kamera) -> (birinchi ramka markazi x, y, oxirgi ko'rilgan vaqt)
        self.origin: dict[tuple[str, str], tuple[float, float, float]] = {}
        self.models = models or {}
        self.guard = AfterHoursGuard(cfg)
        self.clock = clock or (lambda: datetime.now().astimezone())
        self.weekly: list = []
        self.holidays: list = []
        self.loaded = -1e9
        self.events: dict[str, int] = {}  # kalit -> events.id
        self.stats = {"recorded": 0, "alerts": 0}
        self.work = True

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < 60:
            return
        self.loaded = now
        from app.web.routes.schedule import load_schedule

        try:
            with self.Session() as db:
                self.weekly, self.holidays = load_schedule(db)
        except Exception as e:  # noqa: BLE001
            logger.warning("jadval o'qilmadi: {}", e)

    def process(self, items: list[tuple[str, np.ndarray, list]], ts: float) -> None:
        """items: (kamera, kadr, faol treklar)."""
        self.reload(time.monotonic())
        if not self.weekly and not self.holidays:
            self.work = True  # jadval kiritilmagan: nazorat o'chiq
            return
        self.work = is_work_time(self.clock().replace(tzinfo=None), self.weekly, self.holidays)
        if self.work:
            return
        for cam, frame, tracks in items:
            for t in tracks:
                if t.det_index < 0:
                    continue
                key = track_key(cam, t)
                d = self.guard.observe(key, cam, ts, is_staff(t), self._moved(key, cam, t, ts))
                if d.record:
                    self._record(key, cam, frame, t, ts, d.reason)
                if d.intruder:  # xabardan oldin: unda sessiya raqami bo'lsin
                    self._open_session(key, t, ts)
                if d.alert:
                    self._alert(key, cam, frame, t, ts, d.reason)
        self.guard.forget_older_than(ts)
        for k in [k for k, v in self.origin.items() if ts - v[2] > 60.0]:
            del self.origin[k]

    def _moved(self, key: str, cam: str, t, ts: float) -> bool:
        """Ramka markazi shu kameradagi birinchi joyidan `min_move` x balandlik siljidimi."""
        x1, y1, x2, y2 = (float(v) for v in t.box[:4])
        cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 1.0)
        o = self.origin.get((key, cam))
        if o is None:
            self.origin[(key, cam)] = (cx, cy, ts)
            return False
        self.origin[(key, cam)] = (o[0], o[1], ts)
        return ((cx - o[0]) ** 2 + (cy - o[1]) ** 2) ** 0.5 >= self.guard.cfg.min_move * h

    def _snapshot(self, frame: np.ndarray, t) -> str | None:
        from app.config import get_settings
        from app.vision.live import render

        try:
            d = get_settings().data_dir / "events" / datetime.now().strftime("%Y-%m-%d")
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{uuid.uuid4().hex[:12]}.jpg"
            cv2.imwrite(str(path), render(frame, [t], width=min(1280, frame.shape[1])),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])  # fmt: skip
            return str(path)
        except Exception as e:  # noqa: BLE001
            logger.warning("hodisa kadri saqlanmadi: {}", e)
            return None

    def _record(self, key: str, cam: str, frame, t, ts: float, reason: str) -> None:
        logger.warning("Ishdan tashqari vaqtda odam: {} ({}, {})", key, cam, reason)
        self.stats["recorded"] += 1
        self.seen_at[key] = ts
        if self.Session is None:
            return
        from app.storage.models import Event, EventType

        p = t.data.get("person") or {}
        pid = self.resolver(p.get("person_id"))
        s = t.data.get("session") or {}
        try:
            with self.Session() as db:
                e = Event(
                    type=EventType.after_hours, at=datetime.fromtimestamp(ts, UTC), camera_id=cam,
                    person_id=pid, session_id=s.get("id") if s.get("id") else None,
                    methods=[p["method"]] if p.get("method") else None,
                    confidence=float(p.get("conf") or 0.0), severity=3,
                    image_path=self._snapshot(frame, t),
                    data={"reason": reason, "track": key, "models": self.models},
                )  # fmt: skip
                db.add(e)
                db.commit()
                self.events[key] = e.id
        except Exception as e:  # noqa: BLE001 - tahlil to'xtamasin
            logger.exception("hodisa yozilmadi: {}", e)

    def _open_session(self, key: str, t, ts: float) -> None:
        sid = (t.data.get("session") or {}).get("sid")
        if self.activator is None or sid is None or self.Session is None:
            return
        pk = self.activator([sid], self.seen_at.get(key, ts)).get(sid)
        event_id = self.events.get(key)
        if pk is None or not event_id:
            return
        from app.storage.models import Event

        try:
            with self.Session() as db:
                e = db.get(Event, event_id)
                if e is not None:
                    e.session_id = pk
                    db.commit()
        except Exception as e:  # noqa: BLE001
            logger.exception("hodisa sessiyaga bog'lanmadi: {}", e)

    def _alert(self, key: str, cam: str, frame, t, ts: float, reason: str) -> None:
        self.stats["alerts"] += 1
        if self.Session is None:
            return
        from app.notify.messages import notify_event
        from app.storage.models import Event

        try:
            with self.Session() as db:
                e = db.get(Event, self.events.get(key)) if self.events.get(key) else None
                if e is None:
                    return
                p = t.data.get("person") or {}
                pid = self.resolver(p.get("person_id"))
                if pid and not e.person_id:  # tasdiqdan keyin tanilgan bo'lsa
                    e.person_id = pid
                    e.methods, e.confidence = [p["method"]], float(p.get("conf") or 0.0)
                if not e.image_path:  # hodisa kadri saqlanmagan bo'lsa: shu kadrdan
                    e.image_path = self._snapshot(frame, t)
                e.data = {**(e.data or {}), "alerted": True, "alert_reason": reason}
                notify_event(db, e)
                db.commit()
        except Exception as e:  # noqa: BLE001
            logger.exception("ogohlantirish yuborilmadi: {}", e)
