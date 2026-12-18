"""`vision` ichidagi kamera salomatligi: holatni kuzatish, hodisa yozish, Telegram navbati.

Kadr kelmasa ham (uzilish) har siklda tekshiriladi. Hodisa boshlanganda `events` ga yoziladi
(`ended_at` tiklanganda to'ldiriladi) va shu turdagi xabarni oladigan chatlarga navbatga
qo'yiladi. Joriy holat Redis `kassa3:cam_health:<kamera>` da (panel uchun).

Telegram: bir kamera va bir tur uchun `notify_cooldown_s` ichida faqat bitta xabar (hodisa
bazaga baribir yoziladi); "tiklandi" xabari faqat boshlanishi yuborilgan hodisa uchun.

Surilish tayanchi `<data_dir>/camhealth/<kamera>_<day|ir>.jpg` da saqlanadi (qayta ishga
tushganda tiklanadi). Kalibrovka saqlanganda `<kamera>.reset` fayli paydo bo'ladi: tayanch
o'chiriladi va yangi joydagi kadrlardan qayta olinadi.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from loguru import logger

from app.logic.camhealth import SETTINGS_KEY, CameraHealth, HealthChange, HealthSettings

KEY = "kassa3:cam_health:"
REF_DIR = "camhealth"
RESET_CHECK_S = 15.0


def ref_dir(data_dir: Path) -> Path:
    return data_dir / REF_DIR


def request_reset(data_dir: Path, camera_id: str) -> None:
    """Kalibrovka o'zgardi: vision jarayoni surilish tayanchini qaytadan oladi."""
    d = ref_dir(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{camera_id}.reset").touch()


class HealthStage:
    def __init__(
        self,
        camera_ids: list[str],
        session_factory: Callable[[], Any] | None = None,
        redis: Any | None = None,
        cfg: HealthSettings | None = None,
        ignore: Any | None = None,  # IgnoreZones: e'tiborsiz joylar tekshirilmaydi
        data_dir: Path | None = None,  # tayanch kadrlar shu yerda saqlanadi
    ) -> None:
        self.Session = session_factory
        cfg = cfg or self._load_cfg()
        self.cfg = cfg
        self.ignore = ignore
        self.data_dir = data_dir
        self.cams = {c: CameraHealth(c, cfg, on_reference=self._save_ref) for c in camera_ids}
        self.redis = redis
        self.pending: dict[str, tuple[np.ndarray, Any]] = {}
        self.last_frame: dict[str, np.ndarray] = {}  # kamera -> oxirgi kadr (hodisa rasmi uchun)
        self.event_ids: dict[tuple[str, str], int] = {}
        self.notified: set[tuple[str, str]] = set()  # boshlanishi Telegramga ketgan hodisalar
        self.last_notify: dict[tuple[str, str], float] = {}
        self.last_tick = 0.0
        self.last_reset_check = 0.0
        self.changes: list[tuple[str, HealthChange]] = []
        self._load_refs()
        self._load_last_notify()

    def _load_cfg(self) -> HealthSettings:
        if self.Session is None:
            return HealthSettings()
        from app.storage.settings import get_setting

        try:
            with self.Session() as db:
                return get_setting(db, SETTINGS_KEY, HealthSettings)
        except Exception as e:  # noqa: BLE001
            logger.warning("kamera holati sozlamasi o'qilmadi: {}", e)
            return HealthSettings()

    def _ref_path(self, cam: str, mode: str) -> Path | None:
        return None if self.data_dir is None else ref_dir(self.data_dir) / f"{cam}_{mode}.jpg"

    def _save_ref(self, cam: str, mode: str, img: np.ndarray) -> None:
        path = self._ref_path(cam, mode)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.jpg")
            cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            tmp.replace(path)
            logger.info("{}: surilish tayanchi saqlandi ({})", cam, mode)
        except Exception as e:  # noqa: BLE001
            logger.warning("{}: tayanch saqlanmadi: {}", cam, e)

    def _check_resets(self, now: float) -> None:
        if self.data_dir is None or now - self.last_reset_check < RESET_CHECK_S:
            return
        self.last_reset_check = now
        d = ref_dir(self.data_dir)
        for cam, h in self.cams.items():
            flag = d / f"{cam}.reset"
            if not flag.exists():
                continue
            for mode in ("day", "ir"):
                path = self._ref_path(cam, mode)
                if path is not None:
                    path.unlink(missing_ok=True)
            flag.unlink(missing_ok=True)
            ch = h.reset_references(now)
            if ch is not None:
                self.changes.append((cam, ch))
            logger.info("{}: kalibrovka o'zgardi, surilish tayanchi qaytadan olinadi", cam)

    def _load_refs(self) -> None:
        """Surilish tayanchi: saqlangan median kadr; bo'lmasa kalibrovka kadri (bo'lsa)."""
        if self.data_dir is not None:
            for cam, h in self.cams.items():
                for mode in ("day", "ir"):
                    path = self._ref_path(cam, mode)
                    img = cv2.imread(str(path)) if path is not None and path.exists() else None
                    if img is not None:
                        h.set_reference(img, mode)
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
                    h = self.cams.get(c.camera_id)
                    if img is not None and h is not None:
                        from app.logic.camhealth import light_mode

                        if light_mode(img) not in h.refs:
                            h.set_reference(img)
        except Exception as e:  # noqa: BLE001
            logger.warning("kalibrovka kadrlari o'qilmadi: {}", e)

    def _load_last_notify(self) -> None:
        """Qayta ishga tushganda ham cheklov saqlansin: oxirgi yuborilgan xabar vaqti."""
        if self.Session is None or not self.cfg.notify_cooldown_s:
            return
        from sqlalchemy import func, select

        from app.storage.models import Event, EventType, TelegramMessage

        try:
            with self.Session() as db:
                rows = db.execute(
                    select(Event.camera_id, Event.type, func.max(Event.at))
                    .join(TelegramMessage, TelegramMessage.event_id == Event.id)
                    .where(Event.type.in_([EventType(k) for k in
                                           ("camera_offline", "camera_frozen", "camera_blocked",
                                            "camera_moved")]))
                    .group_by(Event.camera_id, Event.type)
                )  # fmt: skip
                for cam, kind, at in rows:
                    if cam and at:
                        self.last_notify[(cam, kind.value)] = at.timestamp()
        except Exception as e:  # noqa: BLE001
            logger.warning("oxirgi kamera xabarlari o'qilmadi: {}", e)

    def observe(self, camera_id: str, frame: np.ndarray, boxes: Any = None) -> None:
        """`boxes`: kadrdagi odamlar (xyxy, kadr pikselida) - surilish nuqtalaridan chiqariladi."""
        self.pending[camera_id] = (frame, boxes)

    def tick(self, connected: dict[str, bool], now: float | None = None) -> None:
        now = time.time() if now is None else now
        if now - self.last_tick < 0.5:
            return
        self.last_tick = now
        self.changes = []
        self._check_resets(now)
        for cam, h in self.cams.items():
            frame, boxes = self.pending.pop(cam, (None, None))
            if frame is not None:
                self.last_frame[cam] = frame
            if self.ignore is not None:
                h.set_ignore(self.ignore.get(cam))
            for ch in h.tick(
                now, connected.get(cam, False), frame, now if frame is not None else None, boxes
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

    def _snapshot(self, cam: str) -> str | None:
        """Hodisa rasmi: kameraning oxirgi kadri (Telegramga biriktiriladi)."""
        frame = self.last_frame.get(cam)
        if frame is None or self.data_dir is None:
            return None
        try:
            d = self.data_dir / "events" / datetime.now().strftime("%Y-%m-%d")
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{uuid.uuid4().hex[:12]}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return str(path)
        except Exception as e:  # noqa: BLE001 - rasm bo'lmasa hodisa baribir yoziladi
            logger.warning("{}: kamera kadri saqlanmadi: {}", cam, e)
            return None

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
                    key = (cam, ch.kind)
                    if ch.started:
                        last = self.last_notify.get(key)
                        send = last is None or ch.at - last >= self.cfg.notify_cooldown_s
                        e = Event(type=EventType(ch.kind), at=at, camera_id=cam, severity=2,
                                  image_path=self._snapshot(cam),
                                  data={"value": round(ch.value, 4), "notified": send})  # fmt: skip
                        db.add(e)
                        db.flush()
                        self.event_ids[key] = e.id
                        if send and notify_event(db, e):
                            self.notified.add(key)
                            self.last_notify[key] = ch.at
                        elif not send:
                            logger.info("{}: {} xabari yuborilmadi (cheklov)", cam, ch.kind)
                    else:
                        eid = self.event_ids.pop(key, None)
                        e = db.get(Event, eid) if eid else None
                        if e is not None:
                            e.ended_at = at
                            if key in self.notified:
                                notify_event(db, e, recovered=True)
                        self.notified.discard(key)
                db.commit()
        except Exception as e:  # noqa: BLE001 - tahlil to'xtamasin
            logger.exception("kamera holati yozilmadi: {}", e)
