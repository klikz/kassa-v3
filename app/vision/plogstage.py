"""Perception log: har kassa kamerasi ko'rganini kadr sayin faylga yozadi (`app/desk/plog.py`).

`desk` jarayoni (sessiya va hodisalar) faqat shu loglarni o'qiydi, shuning uchun mantiqni yozib
olingan loglar ustida GPU'siz qayta sinash mumkin (`tools/desk_replay.py`).

- Kassa kameralari `fps` (10) tezlikda: odamlar, RTMW 65 nuqta (barmoqlar bilan), stol kataklari
  va `who`: vision bu odamni kim deb biladi (yuz, xodim), umumiy trek, tashrif, stolning qaysi
  tomonida turibdi.
- Umumiy kamera sekinroq (`general_fps`) va nuqtalarsiz: faqat kirish va chiqish vaqti uchun.

RTMW alohida oqimda: kuzatuv sikli kutmaydi, ulgurmasa eski kadr tashlab ketiladi.
Papka: `<DATA_DIR>/plog/<kamera>/YYYYMMDD-HHMM.jsonl(.gz)`.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from app.desk.config import SETTINGS_KEY, DeskSettings
from app.desk.desk_watch import DeskWatch
from app.desk.frames import FrameBuffer
from app.desk.plog import PlogWriter, frame_record
from app.logic.staffwear import is_staff

DESK_EVERY_S = 0.25  # stol kataklari logga shundan tez-tez yozilmaydi
CASH_ROLES = ("cashier", "customer")
RELOAD_S = 30.0


@dataclass
class Item:
    camera_id: str
    frame: np.ndarray
    ts: float
    seq: int
    people: list[dict[str, Any]]


def who_of(t) -> dict[str, Any]:
    """Trekning log uchun shaxs, joy va tashrif ma'lumoti."""
    p = t.data.get("person") or {}
    f = t.data.get("floor") or {}
    s = t.data.get("session") or {}
    d = f.get("desk") or {}
    out = {
        "pid": p.get("person_id"),
        "name": p.get("name"),
        "role": p.get("role"),
        "method": p.get("method"),
        "staff": bool(p.get("method")) and is_staff(p.get("role")),
        "gid": f.get("gid"),
        "sid": s.get("sid"),
        "db": s.get("id"),
        "floored": bool(f),
        "side": d.get("side"),
        "till": d.get("till"),
        "edge": d.get("edge_m"),
        "waiting": bool(t.data.get("waiting")),
    }
    return {k: v for k, v in out.items() if v is not None and v is not False}


class PlogStage:
    def __init__(
        self,
        session_factory: Callable[[], Any] | None,
        model,
        root: Path,
        cfg: DeskSettings | None = None,
        roles: dict[str, str] | None = None,
        desks: dict[str, np.ndarray] | None = None,
        background: bool = True,
        redis: Any | None = None,
        frames_root: Path | None = None,
    ) -> None:
        self.Session = session_factory
        self.redis = redis
        # hodisa paytidagi aniq kadrlar (`desk` so'raydi)
        self.buffer = FrameBuffer(frames_root) if frames_root is not None else None
        self.model = model
        self.root = Path(root)
        self.cfg = cfg or DeskSettings()
        self.roles = dict(roles or {})
        self.desks = dict(desks or {})  # kamera -> stol ko'pburchagi (kadrga nisbiy)
        self.run_id = uuid.uuid4().hex[:8]  # tashrif va trek raqamlari shu ishga tushish ichida
        self.writers: dict[str, PlogWriter] = {}
        self.watches: dict[str, tuple[tuple, DeskWatch]] = {}
        self.next_at: dict[str, float] = {}
        self.next_desk: dict[str, float] = {}
        self.slots: dict[str, Item] = {}
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.loaded = -1e9
        self.seq = 0
        self.stats = {"frames": 0, "dropped": 0, "ms": 0.0}
        self.thread = None
        if background:
            self.thread = threading.Thread(target=self._run, daemon=True, name="plog")
            self.thread.start()

    # --- sozlash ----------------------------------------------------------------------

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < RELOAD_S:
            return
        self.loaded = now
        from sqlalchemy import select

        from app.storage.models import Camera, Zone
        from app.storage.settings import get_setting

        try:
            with self.Session() as db:
                self.cfg = get_setting(db, SETTINGS_KEY, DeskSettings)
                self.roles = {c.id: c.role.value for c in db.scalars(select(Camera))}
                desks = {}
                # qo'lda chizilgani avtomatikdan ustun (oxirgi yozilgani qoladi)
                rows = select(Zone).where(Zone.purpose == "desk")
                for z in db.scalars(rows.order_by(Zone.auto.desc(), Zone.id)):
                    desks[z.camera_id] = np.asarray(z.points, float)
                self.desks = desks
        except Exception as e:  # noqa: BLE001
            logger.warning("perception log sozlamalari o'qilmadi: {}", e)

    # --- har sikl (kuzatuv oqimida) -----------------------------------------------------

    def process(self, items: list[tuple[str, np.ndarray, list, float]]) -> None:
        """items: (kamera, kadr, treklar, kadr vaqti)."""
        self.reload(time.monotonic())
        for cam, frame, tracks, ts in items:
            role = self.roles.get(cam)
            if role not in CASH_ROLES and role != "general":
                continue
            fps = self.cfg.fps if role in CASH_ROLES else self.cfg.general_fps
            due = self.next_at.get(cam)
            if due is not None and ts < due - 0.002:
                continue
            # takt: navbatdagi vaqt oldingisidan hisoblanadi (kadr vaqti titrasa ham tezlik o'sha)
            self.next_at[cam] = ts + 1 / fps if due is None or ts - due > 1 / fps else due + 1 / fps
            people = [
                {
                    "id": t.id,
                    "box": [float(v) for v in t.box[:4]],
                    "conf": float(t.score),
                    "who": who_of(t),
                    "kp": [],
                }
                for t in tracks
                if t.det_index >= 0
            ]
            self.seq += 1
            with self.lock:
                if cam in self.slots:
                    self.stats["dropped"] += 1
                self.slots[cam] = Item(cam, frame, ts, self.seq, people)
            self.wake.set()
        if self.thread is None:
            self.drain()

    # --- yozish oqimi -------------------------------------------------------------------

    def _run(self) -> None:
        while not self.stop.is_set():
            if not self.wake.wait(0.5):
                continue
            self.wake.clear()
            try:
                self.drain()
            except Exception as e:  # noqa: BLE001 - kuzatuv to'xtamasin
                logger.exception("perception log xatosi: {}", e)
                time.sleep(0.2)

    def drain(self) -> None:
        with self.lock:
            items, self.slots = list(self.slots.values()), {}
        cash = [it for it in items if self.roles.get(it.camera_id) in CASH_ROLES and it.people]
        if cash and self.model is not None:
            t0 = time.perf_counter()
            boxes = [np.array([p["box"] for p in it.people], np.float32) for it in cash]
            kps = self.model([it.frame for it in cash], boxes)
            self.stats["ms"] = 0.9 * self.stats["ms"] + 100 * (time.perf_counter() - t0)
            for it, pts in zip(cash, kps, strict=True):
                for p, k in zip(it.people, pts, strict=True):
                    p["kp"] = k
        for it in items:
            self._write(it)
            if self.buffer is not None and self.roles.get(it.camera_id) in CASH_ROLES:
                self.buffer.push(it.camera_id, it.ts, it.frame)
        if self.buffer is not None and items:
            try:
                self.buffer.serve(self.redis, max(it.ts for it in items))
            except Exception as e:  # noqa: BLE001 - Redis uzilsa log yozilaveradi
                logger.warning("hodisa kadri berilmadi: {}", e)

    def _write(self, it: Item) -> None:
        h, w = it.frame.shape[:2]
        rec = frame_record(it.ts, it.ts, it.seq, (w, h), it.people)
        rec["run"] = self.run_id
        watch = None
        if self.roles.get(it.camera_id) in CASH_ROLES:
            watch = self._watch(it.camera_id, w, h)
        if watch is not None:
            cells = watch.update(it.ts, it.frame, it.people)
            if it.ts >= self.next_desk.get(it.camera_id, -1e18):
                self.next_desk[it.camera_id] = it.ts + DESK_EVERY_S
                rec["desk"] = cells
                watch.reported()
        writer = self.writers.get(it.camera_id)
        if writer is None:
            writer = self.writers[it.camera_id] = PlogWriter(self.root / it.camera_id)
        writer.keep_days = self.cfg.log_keep_days
        writer.write(rec)
        self.stats["frames"] += 1

    def _watch(self, cam: str, w: int, h: int) -> DeskWatch | None:
        desk = self.desks.get(cam)
        if desk is None or len(desk) < 3:
            return None
        key = (w, h, desk.tobytes())
        old = self.watches.get(cam)
        if old is None or old[0] != key:
            old = self.watches[cam] = (key, DeskWatch(desk * [w, h]))
        return old[1]

    def close(self) -> None:
        self.stop.set()
        self.wake.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.drain()
        for w in self.writers.values():
            w.close()
