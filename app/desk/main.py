"""`desk` jarayoni: perception loglardan kassa sessiyalari va hodisalari.

Har kassa (`cameras.till` va rol bo'yicha, kamida bitta kassa kamerasi) uchun bitta `Desk`. Yangi
kassa uchun kod kerak emas: kameralari qo'shilib, stoli chizmada belgilansa o'zi paydo bo'ladi.

- Tugagan sessiya bazaga yoziladi, rasm va kliplar fonda (`app/desk/media.py`).
- Yuzi yangi (hali bazaga yozilmagan) mijoz uchun `vision` dan shaxs so'raladi
  (`app/vision/guests.py`): hodisasiz mehmon bazada qolmaydi.
- Ochiq sessiya yozuvlari o'chmasin: `recorder` uchun Redis `kassa3:recorder_pins`.
- Qayta ishga tushsa ochiq sessiya boshidan qayta o'qiladi (`<DATA_DIR>/desk/till-N.json`).

Ishga tushirish:  uv run python -m app.desk.main
"""

from __future__ import annotations

import contextlib
import json
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from app.desk import frames
from app.desk.candidates import shown
from app.desk.config import PINS_KEY, SETTINGS_KEY, SIDES, ZONE_NAMES, DeskSettings
from app.desk.desk import Desk, DeskSession
from app.desk.judge import active_weights
from app.desk.media import FIRST_TRY_S, MediaWorker, job_of, moment_times
from app.desk.plog import PlogTail, SideMerger, read_range
from app.logic.deskgeom import DeskGeometry
from app.logic.handclip import clip_times
from app.vision.guests import ask, resolved

PINS_TTL_S = 90
PIN_PAD_S = 30.0
LAG_PAD_S = 90.0  # log o'qish kechiksa ham oxirgi yozuvlar o'chmasin
LIVE_KEY = "kassa3:desk:"
TICK_S = 0.5
CONFIG_S = 20.0
GUEST_WAIT_S = 15.0
MAX_BACK_S = 2 * 3600.0  # qayta ishga tushganda shundan eskisi o'qilmaydi
ENTRY_LOOK_S = 1800.0  # kirish vaqti shuncha oldingacha qidiriladi


@dataclass
class TillConfig:
    till: int | None
    cams: dict[str, str]  # tomon -> kamera
    config: dict[str, Any]
    signature: str


def load_tills(db, cfg: DeskSettings) -> tuple[list[TillConfig], list[str]]:
    """(kassalar, umumiy kameralar): yoqilgan kameralar va chizmadagi zonalardan."""
    from sqlalchemy import select

    from app.storage.models import Camera, Zone

    cams = list(db.scalars(select(Camera).where(Camera.enabled.is_(True)).order_by(Camera.id)))
    zones: dict[str, list[dict]] = {}
    # bir turdagi zonalardan oxirgisi olinadi: qo'lda chizilgani avtomatikdan ustun
    for z in db.scalars(select(Zone).order_by(Zone.auto.desc(), Zone.id)):
        zones.setdefault(z.camera_id, []).append(
            {"purpose": z.purpose, "points": z.points, "auto": z.auto}
        )
    by: dict[int | None, dict[str, str]] = {}
    general = []
    for c in cams:
        if c.role.value in SIDES:
            by.setdefault(c.till, {}).setdefault(c.role.value, c.id)
        else:
            general.append(c.id)
    out = []
    for till, sides in sorted(by.items(), key=lambda x: (x[0] is None, x[0] or 0)):
        polygons: dict[str, dict] = {s: {} for s in SIDES}
        geometry = {}
        for side, cam in sides.items():
            for z in zones.get(cam, []):
                if z["purpose"] in ZONE_NAMES:
                    polygons[side][ZONE_NAMES[z["purpose"]]] = z["points"]
            if (g := DeskGeometry.from_zones(zones.get(cam, []))) is not None:
                geometry[side] = g
        config = {**cfg.model_dump(), "till": till, "zones": polygons}
        sign = json.dumps([config, sides], sort_keys=True, default=str)
        out.append(TillConfig(till, sides, {**config, "geometry": geometry}, sign))
    return out, general


@dataclass
class Waiting:
    """Mijoz shaxsi (vision dan) kutilayotgan sessiya."""

    session: DeskSession
    since: float


@dataclass
class Till:
    conf: TillConfig
    desk: Desk
    tails: dict[str, PlogTail]
    merger: SideMerger
    waiting: list[Waiting] = field(default_factory=list)
    asked: int = 0
    asked_desk: set[tuple] = field(default_factory=set)  # kadri so'ralgan stol hodisalari


class DeskProcess:
    def __init__(
        self,
        session_factory: Callable[[], Any],
        redis: Any,
        data_dir: Path,
        clock: Callable[[], float] = time.time,
        judge_root: Path | None = None,
        models: dict[str, str] | None = None,
        handclip: Any | None = None,
    ) -> None:
        self.Session = session_factory
        self.redis = redis
        self.data_dir = Path(data_dir)
        self.plog_root = self.data_dir / "plog"
        self.frames_root = frames.frames_root(self.data_dir)
        self.clock = clock
        self.judge_root = judge_root
        self.models = models or {}
        self.tills: dict[int | None, Till] = {}
        self.general: list[str] = []
        self.schedule: tuple[list, list] = ([], [])
        self.next_config = 0.0
        self.next_pins = 0.0
        self.media = MediaWorker(session_factory, self.data_dir, self.plog_root, self.frames_root,
                                 self._geometry, handclip=handclip, clock=clock)  # fmt: skip
        self.resumed = False

    # --- sozlash -----------------------------------------------------------------

    def _geometry(self, camera_id: str):
        for t in self.tills.values():
            for side, cam in t.conf.cams.items():
                if cam == camera_id:
                    return t.conf.config["geometry"].get(side)
        return None

    def off_hours(self, t: float) -> bool:
        from app.logic.schedule import is_work_time

        weekly, holidays = self.schedule
        if not weekly and not holidays:
            return False  # jadval kiritilmagan
        return not is_work_time(datetime.fromtimestamp(t), weekly, holidays)

    def reload(self) -> None:
        now = self.clock()
        if now < self.next_config:
            return
        self.next_config = now + CONFIG_S
        from app.storage.settings import get_setting
        from app.web.routes.schedule import load_schedule

        with self.Session() as db:
            cfg = get_setting(db, SETTINGS_KEY, DeskSettings)
            tills, self.general = load_tills(db, cfg)
            self.schedule = load_schedule(db)
        wanted = {t.till: t for t in tills}
        for key in [k for k in self.tills if k not in wanted]:
            self._finish_waiting(self.tills[key], force=True)
            del self.tills[key]
            logger.info("kassa {}: to'xtatildi", key)
        for key, conf in wanted.items():
            old = self.tills.get(key)
            if old is None:
                self.tills[key] = self._start(conf)
            elif (old.conf.signature != conf.signature and not old.waiting
                  and old.desk.machine.state == "idle"):  # fmt: skip
                # ochiq sessiya uzilmasin: sozlama u tugagach kuchga kiradi
                self.tills[key] = self._start(conf, since=old.desk.last_tc)
        if not self.resumed:
            self.resumed = True
            cams = {k: t.conf.cams for k, t in self.tills.items()}
            if n := self.media.resume(lambda till: cams.get(till, {})):
                logger.info("{} ta hodisaning rasm va klipi davom ettiriladi", n)

    def _state_file(self, till: int | None) -> Path:
        return self.data_dir / "desk" / f"till-{till if till is not None else 0}.json"

    def _start(self, conf: TillConfig, since: float | None = None) -> Till:
        now = self.clock()
        if since is None:
            since = now - 10.0
            with contextlib.suppress(Exception):
                saved = json.loads(self._state_file(conf.till).read_text())
                since = max(float(saved["from"]), now - MAX_BACK_S)
        weights = active_weights(self.judge_root) if self.judge_root else None
        desk = Desk(conf.config, self.off_hours, weights)
        tails = {s: PlogTail(self.plog_root / cam, since) for s, cam in conf.cams.items()}
        judge = f"judge {weights.version}" if weights else "judge og'irliklari yo'q"
        logger.info("kassa {}: {} ({})", conf.till, ", ".join(conf.cams.values()), judge)
        return Till(conf, desk, tails, SideMerger())

    # --- har sikl ------------------------------------------------------------------

    def tick(self) -> None:
        self.reload()
        for key, t in list(self.tills.items()):
            try:
                self._till(t)
            except Exception as e:  # noqa: BLE001 - bitta kassa qolganlarini to'xtatmasin
                logger.exception("kassa {} xatosi: {}", key, e)
        self._pins()
        self.media.tick()

    def _till(self, t: Till) -> None:
        now = self.clock()
        for side, tail in t.tails.items():
            t.merger.push(side, tail.read(now))
        for tc, side, record in t.merger.ready():
            t.desk.observe(tc, side, record)
        self._ask_frames(t)
        for s in t.desk.finished:
            t.waiting.append(Waiting(s, now))
            pid = s.customer.pid
            if pid is not None and pid < 0:
                ask(self.redis, pid)
        t.desk.finished = []
        self._finish_waiting(t)
        self._strangers(t)
        self._save_state(t)
        if self.redis is not None:
            with contextlib.suppress(Exception):
                self.redis.set(f"{LIVE_KEY}{t.conf.till}", json.dumps(t.desk.snapshot()), ex=10)

    def _ask_frames(self, t: Till) -> None:
        """Yangi topilgan hodisalar kadrlarini vision xotirasidan so'rash (u 25 s saqlaydi)."""
        watch = t.desk.watch
        # faqat ko'rsatilishi mumkin bo'lganlar (kassirning qo'ygani va olgani panelda rasmsiz)
        desk = [
            e
            for e in watch.found_desk + watch.found_cross
            if t.desk.off or e["kind"] == "desk_cross" or shown(e["kind"], e["to_role"])
        ]
        meets = watch.found_meets
        t.asked = min(t.asked, len(meets))
        # ikki ro'yxat alohida o'sadi: tartib raqami bo'yicha emas, hodisaning o'zi bo'yicha
        new = {(e["kind"], e["start"], e["end"], tuple(e["views"])): e for e in desk}
        fresh = [e for key, e in new.items() if key not in t.asked_desk]
        times = [x for m in meets[t.asked:]
                 for x in moment_times(m.start, m.end) + clip_times(m.start, m.end)]  # fmt: skip
        times += [x for e in fresh for x in moment_times(e["start"], e["end"])]
        t.asked, t.asked_desk = len(meets), set(new)
        if times and self.redis is not None:
            for cam in t.conf.cams.values():
                with contextlib.suppress(Exception):
                    frames.request(self.redis, cam, times)

    def _finish_waiting(self, t: Till, force: bool = False) -> None:
        now = self.clock()
        left = []
        for w in t.waiting:
            pid = w.session.customer.pid
            if pid is not None and pid < 0:
                real = resolved(self.redis, pid)
                if real is None and not force and now - w.since < GUEST_WAIT_S:
                    left.append(w)
                    continue
                pid = real
            try:
                self._save(t, w.session, pid)
            except Exception as e:  # noqa: BLE001 - baza uzilsa keyingi siklda
                logger.exception("sessiya yozilmadi: {}", e)
                if not force:
                    left.append(w)
        t.waiting = left

    def _save(self, t: Till, s: DeskSession, pid: int | None) -> None:
        from app.desk.store import save
        from app.storage.models import Event

        entered, gone = self._entry(s)
        # admin vaqtinchalik mehmonni xodim qilgan bo'lishi mumkin
        if s.cashier_pid is not None and s.cashier_pid < 0:
            s.cashier_pid = resolved(self.redis, s.cashier_pid)
        for m in s.moments:
            if m.giver_pid is not None and m.giver_pid < 0:
                m.giver_pid = resolved(self.redis, m.giver_pid)
        with self.Session() as db:
            saved = save(db, s, t.conf.cams, pid, entered, gone, self.models)
            jobs = []
            for eid in saved.event_ids:
                jobs.append(job_of(db.get(Event, eid), t.conf.cams, self.clock() + FIRST_TRY_S))
            db.commit()
        if saved.session_id is not None or saved.event_ids:
            logger.info("kassa {}: sessiya S{}, {} hodisa", t.conf.till, saved.session_id,
                        len(saved.event_ids))  # fmt: skip
        for job in jobs:
            self.media.add(job)
        if saved.notify:  # xodimning ishdan tashqari harakati: sessiyasiz, alohida xabar
            from app.notify.messages import notify_event

            with self.Session() as db:
                for eid in saved.notify:
                    notify_event(db, db.get(Event, eid))
                db.commit()

    def _entry(self, s: DeskSession) -> tuple[float | None, float | None]:
        """Xonaga kirgan va chiqqan vaqti: umumiy kamera logida shu tashrif ko'ringan payt."""
        sids = s.customer.sids
        if not sids or not self.general:
            return None, None
        now = self.clock()
        seen = []
        for cam in self.general:
            lo, hi = s.start - ENTRY_LOOK_S, min(now, s.end + ENTRY_LOOK_S)
            for rec in read_range(self.plog_root / cam, lo, hi):
                run = rec.get("run") or ""
                if any((run, (p.get("who") or {}).get("sid")) in sids
                       for p in rec.get("people") or []):  # fmt: skip
                    seen.append(float(rec.get("tc") or rec["t"]))
        if not seen:
            return None, None
        # hali xonada bo'lsa chiqish vaqti noma'lum
        return min(seen), (max(seen) if now - max(seen) > 20 else None)

    def _strangers(self, t: Till) -> None:
        from app.desk.store import save_stranger
        from app.notify.messages import notify_event

        for x in t.desk.strangers:
            cam = t.conf.cams.get("cashier") or next(iter(t.conf.cams.values()))
            with self.Session() as db:
                if x.pid < 0:
                    x.pid = resolved(self.redis, x.pid) or x.pid
                e = save_stranger(db, x, cam)
                if e is not None:
                    e.image_path = self._stranger_image(cam, x.at)
                    notify_event(db, e)
                db.commit()
        t.desk.strangers = []

    def _stranger_image(self, cam: str, t: float) -> str | None:
        import shutil
        import uuid

        hit = frames.nearest(self.frames_root, cam, t, gap_s=60.0)
        if hit is None:
            return None
        day = datetime.fromtimestamp(t).strftime("%Y-%m-%d")
        out = self.data_dir / "events" / day / f"{uuid.uuid4().hex[:12]}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hit[1], out)
        return str(out)

    # --- holat -----------------------------------------------------------------------

    def _open_from(self, t: Till) -> float | None:
        starts = [w.session.start for w in t.waiting]
        if t.desk.active_since is not None:
            starts.append(t.desk.active_since)
        return min(starts) if starts else None

    def _save_state(self, t: Till) -> None:
        last = t.desk.last_tc
        if last is None:
            return
        start = self._open_from(t)
        pre = float(t.conf.config.get("preroll_s", 10.0)) + 5.0
        since = (start if start is not None else last) - pre
        path = self._state_file(t.conf.till)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps({"from": since}))
        tmp.replace(path)

    def _pins(self) -> None:
        """Recorder o'chirmaydigan oraliqlar: ochiq sessiyalar va hali o'qilmagan loglar."""
        now = self.clock()
        if now < self.next_pins or self.redis is None:
            return
        self.next_pins = now + 2.0
        pins = [[now - LAG_PAD_S, None]]
        for t in self.tills.values():
            start = self._open_from(t)
            if start is not None:
                pins.append([start - PIN_PAD_S, None])
            if t.desk.last_tc is not None and now - t.desk.last_tc > LAG_PAD_S:
                pins.append([t.desk.last_tc - PIN_PAD_S, None])
        for j in self.media.jobs:
            pins.append([j.start - PIN_PAD_S, j.end + PIN_PAD_S])
        with contextlib.suppress(Exception):
            self.redis.set(PINS_KEY, json.dumps({"at": now, "pins": pins}), ex=PINS_TTL_S)


def main() -> None:  # pragma: no cover - systemd orqali ishlaydi
    from app.config import get_settings
    from app.log import setup_logging
    from app.storage.db import SessionLocal
    from app.vision import registry
    from app.vision.models import MODELS_DIR
    from app.web.security import get_redis

    setup_logging("desk")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    models = {}
    with contextlib.suppress(Exception):
        models = registry.active_versions(registry.load())
    from app.vision.handclip import load_active

    proc = DeskProcess(SessionLocal, get_redis(), get_settings().data_dir,
                       judge_root=MODELS_DIR / "judge", models=models,
                       handclip=load_active())  # fmt: skip
    logger.info("desk ishga tushdi")
    while not stop.is_set():
        try:
            proc.tick()
        except Exception as e:  # noqa: BLE001 - baza yoki Redis uzilsa ham davom etadi
            logger.exception("desk xatosi: {}", e)
            stop.wait(5)
        stop.wait(TICK_S)


if __name__ == "__main__":
    main()
