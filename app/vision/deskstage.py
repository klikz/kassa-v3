"""`vision` ichidagi stol hodisalari (4-bosqich) va ikki bosqichli tekshiruv (T4.5).

1-bosqich: `app/logic/desk.py` qoidalari har kassa kamerasida; ikki kamera hodisalari
birlashtiriladi (rollar kelishmasa NOANIQ). Hodisa `pending` holatda yoziladi.
2-bosqich (fon oqimida): oxirgi 5 s kadrlar (xotirada, JPEG) va qo'llar tarixi bo'yicha qayta
tekshiruv (`Verifier`). Natija `stage2_result` ga, holat `confirmed` yoki `rejected`; ikkala
natija saqlanadi. Telegram faqat tasdiqlangan hodisaga (stoldan olishda faqat xodim bo'lmasa).
Hodisa tugagach ikkala kassa kamerasi yozuvidan klip kesiladi (segment yopilishini kutib).
Og'irroq model (qo'l harakati klassifikatori T5.3, pul detektori T5.2) `Verifier` interfeysi
orqali ulanadi (`app/vision/handaction.py`); u hodisa turini o'zgartirsa holat `changed`.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

import cv2
import numpy as np
from loguru import logger

from app.logic.desk import (
    DeskEvent,
    DeskGeometry,
    DeskSettings,
    DeskTracker,
    Person,
    fuse,
)

CASH_ROLES = ("cashier", "customer")
STAFF_ROLES = {"kassir", "kassa_xodimi"}
SEVERITY = {"desk_cross": 3, "desk_take": 2, "desk_put": 1, "hand_contact": 2,
            "money_transfer": 3}  # fmt: skip
BUFFER_S = 5.0


@dataclass
class FrameBuffer:
    """Oxirgi `BUFFER_S` soniya kadrlari (JPEG, eni 1280, 10 kadr/s gacha) va qo'llar holati."""

    frames: deque = field(default_factory=lambda: deque(maxlen=int(BUFFER_S * 10) + 30))
    last: float = 0.0

    def push(self, ts: float, frame: np.ndarray, info: dict[str, Any]) -> None:
        if ts - self.last < 0.1:
            return
        self.last = ts
        k = min(1.0, 1280 / frame.shape[1])
        img = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            self.frames.append((ts, jpg.tobytes(), info))

    def window(self, start: float, end: float) -> list[tuple[float, bytes, dict]]:
        return [f for f in self.frames if start <= f[0] <= end]


class Verifier(Protocol):
    name: str

    def verify(self, ev: DeskEvent, history: dict[str, list[tuple[float, bytes, dict]]],
               cfg: DeskSettings) -> dict[str, Any]: ...  # fmt: skip


class ConsistencyVerifier:
    """Model tayyor bo'lguncha: hodisa sharti oynadagi kadrlarning yetarli qismida bajarilganmi.
    Stoldan olishda: oldin/keyin kadrlarini to'liqroq o'lchamda qayta solishtirish."""

    name = "consistency-v1"

    def verify(self, ev, history, cfg) -> dict[str, Any]:
        frames = [f for fs in history.values() for f in fs]
        if not frames:
            return {"verdict": "unknown", "score": ev.confidence, "frames": 0}
        if ev.kind == "hand_contact":
            hits = [f[2].get("contact", False) for f in frames if ev.start - 0.1 <= f[0] <= ev.end]
        elif ev.kind == "desk_cross":
            hits = [f[2].get("cross", False) for f in frames if ev.start - 0.1 <= f[0] <= ev.end]
        else:  # desk_take / desk_put: qo'lsiz kadrlar oldin va keyin bor-yo'qligi
            before = [f for f in frames if f[0] < ev.start and not f[2].get("hands", False)]
            after = [f for f in frames if f[0] > ev.end - 0.3 and not f[2].get("hands", False)]
            hits = [bool(before), bool(after)]
        ratio = sum(hits) / max(len(hits), 1)
        verdict = "confirmed" if ratio >= 0.5 else "rejected"
        return {"verdict": verdict, "score": round(ratio, 3), "frames": len(hits)}


@dataclass
class Job:
    event_id: int
    ev: DeskEvent
    cams: list[str]
    history: dict[str, list[tuple[float, bytes, dict]]]
    notify: bool
    clip_due: float
    clip_tries: int = 0


class DeskStage:
    def __init__(
        self,
        session_factory: Callable[[], Any] | None,
        roles: dict[str, str] | None = None,
        verifier: Verifier | None = None,
        cfg: DeskSettings | None = None,
        background: bool = True,
        models: dict[str, str] | None = None,
        capture: bool = True,
    ) -> None:
        self.Session = session_factory
        self.models = models or {}
        self.roles = roles or {}
        self.verifier = verifier or ConsistencyVerifier()
        self.cfg = cfg or DeskSettings()
        self.trackers: dict[str, DeskTracker] = {}
        from app.logic.accuracy import EventThresholds

        self.thresholds = EventThresholds()
        from app.logic.confcal import Calibration

        self.calibration = Calibration()
        self.buffers: dict[str, FrameBuffer] = {}
        self.pending: dict[str, list[DeskEvent]] = {}
        self.loaded = -1e9
        self.tills: dict[str, int | None] = {}
        self.jobs: queue.Queue[Job] = queue.Queue()
        self.clip_jobs: list[Job] = []
        self.stats = {"events": 0, "confirmed": 0, "rejected": 0}
        self.background = background
        self.capture = capture
        if background:
            threading.Thread(target=self._worker, daemon=True, name="desk-stage2").start()

    # --- sozlash ----------------------------------------------------------------------

    def reload(self, now: float) -> None:
        if self.Session is None or now - self.loaded < 60:
            return
        self.loaded = now
        from sqlalchemy import select

        from app.logic.accuracy import THRESHOLDS_KEY, EventThresholds
        from app.logic.confcal import SETTINGS_KEY as CAL_KEY
        from app.logic.confcal import Calibration
        from app.logic.desk import SETTINGS_KEY
        from app.storage.models import Camera, Zone
        from app.storage.settings import get_setting

        try:
            with self.Session() as db:
                self.cfg = get_setting(db, SETTINGS_KEY, DeskSettings)
                self.thresholds = get_setting(db, THRESHOLDS_KEY, EventThresholds)
                self.calibration = get_setting(db, CAL_KEY, Calibration)
                cams = {c.id: c for c in db.scalars(select(Camera))}
                zones: dict[str, list[dict]] = {}
                for z in db.scalars(select(Zone)):
                    zones.setdefault(z.camera_id, []).append(
                        {"purpose": z.purpose, "points": z.points}
                    )
        except Exception as e:  # noqa: BLE001
            logger.warning("stol zonalari o'qilmadi: {}", e)
            return
        for cid, cam in cams.items():
            self.roles[cid] = cam.role.value
            self.tills[cid] = cam.till
            if cam.role.value not in CASH_ROLES:
                continue
            g = DeskGeometry.from_zones(zones.get(cid, []))
            if g is None:
                self.trackers.pop(cid, None)
                continue
            old = self.trackers.get(cid)
            if old is None or not np.array_equal(old.g.desk, g.desk):
                self.trackers[cid] = DeskTracker(cid, g, self.cfg)
            else:
                old.cfg = self.cfg
        if hasattr(self.verifier, "set_geometry"):  # pul detektori stol kesimi uchun
            self.verifier.set_geometry({c: t.g.desk for c, t in self.trackers.items()})

    # --- har sikl -----------------------------------------------------------------------

    def _people(self, frame: np.ndarray, tracks: list, kps) -> list[Person]:
        h, w = frame.shape[:2]
        out = []
        for t in tracks:
            if t.det_index < 0 or kps is None or t.det_index >= len(kps):
                continue
            k = np.array(kps[t.det_index], np.float64)
            k[:, 0] /= w
            k[:, 1] /= h
            box = np.array(t.box[:4], np.float64) / [w, h, w, h]
            p = t.data.get("person") or {}
            s = t.data.get("session") or {}
            out.append(Person(t.id, k, box, staff=p.get("role") in STAFF_ROLES,
                              person_id=p.get("person_id"), session_id=s.get("id")))  # fmt: skip
        return out

    def process(self, items: list[tuple[str, np.ndarray, list, Any]], ts: float) -> None:
        self.reload(time.monotonic())
        if not self.trackers:
            return
        for cam, frame, tracks, kps in items:
            tr = self.trackers.get(cam)
            if tr is None:
                continue
            people = self._people(frame, tracks, kps)
            evs = tr.update(people, ts, frame)
            hs = tr.hands(people)
            on = [h for h in hs if h.on_desk]
            contact = any(ts - c.last < 0.11 for c in tr.contacts.values())
            info = {"hands": bool(on), "contact": contact, "cross": bool(tr.cross_since),
                    # qo'l harakati modeli (T5.3) uchun: (trek, rol, nuqtalar kadrga nisbiy)
                    "people": [(p.track_id, tr.roles.get(p.track_id), p.kps.astype(np.float32))
                               for p in people]}  # fmt: skip
            self.buffers.setdefault(cam, FrameBuffer()).push(ts, frame, info)
            if evs:
                self.pending.setdefault(cam, []).extend(evs)
        self._flush(ts)

    def _flush(self, ts: float, force: bool = False) -> None:
        """1 s kutib (ikkinchi kamera ham ko'rishi uchun) birlashtiradi va yozadi."""
        ready = {c: [e for e in es if force or ts - e.end >= 1.0] for c, es in self.pending.items()}
        if not any(ready.values()):
            return
        for c in ready:
            self.pending[c] = [e for e in self.pending[c] if e not in ready[c]]
        for ev, cams, ambiguous in fuse(ready):
            self._emit(ev, cams, ambiguous, ts)

    # --- yozish -------------------------------------------------------------------------

    def _emit(self, ev: DeskEvent, cams: list[str], ambiguous: bool, ts: float) -> None:
        self.stats["events"] += 1
        # kalibrlangan ishonch (T5.5); xom qiymat ham saqlanadi
        ev.data["raw_confidence"] = ev.confidence
        ev.confidence = round(self.calibration.apply(ev.kind, ev.confidence), 3)
        logger.info("Stol hodisasi: {} ({}, {:.0%}){}", ev.kind, "+".join(cams), ev.confidence,
                    " NOANIQ" if ambiguous else "")  # fmt: skip
        history = {c: self.buffers[c].window(ev.start - BUFFER_S, ts) for c in self.trackers
                   if c in self.buffers}  # fmt: skip
        owner = next((p for p in ev.persons if p.get("role") == "customer"), None) or (
            ev.persons[0] if ev.persons else None
        )
        notify = True  # stoldan olish/qo'yish faqat mijoz uchun hosil bo'ladi (desk.py)
        event_id = self._write(ev, cams, ambiguous, owner, history)
        job = Job(event_id, ev, cams, history, notify, clip_due=time.time() + 5)
        if self.background:
            self.jobs.put(job)
        else:
            self._stage2(job)

    def _write(self, ev, cams, ambiguous, owner, history) -> int:
        if self.Session is None:
            return 0
        from app.config import get_settings
        from app.storage.models import Event, EventStatus, EventType

        image = None
        frames = history.get(cams[0]) or []
        mid = (ev.start + ev.end) / 2
        if frames:
            f = min(frames, key=lambda x: abs(x[0] - mid))
            d = get_settings().data_dir / "events" / datetime.now().strftime("%Y-%m-%d")
            d.mkdir(parents=True, exist_ok=True)
            image = str(d / f"{uuid.uuid4().hex[:12]}.jpg")
            with open(image, "wb") as fh:
                fh.write(f[1])
        methods = ["NOANIQ"] if ambiguous else None
        with self.Session() as db:
            e = Event(
                type=EventType(ev.kind), at=datetime.fromtimestamp(ev.start, UTC),
                ended_at=datetime.fromtimestamp(ev.end, UTC), camera_id=cams[0],
                till=self.tills.get(cams[0]), status=EventStatus.pending,
                session_id=owner.get("session_id") if owner else None,
                person_id=owner.get("person_id") if owner else None,
                candidate_session_ids=[p["session_id"] for p in ev.persons
                                       if p.get("session_id")] or None,
                owner_unknown=owner is None or owner.get("role") is None or ambiguous,
                methods=methods, confidence=ev.confidence, severity=SEVERITY.get(ev.kind, 1),
                image_path=image,
                data={"persons": ev.persons, "cameras": cams, "ambiguous": ambiguous, **ev.data,
                      "models": self.models},
            )  # fmt: skip
            db.add(e)
            db.commit()
            return e.id

    # --- 2-bosqich va kliplar (fon oqimi) ---------------------------------------------------

    def _worker(self) -> None:
        while True:
            try:
                job = self.jobs.get(timeout=5)
                self._stage2(job)
            except queue.Empty:
                pass
            except Exception as e:  # noqa: BLE001
                logger.exception("2-bosqich xatosi: {}", e)
            self._clips()

    def _stage2(self, job: Job) -> None:
        res = self.verifier.verify(job.ev, job.history, self.cfg)
        res = {"verifier": self.verifier.name, "stage1_confidence": job.ev.confidence, **res}
        thr = self.thresholds.get(job.ev.kind, job.cams[0])
        if res["verdict"] != "rejected" and job.ev.confidence < thr:
            res["verdict"], res["reason"] = "rejected", f"chegara {thr:.2f} dan past"
        self.stats[res["verdict"]] = self.stats.get(res["verdict"], 0) + 1
        self.clip_jobs.append(job)
        if self.Session is None or not job.event_id:
            return
        if job.ev.kind == "hand_contact" and self.capture:
            # o'qitish uchun rasm namunasi (admin /labeling da belgilaydi)
            from app.vision.labelcapture import capture_hand

            try:
                capture_hand(self.Session, job.event_id, job.ev, job.history, res)
            except Exception as e:  # noqa: BLE001 - namuna saqlanmasa ham hodisa yoziladi
                logger.warning("rasm namunasi saqlanmadi: {}", e)
        from app.notify.messages import notify_event
        from app.storage.models import Event, EventStatus, EventType

        with self.Session() as db:
            e = db.get(Event, job.event_id)
            if e is None:
                return
            e.stage2_result = res
            if res["verdict"] == "rejected":
                e.status = EventStatus.rejected
            elif res.get("type") and res["type"] != e.type.value:
                # model hodisa turini aniqladi (masalan qo'l kontakti -> pul berish)
                e.stage2_result = {**res, "stage1_type": e.type.value}
                e.type = EventType(res["type"])
                e.severity = max(e.severity, SEVERITY.get(res["type"], 1))
                e.status = EventStatus.changed
                if job.notify:
                    notify_event(db, e)
            else:
                e.status = EventStatus.confirmed
                if job.notify:
                    notify_event(db, e)
            db.commit()

    def _clips(self) -> None:
        if self.Session is None or not self.clip_jobs:
            return
        from app.capture.recorder import cut_clip
        from app.config import get_settings
        from app.storage.models import Event

        now = time.time()
        root = get_settings().data_dir
        for job in list(self.clip_jobs):
            if now < job.clip_due:
                continue
            start = datetime.fromtimestamp(job.ev.start - 3).replace(tzinfo=None)
            end = datetime.fromtimestamp(job.ev.end + 2).replace(tzinfo=None)
            clips = {}
            for cam in self.trackers:  # ikkala kassa kamerasi
                out = (
                    root
                    / "clips"
                    / datetime.now().strftime("%Y-%m-%d")
                    / (f"{job.event_id}_{cam}.mp4")
                )
                # segment hali yopilmagan bo'lishi mumkin: keyinroq qayta uriniladi
                with contextlib.suppress(Exception):
                    clips[cam] = str(cut_clip(root / "recordings" / cam, start, end, out))
            job.clip_tries += 1
            if len(clips) == len(self.trackers) or job.clip_tries >= 12:
                self.clip_jobs.remove(job)
                if clips:
                    with self.Session() as db:
                        e = db.get(Event, job.event_id)
                        if e is not None:
                            e.clip_path = clips.get(job.cams[0]) or next(iter(clips.values()))
                            e.data = {**(e.data or {}), "clips": clips}
                            db.commit()
            else:
                job.clip_due = now + 15  # segment yopilishini kutish
