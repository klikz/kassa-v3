"""`vision` ichidagi stol hodisalari (4-bosqich) va ikki bosqichli tekshiruv (T4.5).

1-bosqich: `app/logic/desk.py` qoidalari har kassa kamerasida; ikki kamera hodisalari
birlashtiriladi (rollar kelishmasa NOANIQ). Hodisa `pending` holatda yoziladi.
2-bosqich (fon oqimida): oxirgi 5 s kadrlar (xotirada, JPEG) va qo'llar tarixi bo'yicha qayta
tekshiruv (`Verifier`). Natija `stage2_result` ga, holat `confirmed` yoki `rejected`; ikkala
natija saqlanadi. Telegram faqat tasdiqlangan hodisaga (stoldan olishda faqat xodim bo'lmasa).
Sessiya ham faqat tasdiqlangan hodisada yaratiladi (`activator` = `SessionStage.activate`),
xabardan oldin; rad etilgan hodisa sessiya ochmaydi. Sessiyani faqat kassir bilan qo'l
kontakti, kassirdan boshqa odam stoldan olgani yoki stolga qo'ygani va kassir tomonidan narsa
olish ochadi (`desk.session_customers`). Kassir-mijoz bo'lmagan qo'l kontakti (ikki kassir)
yozilmaydi: kassirning o'z harakati. Ishdan tashqari vaqtda (`after_hours`) esa hamma hodisa,
kassirning o'zinikini ham, yoziladi va yuboriladi (sessiyasiz bo'lsa alohida xabar).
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

from app.logic import focus
from app.logic.desk import (
    CONFIRM_WAIT_S,
    MERGE_S,
    DeskEvent,
    DeskGeometry,
    DeskSettings,
    DeskTracker,
    Person,
    angle_only,
    combine,
    group_views,
    merge_into,
    session_customers,
    with_cashier,
)
from app.logic.deskwatch import direction_score

CASH_ROLES = ("cashier", "customer")
STAFF_ROLES = {"kassir", "kassa_xodimi"}
TRUSTED = {"YUZ", "SESSIYA", "TANA"}  # hodisaga shaxs shu usullar bilan yoziladi
SEVERITY = {"desk_cross": 3, "desk_take": 2, "desk_put": 1, "hand_contact": 2,
            "money_transfer": 3}  # fmt: skip
DIRECTION_FLIP = 0.15  # 2-bosqich yo'nalishni shundan kuchli teskari bahoda almashtiradi
CROSS_REACH_BOX = 0.08  # kassir tomoniga o'tishda qo'l yetgan joy atrofi (kadr ulushi)
BUFFER_S = 5.0
KEEP_S = BUFFER_S + CONFIRM_WAIT_S + 2  # ikkinchi kamera kutilganda ham hodisa oldi kadrlari qoladi


@dataclass
class FrameBuffer:
    """Oxirgi `BUFFER_S` soniya kadrlari (JPEG, eni 1280, 10 kadr/s gacha) va qo'llar holati."""

    frames: deque = field(default_factory=lambda: deque(maxlen=int(KEEP_S * 10) + 30))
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
        if ev.kind in ("hand_contact", "desk_cross"):
            # belgi faqat hodisani ko'rgan kameralarda bor: ikkinchi kamera (qo'llar u yerda
            # stoldan tashqarida) ulushni tushirmasin
            seen = ev.data.get("cameras")
            own = [f for c, fs in history.items() if not seen or c in seen for f in fs] or frames
            key = "contact" if ev.kind == "hand_contact" else "cross"
            hits = [f[2].get(key, False) for f in own if ev.start - 0.1 <= f[0] <= ev.end]
        else:  # desk_take / desk_put: qo'lsiz kadrlar oldin va keyin bor-yo'qligi
            before = [f for f in frames if f[0] < ev.start and not f[2].get("hands", False)]
            after = [f for f in frames if f[0] > ev.end - 0.3 and not f[2].get("hands", False)]
            hits = [bool(before), bool(after)]
        ratio = sum(hits) / max(len(hits), 1)
        verdict = "confirmed" if ratio >= 0.5 else "rejected"
        res = {"verdict": verdict, "score": round(ratio, 3), "frames": len(hits)}
        if ev.kind in ("desk_take", "desk_put") and verdict == "confirmed":
            self._direction(ev, history, res)
        elif ev.kind == "desk_cross":
            self._cross_item(ev, history, res)
        return res

    @staticmethod
    def _before_after(ev, history, box) -> tuple[np.ndarray, np.ndarray] | None:
        """Hodisadan oldingi va keyingi qo'lsiz kadrlardan `box` (kadr ulushi) kesimlari."""
        frames = history.get(ev.data.get("camera")) or next(iter(history.values()), [])
        before = [f for f in frames if f[0] < ev.start and not f[2].get("hands", False)]
        after = [f for f in frames if f[0] > ev.end - 0.3 and not f[2].get("hands", False)]
        if not before or not after:
            return None
        crops = []
        for f in (before[-1], after[-1]):
            img = cv2.imdecode(np.frombuffer(f[1], np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
            h, w = img.shape
            x1, y1 = int(max(0.0, box[0]) * w), int(max(0.0, box[1]) * h)
            x2, y2 = int(min(1.0, box[2]) * w), int(min(1.0, box[3]) * h)
            if x2 - x1 < 4 or y2 - y1 < 4:
                return None
            crops.append(cv2.GaussianBlur(img[y1:y2, x1:x2], (3, 3), 0))
        return crops[0], crops[1]

    def _cross_item(self, ev, history, res: dict[str, Any]) -> None:
        """Mijoz qo'li yetgan joy (kassir tomoni): oldin narsa bo'lib, keyin yo'qolganmi.
        Yo'qolgan bo'lsa bu kuchli dalil: kadrlar ulushi kam bo'lsa ham tasdiqlanadi."""
        reach = ev.data.get("reach")
        if not reach:
            return
        r = CROSS_REACH_BOX
        pair = self._before_after(ev, history, [reach[0] - r, reach[1] - r,
                                                reach[0] + r, reach[1] + r])  # fmt: skip
        if pair is None:
            return
        score = direction_score(pair[1], pair[0])
        res["cross_check"] = round(score, 3)
        if score <= -DIRECTION_FLIP:
            res["item_taken"] = True
            if res["verdict"] == "rejected":
                res["verdict"] = "confirmed"
                res["reason"] = "kassir tomonidan narsa olingan (oldin/keyin kesimlari)"

    @staticmethod
    def _direction(ev, history, res: dict[str, Any]) -> None:
        """Yo'nalishni to'liqroq o'lchamdagi oldin / keyin kesimlari bilan qayta tekshirish:
        aniq teskari chiqsa tur almashadi (olish <-> qo'yish)."""
        box = ev.data.get("box")
        if not box:
            return
        bw, bh = box[2] - box[0], box[3] - box[1]
        pair = ConsistencyVerifier._before_after(ev, history, [
            box[0] - 0.2 * bw, box[1] - 0.2 * bh, box[2] + 0.2 * bw, box[3] + 0.2 * bh])
        if pair is None:
            return
        score = direction_score(pair[1], pair[0])
        res["direction_check"] = round(score, 3)
        want = 1 if ev.kind == "desk_put" else -1
        if score * want < 0 and abs(score) >= DIRECTION_FLIP:
            res["type"] = "desk_take" if ev.kind == "desk_put" else "desk_put"
            res["reason"] = ("oldin/keyin kesimlari: narsa "
                             + ("ketgan" if score < 0 else "paydo bo'lgan"))  # fmt: skip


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
        activator: Callable[[list[int], float], dict[int, int]] | None = None,
        after_hours: Callable[[], bool] | None = None,
    ) -> None:
        self.Session = session_factory
        self.activator = activator
        # ishdan tashqari vaqtmi (`AfterHoursStage`): unda kassirning o'z harakati ham yoziladi
        self.after_hours = after_hours or (lambda: False)
        self.models = models or {}
        self.roles = roles or {}
        # qo'l uchrashuvi turga (pul / qo'l berish / narsa) ajratilmaydi va rad etilmaydi:
        # har uchrashuv umumiy `hand_contact` bo'lib yoziladi. Tur ajratish kerak bo'lsa True.
        self.classify_hands = False
        self.verifier = verifier or ConsistencyVerifier()
        self.cfg = cfg or DeskSettings()
        self.trackers: dict[str, DeskTracker] = {}
        from app.logic.accuracy import EventThresholds

        self.thresholds = EventThresholds()
        from app.logic.confcal import Calibration

        self.calibration = Calibration()
        from app.logic.handmotion import MotionWeights

        self.motion = MotionWeights()
        self.buffers: dict[str, FrameBuffer] = {}
        self.pending: dict[str, list[DeskEvent]] = {}
        self.loaded = -1e9
        self.tills: dict[str, int | None] = {}
        self.jobs: queue.Queue[Job] = queue.Queue()
        self.clip_jobs: list[Job] = []
        self.stats = {"events": 0, "confirmed": 0, "rejected": 0}
        self.background = background
        self.capture = capture
        # qayta o'ynatish tekshiruvi (`tools/replay_check.py`): har hodisa 2-bosqichdan keyin
        self.report: Callable[[dict[str, Any]], None] | None = None
        self.t0: float | None = None  # birinchi kadr vaqti (video boshi)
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
                from app.logic.handmotion import SETTINGS_KEY as MOTION_KEY
                from app.logic.handmotion import MotionWeights

                self.motion = get_setting(db, MOTION_KEY, MotionWeights)
                cams = {c.id: c for c in db.scalars(select(Camera))}
                zones: dict[str, list[dict]] = {}
                # bir turdagi zonalardan oxirgisi olinadi: qo'lda chizilgani avtomatikdan ustun
                for z in db.scalars(select(Zone).order_by(Zone.auto.desc(), Zone.id)):
                    zones.setdefault(z.camera_id, []).append(
                        {"purpose": z.purpose, "points": z.points, "auto": z.auto}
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

    def _people(self, frame: np.ndarray, tracks: list, kps, cam: str = "") -> list[Person]:
        h, w = frame.shape[:2]
        out = []
        for t in tracks:
            waiting = t.data.get("waiting")  # kutayotganlar stol hodisalariga kirmaydi
            if waiting or t.det_index < 0 or kps is None or t.det_index >= len(kps):
                continue
            k = np.array(kps[t.det_index], np.float64)
            k[:, 0] /= w
            k[:, 1] /= h
            box = np.array(t.box[:4], np.float64) / [w, h, w, h]
            p = t.data.get("person") or {}
            s = t.data.get("session") or {}
            # hodisa shaxsi faqat yuz yoki sessiya bo'yicha (kiyim/pol taxmini emas)
            pid = p.get("person_id") if p.get("method") in TRUSTED else None
            out.append(Person(t.id, k, box, staff=p.get("role") in STAFF_ROLES,
                              person_id=pid, session_id=s.get("id"),
                              sid=s.get("sid"), **self._floor_side(cam, t)))  # fmt: skip
        return out

    def _floor_side(self, cam: str, t) -> dict[str, Any]:
        """Pol xaritasi bo'yicha shu kamera kassasi stolining qaysi tomonida (`FloorStage`)."""
        f = t.data.get("floor")
        if not f:
            return {}
        d = f.get("desk")
        till = self.tills.get(cam)
        if not d or (till is not None and d.get("till") != till):
            return {"floored": True}
        return {"floored": True, "floor_side": d.get("side"), "floor_edge": d.get("edge_m")}

    def process(self, items: list[tuple[str, np.ndarray, list, Any]], ts: float) -> None:
        if self.t0 is None:
            self.t0 = ts
        self.reload(time.monotonic())
        if not self.trackers:
            return
        off_hours = self.after_hours()
        for cam, frame, tracks, kps in items:
            tr = self.trackers.get(cam)
            if tr is None:
                continue
            tr.record_all = off_hours
            people = self._people(frame, tracks, kps, cam)
            evs = tr.update(people, ts, frame)
            hs = tr.hands(people)
            on = [h for h in hs if h.on_desk]
            contact = any(ts - c.last < 0.11 for c in tr.contacts.values())
            info = {"hands": bool(on), "contact": contact,
                    "cross": any(ts - c.last < 0.11 for c in tr.cross.values()),
                    "aspect": frame.shape[1] / frame.shape[0],
                    # qo'l harakati modeli (T5.3) uchun: (trek, rol, nuqtalar kadrga nisbiy)
                    "people": [(p.track_id, tr.roles.get(p.track_id), p.kps.astype(np.float32))
                               for p in people]}  # fmt: skip
            self.buffers.setdefault(cam, FrameBuffer()).push(ts, frame, info)
            pend = self.pending.setdefault(cam, [])
            for e in evs:
                if not merge_into(pend, e):
                    pend.append(e)
        self._flush(ts)

    def _flush(self, ts: float, force: bool = False) -> None:
        """Hodisa ikkinchi kamera ham ko'rishini kutadi (cv_grok `CONFIRM_WAIT_S`): ikkala kassa
        kamerasi ko'rsa darhol, aks holda `CONFIRM_WAIT_S` dan keyin bitta kamera bilan yoziladi.
        Bitta kamera ko'rgan qo'l kontaktini ikkinchi kamera qo'llar uzoq turganini ko'rgan
        bo'lsa burchak aldovi deb belgilanadi (2-bosqich rad etadi)."""
        flat = [(e, c) for c, es in self.pending.items() for e in es]
        if not flat:
            return
        need = len(self.trackers)
        for g in group_views(flat):
            last = max(e.end for e, _ in g)
            full = len(g) >= need and ts - last >= MERGE_S  # bo'laklari ham yetib kelsin
            if not (force or full or ts - last >= CONFIRM_WAIT_S):
                continue
            for e, c in g:
                self.pending[c].remove(e)
            face_cams = tuple(c for c, r in self.roles.items() if r == "customer")
            ev, cams, ambiguous = combine(g, face_cams)
            ev.data["cameras"] = cams
            if self.after_hours():
                ev.data["after_hours"] = True  # ishdan tashqari: har qanday hodisa yoziladi
            elif ev.kind in ("desk_take", "desk_put", "desk_cross") and self._cashier_made(ev):
                # kassirning o'zi stoldan narsa olgan/qo'ygan yoki stol chegarasidan o'tgan:
                # hisobga olinmaydi. Xodim qulfi
                # hodisa chiqqandan keyin (kutish paytida) aniqlangan bo'lishi mumkin.
                self.stats["skipped"] = self.stats.get("skipped", 0) + 1
                logger.debug("Stoldan olish/qo'yish kassirniki: yozilmadi ({})", ev.persons)
                continue
            elif ev.kind == "hand_contact" and not with_cashier(ev.persons):
                # ikki kassir (yoki ikki mijoz) qo'li: kassirning o'z harakati, yozilmaydi
                self.stats["skipped"] = self.stats.get("skipped", 0) + 1
                logger.debug("Qo'l kontakti kassir-mijoz emas: yozilmadi ({})", ev.persons)
                continue
            if len(cams) == 1 and ev.kind == "hand_contact":
                others = [c for c in self.trackers if c != cams[0] and c in self.buffers]
                for c in others:
                    frames = [(t, info) for t, _jpg, info in
                              self.buffers[c].window(ev.start - 2, ev.end + 2)]  # fmt: skip
                    if angle_only(frames, ev.start, ev.end, self.cfg.kp_thr):
                        ev.data["angle_only"] = c
            self._emit(ev, cams, ambiguous, ts)

    def _cashier_made(self, ev: DeskEvent) -> bool:
        """Hodisa egasi eng yangi holat bo'yicha kassir/xodimmi (egasi yo'q bo'lsa emas)."""
        tr = self.trackers.get(ev.data.get("camera"))
        check = getattr(tr, "is_cashier_track", None)
        owners = [p for p in ev.persons if p.get("track_id") is not None]
        if not owners:
            return False
        return all(
            p.get("staff") or p.get("role") == "cashier"
            or bool(check and check(p["track_id"]))
            for p in owners
        )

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
            if marks := self._focus(ev, cams[0], f):
                ev.data["focus"] = marks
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

    def _focus(self, ev, camera_id: str, frame: tuple) -> list:
        """Hodisa rasmida belgilanadigan joy (xabardagi kontur uchun)."""
        tracker = self.trackers.get(camera_id)
        ids = {p.get("track_id") for p in ev.persons}
        try:
            people = [(tid, k) for tid, _role, k in frame[2].get("people", []) if tid in ids]
            img = cv2.imdecode(np.frombuffer(frame[1], np.uint8), cv2.IMREAD_COLOR)
            g = tracker.g if tracker else None
            return focus.regions(
                ev.kind, people, (img.shape[1], img.shape[0]), at=ev.data.get("at"),
                area=ev.data.get("area"), desk=g.desk if g else None,
                depth=g.cashier_depth if g else None)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - kontursiz ham hodisa yoziladi
            logger.warning("hodisa konturi hisoblanmadi: {}", e)
            return []

    # --- 2-bosqich va kliplar (fon oqimi) ---------------------------------------------------

    def _video_sample(self, db, e) -> None:
        """Admin baholashi uchun video yozuvi (`/staged`)."""
        from app.storage.videosamples import add_video_sample

        try:
            add_video_sample(db, e)
            db.commit()
        except Exception as ex:  # noqa: BLE001 - video saqlanmasa ham hodisa yoziladi
            db.rollback()
            logger.warning("baholash videosi saqlanmadi: {}", ex)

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

    def _motion(self, job: Job, res: dict[str, Any]) -> None:
        """Qo'l harakati belgilari (`app/logic/handmotion.py`) har qo'l kontaktida saqlanadi
        (keyin belgilar bilan o'qitish uchun). O'qitilgan og'irliklar saqlangan bo'lsa va rasm
        modeli turini aniqlamagan bo'lsa: aniq pul yoki aniq qo'l berish hukmi."""
        from app.logic import handmotion as hm

        for cam in sorted(job.history, key=lambda c: c not in job.cams):
            # nuqtalar kadrga nisbiy: masofa to'g'ri chiqsin deb x kadr nisbatiga ko'paytiriladi
            frames = [
                (
                    t,
                    [
                        (tid, r, k * [info.get("aspect", 16 / 9), 1, 1])
                        for tid, r, k in info.get("people") or []
                    ],
                )
                for t, _jpg, info in job.history[cam]
            ]
            f = hm.features(frames, job.ev.start, job.ev.end)
            if f is not None:
                res["motion"] = {**f, "camera": cam}
                break
        f = res.get("motion")
        if f is None or res.get("type"):
            return
        if res["verdict"] == "rejected" and not job.ev.data.get("angle_only") and hm.touched(f):
            # bilaklar haqiqatan uchrashgan: kadrlar ulushi kam bo'lsa ham kontakt bo'lgan
            res["verdict"], res["reason"] = "confirmed", "qo'llar uchrashgani harakatdan aniq"
        if res["verdict"] == "rejected":
            return
        verdict = "uncertain"
        if self.motion.ready:
            verdict, p = self.motion.verdict(f)
            res["motion_p"] = round(p, 3)
            if verdict != "uncertain":
                res["type"] = "money_transfer" if verdict == "money" else "handshake"
                res["reason"] = f"qo'l harakati ({p:.0%} pul)"
        if verdict == "uncertain" and hm.greeting(f, job.ev.data.get("since_arrival_s")):
            res["type"] = "handshake"
            res["reason"] = "qo'l berib so'rashish (o'ng qo'l o'ng qo'lga, ushlab turildi)"

    @staticmethod
    def _plain_contact(res: dict[str, Any]) -> None:
        """Qo'l uchrashuvi: hukm har doim "tasdiqlandi", tur o'zgarmaydi (`hand_contact`).
        Avval rad etgan sabab (burchak aldovi, kadrlar kam, past ishonch) `weak` da qoladi:
        panelda ko'rinadi, lekin hodisa yozilib, Telegramga ketadi."""
        if res["verdict"] == "rejected":
            res["weak"] = res.pop("reason", None) or "tekshiruv rad etgan"
            res["verdict"] = "confirmed"
        if res.pop("type", None):
            res.pop("reason", None)  # tur sababi ("qo'l berib so'rashish...") endi ma'nosiz
        res.pop("motion_p", None)
        for k in ("action", "probs"):  # rasm modeli turi ham qo'llanmaydi, faqat ko'rsatma
            if k in res:
                res.setdefault("model_hint", {})[k] = res.pop(k)

    def _stage2(self, job: Job) -> None:
        res = self.verifier.verify(job.ev, job.history, self.cfg)
        res = {"verifier": self.verifier.name, "stage1_confidence": job.ev.confidence, **res}
        if job.ev.data.get("angle_only") and res["verdict"] != "rejected":
            res["verdict"] = "rejected"
            res["reason"] = "ikkinchi kamera qo'llarni uzoqda ko'rdi (burchak aldovi)"
        if job.ev.kind == "hand_contact":
            self._motion(job, res)
        thr = self.thresholds.get(job.ev.kind, job.cams[0])
        if res["verdict"] != "rejected" and job.ev.confidence < thr:
            res["verdict"], res["reason"] = "rejected", f"chegara {thr:.2f} dan past"
        if job.ev.kind == "hand_contact" and not self.classify_hands:
            self._plain_contact(res)
        self.stats[res["verdict"]] = self.stats.get(res["verdict"], 0) + 1
        logger.info("2-bosqich: {} -> {}{}{}", job.ev.kind, res["verdict"],
                    f" ({res['type']})" if res.get("type") else "",
                    f": {res['reason']}" if res.get("reason") else "")  # fmt: skip
        self.clip_jobs.append(job)
        if self.report is not None:
            self._report(job, res)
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
                db.commit()
                return
            self._open_sessions(e, job.ev, res.get("type") or job.ev.kind, res)
            if res.get("type") and res["type"] != e.type.value:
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

    def _report(self, job: Job, res: dict[str, Any]) -> None:
        t0 = self.t0 or job.ev.start
        keep = ("depth", "share", "duration_s", "body", "since_arrival_s", "cells", "merged",
                "angle_only", "min_dist", "body_by", "direction", "direction_uncertain",
                "direction_check", "item_taken", "hand_type")  # fmt: skip
        try:
            self.report({
                "kind": job.ev.kind, "type": res.get("type") or job.ev.kind,
                "start": round(job.ev.start - t0, 2), "end": round(job.ev.end - t0, 2),
                "cams": job.cams, "confidence": job.ev.confidence, "verdict": res["verdict"],
                "reason": res.get("reason"), "score": res.get("score"),
                "motion": res.get("motion"),
                "persons": [{k: p.get(k) for k in ("role", "staff", "person_id", "sid")}
                            for p in job.ev.persons],
                "data": {k: job.ev.data[k] for k in keep if k in job.ev.data},
            })  # fmt: skip
        except Exception as e:  # noqa: BLE001 - tekshiruv yozuvi ishni to'xtatmasin
            logger.warning("hodisa hisobotga yozilmadi: {}", e)

    def _open_sessions(self, e, ev: DeskEvent, kind: str, res: dict[str, Any]) -> None:
        """Tasdiqlangan hodisa: mijoz qatnashchilarning sessiyalari yaratiladi va hodisa
        egasiniki bilan bog'lanadi. Sessiyani faqat kassir bilan qo'l kontakti (pul/narsa
        uzatish, qo'l berish), stoldan olish va kassir tomonidan narsa olish ochadi
        (`desk.session_customers`); kassir tomonidagilar va xodimlarga sessiya ochilmaydi."""
        if self.activator is None:
            return
        visitors = session_customers(kind, ev.persons, res)
        if not visitors:
            return
        ids = self.activator([p["sid"] for p in visitors], ev.start)
        if not ids:
            return
        owner = next((p for p in visitors if p.get("role") == "customer"), visitors[0])
        e.session_id = ids.get(owner["sid"], e.session_id)
        persons = [{**p, "session_id": ids.get(p.get("sid"), p.get("session_id"))}
                   for p in ev.persons]  # fmt: skip
        e.candidate_session_ids = [p["session_id"] for p in persons if p.get("session_id")] or None
        e.data = {**(e.data or {}), "persons": persons}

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
            end = datetime.fromtimestamp(job.ev.end + 3).replace(tzinfo=None)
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
                            self._video_sample(db, e)
            else:
                job.clip_due = now + 15  # segment yopilishini kutish
