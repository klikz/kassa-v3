"""`vision` jarayoni: kameralar -> odam detektori -> tana nuqtalari -> ByteTrack -> yuz, kiyim ->
pol xaritasida umumiy trek -> sessiyalar.

Har siklda barcha kameralarning eng yangi kadrlari olinadi (tahlil sekinlashsa eski kadrlar
to'planmaydi, tashlab ketilgani hisoblanadi), poza barcha kameralarning odamlari uchun bitta
paketda. Natijalar:
- Redis `kassa3:vision:<kamera>` (oxirgi holat, 5 s) va `kassa3:vision` kanali (jonli sahifa);
- Redis `kassa3:vision_status:<kamera>`: kadr tezligi, kechikish, tashlangan kadrlar;
- PostgreSQL `tracks`: faqat sessiyasi bor treklar (hodisasiz tashrifdan hech narsa qolmaydi);
- perception log (`app/vision/plogstage.py`): kassa sessiyasi va hodisalarini `desk` jarayoni
  (`app/desk`) shulardan topadi.

Ishga tushirish:
    uv run python -m app.vision.main                       # bazadagi yoqilgan kameralar
    uv run python -m app.vision.main --files cam-general=data/test_videos/cam-general.mkv \
        --files cam-k1-customer=... --duration 60 --no-db  # yozib olingan video bilan
"""

from __future__ import annotations

import argparse
import contextlib
import json
import queue
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from pydantic import BaseModel, Field

from app.capture.source import Frame, SourceConfig, SourceKind, VideoSource
from app.logic import identity
from app.vision.models import Detector, PoseModel
from app.vision.tracker import TRACKERS, ByteTracker, Track, make_tracker

PREFIX = "kassa3:"
ERROR_LOG_S = 60.0  # bir xil xato log'ni to'ldirmasin
CHANNEL = PREFIX + "vision"
STATUS_TTL = 10
EMBED_MIN = 0.5  # re-ID faqat ishonchli detektsiyalarda


@dataclass
class CameraStats:
    processed: int = 0
    dropped: int = 0
    window: list[float] = field(default_factory=list)
    lag_ms: float = 0.0
    persons: int = 0
    ids: set[int] = field(default_factory=set)

    def tick(self, now: float) -> None:
        self.processed += 1
        self.window.append(now)
        cut = now - 2.0
        while self.window and self.window[0] < cut:
            self.window.pop(0)

    @property
    def fps(self) -> float:
        if len(self.window) < 2:
            return 0.0
        return (len(self.window) - 1) / max(self.window[-1] - self.window[0], 1e-6)


@dataclass
class CameraWorker:
    camera_id: str
    source: VideoSource
    tracker: ByteTracker = field(default_factory=ByteTracker)
    last_index: int = -1
    stats: CameraStats = field(default_factory=CameraStats)
    delay_s: float = 0.0  # kamera kechikishi (T3.4): kadr vaqtidan ayiriladi


def track_payload(t: Track, kps: np.ndarray | None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": t.id,
        "box": [round(float(v), 1) for v in t.box],
        "score": round(t.score, 3),
        "seen": t.det_index >= 0,
    }
    if person := t.data.get("person"):
        d["person"] = person
    if app := t.data.get("app"):
        d["app"] = app
    if t.data.get("waiting"):
        d["waiting"] = True
    if fl := t.data.get("floor"):
        d["floor"] = fl
    if ses := t.data.get("session"):
        d["session"] = ses
    if kps is not None:
        d["kps"] = [[round(float(x), 1), round(float(y), 1), round(float(s), 2)] for x, y, s in kps]
    return d


class TrackStore:
    """Treklarni PostgreSQL'ga yozadi (sekundiga bir marta, bitta tranzaksiyada)."""

    def __init__(self) -> None:
        from app.storage.db import SessionLocal

        self.Session = SessionLocal
        self.pending_end: list[tuple[CameraWorker, Track]] = []
        self.last_flush = 0.0

    def ended(self, w: CameraWorker, t: Track) -> None:
        self.pending_end.append((w, t))

    def flush(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_flush < 1.0:
            return
        self.last_flush = now
        if not self.pending_end:
            return
        from app.storage.models import PersonSession
        from app.storage.models import Track as TrackRow

        with self.Session() as db:
            for w, t in self.pending_end:
                sid = (t.data.get("session") or {}).get("id")
                if sid is None or db.get(PersonSession, sid) is None:
                    continue  # sessiyasiz tashrif: hech narsa yozilmaydi
                row = TrackRow(
                    camera_id=w.camera_id,
                    local_id=t.id,
                    session_id=sid,
                    started_at=datetime.fromtimestamp(t.first_ts, UTC),
                    ended_at=datetime.fromtimestamp(t.last_ts, UTC),
                )
                db.add(row)
                row.summary = {
                    "person": t.data.get("person"),
                    "app": t.data.get("app"),
                    "app_link": t.data.get("app_link"),
                    "floor_gid": (t.data.get("floor") or {}).get("gid"),
                    "session": t.data.get("session"),
                    "hits": t.hits,
                    "duration_s": round(t.last_ts - t.first_ts, 2),
                    "last_box": [round(float(v), 1) for v in t.box],
                }
            db.commit()
        self.pending_end.clear()


class Pipeline:
    def __init__(
        self,
        detector: Detector,
        pose: PoseModel | None,
        workers: list[CameraWorker],
        redis: Any | None = None,
        store: TrackStore | None = None,
        faces: Any | None = None,  # FaceStage
        appearance: Any | None = None,  # AppearanceStage
        floor: Any | None = None,  # FloorStage
        sessions: Any | None = None,  # SessionStage
        live: Any | None = None,  # LivePublisher
        health: Any | None = None,  # HealthStage
        afterhours: Any | None = None,  # AfterHoursStage
        plog: Any | None = None,  # PlogStage
        waiting: Any | None = None,  # WaitingStage
        staff: Any | None = None,  # StaffStage
        ignore: Any | None = None,  # IgnoreZones (e'tiborsiz joylar)
        embedder: Any | None = None,  # BoT-SORT uchun re-ID: (kadr kesmalari) -> vektorlar
    ) -> None:
        self.embedder = embedder
        self.ignore = ignore
        self.staff = staff
        self.waiting = waiting
        self.plog = plog
        self.afterhours = afterhours
        self.live = live
        self.health = health
        self.floor = floor
        self.sessions = sessions
        self.faces = faces
        self.appearance = appearance
        self.detector = detector
        self.pose = pose
        self.workers = workers
        self.redis = redis
        self.store = store
        self.track_log = None  # (fn(rec), oraliq s): treklar ismi va joyi (o'lchov uchun)
        self.track_log_ts: dict[str, float] = {}
        self.timing = {
            "det": 0.0,
            "pose": 0.0,
            "face": 0.0,
            "app": 0.0,
            "floor": 0.0,
            "plog": 0.0,
            "cycles": 0,
        }

    def collect(self) -> list[tuple[CameraWorker, Frame]]:
        batch = []
        for w in self.workers:
            f = w.source.latest()
            if f is None or f.index == w.last_index:
                continue
            if w.last_index >= 0 and f.index > w.last_index + 1:
                w.stats.dropped += f.index - w.last_index - 1
            w.last_index = f.index
            if w.delay_s:
                f = replace(f, ts=f.ts - w.delay_s)
            batch.append((w, f))
        return batch

    def detect(self, batch: list[tuple[CameraWorker, Frame]]) -> list:
        """GPU bosqichi 1: odam detektori (bitta paketda barcha kameralar)."""
        t0 = time.perf_counter()
        dets = self.detector([f.image for _, f in batch])
        if self.ignore is not None:  # e'tiborsiz joylardagi odamlar (ekran, aks) - hech qayerga
            self.ignore.reload(time.monotonic())
            dets = [self.ignore.filter(w.camera_id, d, f.image.shape)
                    for (w, f), d in zip(batch, dets, strict=True)]  # fmt: skip
        self.timing["det"] += time.perf_counter() - t0
        return dets

    def estimate(self, batch: list[tuple[CameraWorker, Frame]], dets: list) -> list:
        """GPU bosqichi 2: tana nuqtalari (barcha kameralarning odamlari bitta paketda)."""
        if not self.pose:
            return [None] * len(batch)
        t0 = time.perf_counter()
        kps = self.pose([f.image for _, f in batch], dets)
        self.timing["pose"] += time.perf_counter() - t0
        return kps

    def _embed(self, image: np.ndarray, dets: np.ndarray) -> np.ndarray | None:
        """Ishonchli detektsiyalarning re-ID vektorlari (faqat BoT-SORT tanlanganda)."""
        if self.embedder is None or not len(dets):
            return None
        h, w = image.shape[:2]
        crops, idx = [], []
        for j, (x1, y1, x2, y2, score) in enumerate(dets):
            x1, y1 = int(max(0, x1)), int(max(0, y1))
            x2, y2 = int(min(w, x2)), int(min(h, y2))
            if score >= EMBED_MIN and x2 - x1 >= 8 and y2 - y1 >= 16:
                crops.append(image[y1:y2, x1:x2])
                idx.append(j)
        if not crops:
            return None
        vecs = self.embedder(crops)
        out = np.zeros((len(dets), vecs.shape[1]), np.float32)
        out[idx] = vecs
        return out

    def infer(self, batch: list[tuple[CameraWorker, Frame]]) -> tuple[list, list]:
        dets = self.detect(batch)
        return dets, self.estimate(batch, dets)

    def step(self, batch: list[tuple[CameraWorker, Frame]]) -> None:
        dets, kps = self.infer(batch)
        self.post(batch, dets, kps)

    def _safe(self, fn, *args) -> None:
        """Bitta siklda kutilmagan xato: yoziladi, tahlil keyingi kadrlar bilan davom etadi
        (aks holda jarayon to'xtab, qayta ishga tushirilguncha tahlil bo'lmaydi)."""
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            self.errors = getattr(self, "errors", 0) + 1
            now = time.monotonic()
            if now - getattr(self, "error_logged", -1e9) > ERROR_LOG_S:
                self.error_logged = now
                logger.exception("vision siklida xato (jami {}): {}", self.errors, e)

    def post(self, batch: list[tuple[CameraWorker, Frame]], dets: list, kps: list) -> None:
        """Kuzatuv va keyingi bosqichlar (CPU ko'p), natijalarni yozish."""
        self.timing["cycles"] += 1
        now = time.time()
        pipe = self.redis.pipeline(transaction=False) if self.redis else None
        results = []
        for (w, f), d, k in zip(batch, dets, kps, strict=True):
            tracks = w.tracker.update(d, f.ts, self._embed(f.image, d), f.image)
            if self.waiting is not None:
                self.waiting.process(w.camera_id, f.image, tracks, k, f.ts)
                for t in w.tracker.ended:
                    self.waiting.forget(w.camera_id, t.id)
            if self.faces is not None:
                tf = time.perf_counter()
                self.faces.process(w.camera_id, f.image, tracks, k, f.ts)
                self.timing["face"] += time.perf_counter() - tf
                for t in w.tracker.ended:
                    self.faces.forget(w.camera_id, t.id)
            results.append((w, f, d, k, tracks))
        if self.appearance is not None:
            ta = time.perf_counter()
            self.appearance.process(
                [(w.camera_id, f.image, tracks, k, d) for w, f, d, k, tracks in results],
                max(f.ts for _, f in batch),
            )
            for w, f, *_ in results:
                for t in w.tracker.ended:
                    self.appearance.ended(w.camera_id, t.id, f.ts)
            self.timing["app"] += time.perf_counter() - ta
        if self.floor is not None:
            tfl = time.perf_counter()
            self.floor.process(
                [(w.camera_id, f.image, tracks, k) for w, f, _d, k, tracks in results],
                max(f.ts for _, f in batch),
            )
            for w, *_ in results:
                for t in w.tracker.ended:
                    self.floor.forget(w.camera_id, t.id)
            self.timing["floor"] += time.perf_counter() - tfl
        if self.staff is not None:  # xodimni tanasi bo'yicha ushlab turish (sessiyalardan oldin)
            self.staff.process(
                [(w.camera_id, f.image, tracks, k) for w, f, _d, k, tracks in results],
                max(f.ts for _, f in batch),
            )
            for w, f, *_ in results:
                for t in w.tracker.ended:
                    self.staff.forget(w.camera_id, t, f.ts)
        if self.sessions is not None:
            tfl = time.perf_counter()
            self.sessions.process(
                [(w.camera_id, f.image, tracks, k) for w, f, _d, k, tracks in results],
                max(f.ts for _, f in batch),
            )
            self.timing["floor"] += time.perf_counter() - tfl
        for *_, tracks in results:  # kiyim va sessiya belgilaridan keyin yakuniy tekshiruv
            identity.resolve(tracks)
        if self.track_log is not None:
            self._log_tracks(results)
        for w, f, _d, k, tracks in results:
            w.stats.tick(now)
            w.stats.lag_ms = (now - f.ts) * 1000
            w.stats.persons = len(tracks)
            w.stats.ids.update(t.id for t in tracks)
            if self.store:
                for t in w.tracker.ended:
                    self.store.ended(w, t)
            if pipe is not None:
                h, wd = f.image.shape[:2]
                payload = {
                    "camera_id": w.camera_id,
                    "ts": f.ts,
                    "frame": f.index,
                    "size": [wd, h],
                    "tracks": [
                        track_payload(t, k[t.det_index] if k is not None and t.det_index >= 0
                                      else None)
                        for t in tracks
                    ],
                }  # fmt: skip
                js = json.dumps(payload, separators=(",", ":"))
                pipe.set(f"{PREFIX}vision:{w.camera_id}", js, ex=5)
                pipe.publish(CHANNEL, js)
        if self.plog is not None:
            td = time.perf_counter()
            self.plog.process([(w.camera_id, f.image, tracks, f.ts)
                               for w, f, _d, _k, tracks in results])  # fmt: skip
            self.timing["plog"] += time.perf_counter() - td
        if self.afterhours is not None:
            self.afterhours.process(
                [(w.camera_id, f.image, tracks) for w, f, _d, _k, tracks in results],
                max(f.ts for _, f in batch),
            )
        if self.health is not None:
            for w, f, _d, _k, tracks in results:
                self.health.observe(w.camera_id, f.image, [t.box for t in tracks])
        if self.live is not None:
            self.live.publish([(w.camera_id, f.image, tracks) for w, f, _d, _k, tracks in results])
        if pipe is not None:
            for w, _ in batch:
                pipe.set(f"{PREFIX}vision_status:{w.camera_id}", json.dumps(self.status(w)),
                         ex=STATUS_TTL)  # fmt: skip
            pipe.execute()
        if self.store:
            self.store.flush()

    @staticmethod
    def status(w: CameraWorker) -> dict[str, Any]:
        st = w.source.stats
        return {
            "fps": round(w.stats.fps, 1),
            "source_fps": round(st.fps, 1),
            "lag_ms": round(w.stats.lag_ms),
            "persons": w.stats.persons,
            "processed": w.stats.processed,
            "dropped": w.stats.dropped,
            "connected": st.connected,
            "updated": time.time(),
        }

    def _stage_loop(self, name: str, stop: threading.Event, src: queue.Queue | None,
                    out: queue.Queue, fn: Callable[[tuple], tuple]) -> None:  # fmt: skip
        """Bosqichli rejimning bitta oqimi: `src` navbatidan (yoki kameralardan) olib, `fn` dan
        o'tkazib, `out` ga qo'yadi. Navbatlar 1 o'rinli: keyingi bosqich ulgurmasa kutadi,
        birinchi bosqich esa keyin eng yangi kadrlarni oladi (eski kadrlar to'planmaydi)."""
        try:
            while not stop.is_set():
                if src is None:
                    batch = self.collect()
                    if not batch:
                        time.sleep(0.002)
                        continue
                    item = fn((batch,))
                else:
                    try:
                        item = fn(src.get(timeout=0.05))
                    except queue.Empty:
                        continue
                while not stop.is_set():
                    try:
                        out.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as e:  # noqa: BLE001 - qolgan oqimlar ham to'xtashi kerak
            logger.exception("vision {} oqimi xatosi", name)
            self.gpu_error = e
            stop.set()

    def run(
        self, stop: threading.Event, duration: float | None = None, pipelined: bool = False
    ) -> None:
        """`pipelined` (T7.6): uch bosqich alohida oqimlarda - (1) kadr yig'ish va detektor,
        (2) poza, (3) kuzatuv va keyingi bosqichlar (shu oqimda). ONNX Runtime va OpenCV GIL'ni
        bo'shatadi, shuning uchun bosqichlar ustma-ust ishlaydi; kechikish bir-ikki sikl ortadi."""
        start = time.monotonic()
        last_log = start
        gpu_stop = threading.Event()
        q_det: queue.Queue = queue.Queue(maxsize=1)
        q_pose: queue.Queue = queue.Queue(maxsize=1)
        threads: list[threading.Thread] = []
        self.gpu_error: Exception | None = None
        if pipelined:
            stages = [
                ("det", None, q_det, lambda it: (it[0], self.detect(it[0]))),
                ("pose", q_det, q_pose, lambda it: (it[0], it[1], self.estimate(it[0], it[1]))),
            ]
            for name, src, out, fn in stages:
                th = threading.Thread(target=self._stage_loop, args=(name, gpu_stop, src, out, fn),
                                      name=f"vision-{name}", daemon=True)  # fmt: skip
                th.start()
                threads.append(th)
        while not stop.is_set() and not gpu_stop.is_set():
            if duration and time.monotonic() - start > duration:
                break
            if self.health is not None:
                self.health.tick({w.camera_id: w.source.stats.connected for w in self.workers})
            if pipelined:
                try:
                    batch, dets, kps = q_pose.get(timeout=0.05)
                except queue.Empty:
                    continue
                self._safe(self.post, batch, dets, kps)
            else:
                batch = self.collect()
                if not batch:
                    time.sleep(0.002)
                    continue
                self._safe(self.step, batch)
            if time.monotonic() - last_log > 10:
                last_log = time.monotonic()
                if self.redis is not None:
                    from app.logic.sysmon import GPU_KEY, gpu_stats

                    with contextlib.suppress(Exception):
                        self.redis.set(GPU_KEY, json.dumps(gpu_stats()), ex=60)
                logger.info(
                    "vision: {}",
                    ", ".join(f"{w.camera_id} {w.stats.fps:.1f} kadr/s" for w in self.workers),
                )
        if threads:
            gpu_stop.set()
            for th in threads:
                th.join(timeout=5)
            if self.gpu_error is None:
                # navbatlarda qolgan natijalar ham ishlanadi (eskisi birinchi, treklar uzilmasin)
                with contextlib.suppress(queue.Empty):
                    self.post(*q_pose.get_nowait())
                with contextlib.suppress(queue.Empty):
                    batch, dets = q_det.get_nowait()
                    self.post(batch, dets, self.estimate(batch, dets))
        if self.gpu_error is not None:
            raise RuntimeError("vision GPU oqimi to'xtadi") from self.gpu_error
        if self.sessions is not None:
            self.sessions.shutdown(time.time())
        if self.store:
            for w in self.workers:
                for t in w.tracker.flush():
                    self.store.ended(w, t)
            self.store.flush(force=True)

    def _log_tracks(self, results) -> None:
        fn, every = self.track_log
        for w, f, _d, _k, tracks in results:
            if f.ts - self.track_log_ts.get(w.camera_id, -1e9) < every:
                continue
            self.track_log_ts[w.camera_id] = f.ts
            for t in tracks:
                if t.det_index < 0:
                    continue
                p = t.data.get("person") or {}
                fl = t.data.get("floor") or {}
                fn({"ts": round(f.ts, 2), "cam": w.camera_id, "id": t.id,
                    "pid": p.get("person_id"), "method": p.get("method"),
                    "gid": fl.get("gid"), "x": fl.get("x"), "y": fl.get("y"),
                    "side": (fl.get("desk") or {}).get("side"),
                    "face_q": t.data.get("face_q")})  # fmt: skip

    def report(self) -> dict[str, Any]:
        c = max(self.timing["cycles"], 1)
        return {
            "face_ms": round(self.timing["face"] / c * 1000, 1),
            "faces": self.faces.stats if self.faces is not None else None,
            "app_ms": round(self.timing["app"] / c * 1000, 1),
            "floor_ms": round(self.timing["floor"] / c * 1000, 1),
            "sessions": self.sessions.stats if self.sessions is not None else None,
            "after_hours": self.afterhours.stats if self.afterhours is not None else None,
            "plog_ms": round(self.timing["plog"] / c * 1000, 1),
            "plog": self.plog.stats if self.plog is not None else None,
            "ignored_boxes": self.ignore.dropped if self.ignore is not None else None,
            "appearance": self.appearance.stats if self.appearance is not None else None,
            "staff": self.staff.stats if self.staff is not None else None,
            "det_ms": round(self.timing["det"] / c * 1000, 1),
            "pose_ms": round(self.timing["pose"] / c * 1000, 1),
            "cameras": {
                w.camera_id: {**self.status(w), "track_ids": len(w.stats.ids)} for w in self.workers
            },
        }


def _db_roles() -> dict[str, str]:
    from sqlalchemy import select

    from app.storage.db import SessionLocal
    from app.storage.models import Camera

    with SessionLocal() as db:
        return {c.id: c.role.value for c in db.scalars(select(Camera))}


class VisionSettings(BaseModel):
    """Kameraga xos tahlil kadri eni (masalan umumiy kamerada yuz kichik: 2560-3840)."""

    widths: dict[str, int] = Field(default_factory=dict)
    tracker: str = "bytetrack"  # bytetrack | botsort | mcbyte


VISION_KEY = "vision"


def _db_sources(width: int) -> list[tuple[str, SourceConfig]]:
    from sqlalchemy import select

    from app.capture.cameras import source_config
    from app.config import get_settings
    from app.storage.db import SessionLocal
    from app.storage.models import Camera
    from app.storage.settings import get_setting

    settings = get_settings()
    with SessionLocal() as db:
        vs = get_setting(db, VISION_KEY, VisionSettings)
        cams = db.scalars(select(Camera).where(Camera.enabled.is_(True)).order_by(Camera.id))
        out = []
        for c in cams:
            w = vs.widths.get(c.id, width)
            if w != width:
                logger.info("{}: tahlil kadri eni {}", c.id, w)
            out.append((c.id, source_config(c, settings, width=w)))
        return out


def _tracker_kind(args) -> str:  # pragma: no cover - baza talab qiladi
    if args.no_db:
        return "bytetrack"
    from app.storage.db import SessionLocal
    from app.storage.settings import get_setting

    with SessionLocal() as db:
        kind = get_setting(db, VISION_KEY, VisionSettings).tracker
    return kind if kind in TRACKERS else "bytetrack"


def _plog_stage(args, session_factory, redis):  # pragma: no cover - GPU talab qiladi
    """Perception log: RTMW modeli bo'lmasa ham yozadi (qo'l hodisalari topilmaydi)."""
    from app.config import get_settings
    from app.desk.frames import frames_root
    from app.vision import wholebody
    from app.vision.plogstage import PlogStage

    model = None
    if not args.no_wholebody:
        from app.vision import registry

        path = registry.MODELS_DIR / args.wholebody if args.wholebody else (
            registry.active_file("wholebody"))  # fmt: skip
        path = path if path.is_file() else wholebody.available()
        if path is None:
            logger.error("RTMW modeli yo'q (tools.prepare_models): qo'l hodisalari topilmaydi")
        else:
            model = wholebody.Wholebody(path, use_trt=not args.no_trt)
            logger.info("Butun tana nuqtalari: {} ({}x{})", path.name, *model.wh)
    data = get_settings().data_dir
    root = data / "plog" if args.plog_dir is None else Path(args.plog_dir)
    stage = PlogStage(session_factory, model, root, redis=redis,
                      frames_root=None if args.plog_dir else frames_root(data))  # fmt: skip
    if session_factory is None:
        # bazasiz sinovda kamera nomidan rol: cam-k1-customer, cam-k1-cashier, cam-general
        names = [x.split("=", 1)[0] for x in args.files]
        stage.roles = {n: next((r for r in ("customer", "cashier") if r in n), "general")
                       for n in names}  # fmt: skip
    return stage


def main() -> None:  # pragma: no cover - GPU va kamera talab qiladi
    from app.log import setup_logging

    ap = argparse.ArgumentParser(description="Kassa vision jarayoni")
    ap.add_argument("--files", action="append", default=[], help="kamera_id=video_fayl")
    ap.add_argument("--width", type=int, default=1920, help="tahlil kadri kengligi")
    ap.add_argument("--duration", type=float, default=None, help="soniya (sinov uchun)")
    ap.add_argument("--no-db", action="store_true", help="treklarni bazaga yozmaslik")
    ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--no-reid", action="store_true", help="kiyim bosqichisiz")
    ap.add_argument("--no-trt", action="store_true", help="TensorRT o'rniga CUDA")
    ap.add_argument("--report", action="store_true", help="oxirida JSON hisobot")
    ap.add_argument("--plog-dir", help="perception log papkasi (replay_check, desk_replay)")
    ap.add_argument("--tracker", choices=TRACKERS, help="kuzatuvchi (standart: sozlamadan)")
    ap.add_argument("--detector", help="detektor fayli (standart: reyestrdagi faoli)")
    ap.add_argument("--wholebody", help="barmoq nuqtalari modeli fayli")
    ap.add_argument("--no-wholebody", action="store_true", help="barmoq nuqtalarisiz")
    ap.add_argument(
        "--tracks-out", help="treklar ismi va chizmadagi joyini JSONL ga (har kamera, 1 s da bir)"
    )
    ap.add_argument(
        "--serial",
        action="store_true",
        help="bir oqimli sikl (standart: detektor, poza va keyingi ishlov alohida oqimlarda)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="sozlamalar bazadan o'qiladi, lekin hech narsa saqlanmaydi (sinov)",
    )
    args = ap.parse_args()
    if args.dry_run:
        # barcha bosqichlar odatdagidek ishlaydi, lekin baza o'zgarmaydi va fayllar vaqtinchalik
        import os

        import app.storage.db as dbmod
        from app.config import get_settings as _gs

        dbmod.SessionLocal = dbmod.DryRunSessionLocal  # type: ignore[assignment]
        os.environ["DATA_DIR"] = "/tmp/kassa-dryrun"
        _gs.cache_clear()
    setup_logging("vision")

    if args.files:
        sources = []
        widths: dict[str, int] = {}
        if not args.no_db:  # jonli ishdagi kabi kameraga xos tahlil eni
            from app.storage.db import SessionLocal as _WS
            from app.storage.settings import get_setting as _gset

            with contextlib.suppress(Exception), _WS() as db:
                widths = _gset(db, VISION_KEY, VisionSettings).widths
        for item in args.files:
            cam_id, path = item.split("=", 1)
            cfg = SourceConfig(kind=SourceKind.file, uri=path, name=cam_id,
                               width=widths.get(cam_id, args.width))  # fmt: skip
            sources.append((cam_id, cfg))
    else:
        sources = _db_sources(args.width)
    if not sources:
        raise SystemExit("Yoqilgan kamera yo'q")

    from app.vision.models import MODELS_DIR, RTMPose, load_detector
    from app.web.security import get_redis

    logger.info("Modellar yuklanmoqda (TensorRT birinchi marta bir necha daqiqa quriladi)...")
    from app.vision import registry

    reg = registry.load()
    model_versions = registry.active_versions(reg)
    logger.info("Modellar: {}", model_versions)
    det_file = registry.active_file("detector", reg)
    if args.detector:
        det_file = MODELS_DIR / args.detector
    try:
        detector = load_detector(det_file, use_trt=not args.no_trt)
    except Exception as e:  # noqa: BLE001 - yangi nomzod ishlamasa eskisi bilan davom etiladi
        fallback = MODELS_DIR / registry.DEFAULTS["detector"]
        if det_file == fallback:
            raise
        logger.error("{} yuklanmadi ({}), {} ishlatiladi", det_file.name, e, fallback.name)
        detector = load_detector(fallback, use_trt=not args.no_trt)
    pose = None if args.no_pose else RTMPose(registry.active_file("pose", reg),
                                             use_trt=not args.no_trt)  # fmt: skip
    # manbalar modellar yuklangandan keyin ishga tushadi: fayl boshidagi kadrlar yo'qolmasin
    kind = args.tracker or _tracker_kind(args)
    workers = [CameraWorker(cid, VideoSource(cfg), make_tracker(kind)) for cid, cfg in sources]
    logger.info("Kuzatuvchi: {}", type(workers[0].tracker).__name__)
    if not args.no_db:
        from app.logic.camsync import SETTINGS_KEY as SYNC_KEY
        from app.logic.camsync import SyncSettings
        from app.storage.db import SessionLocal as _S
        from app.storage.settings import get_setting

        with _S() as db:
            delays = get_setting(db, SYNC_KEY, SyncSettings).delays_ms
        for w in workers:
            w.delay_s = delays.get(w.camera_id, 0.0) / 1000
        if delays:
            logger.info("Kamera kechikishlari (ms): {}", delays)
    redis = get_redis()
    store = None if args.no_db else TrackStore()
    faces = None
    if not args.no_face:
        from app.storage.db import SessionLocal
        from app.vision.face import FaceEngine
        from app.vision.face2 import MODEL_FILE, AuraFace
        from app.vision.facestage import FaceStage

        engine = FaceEngine(registry.active_file("face_detector", reg),
                            registry.active_file("face_recognizer", reg))  # fmt: skip
        if MODEL_FILE.is_file():
            engine.second = AuraFace()
        else:
            logger.warning("{} yo'q: yuz faqat SFace bilan taniladi", MODEL_FILE.name)
        faces = FaceStage(engine, None if args.no_db else SessionLocal, redis)
    appearance = None
    if not args.no_reid:
        from app.vision.appearancestage import AppearanceStage
        from app.vision.reid import AppearanceExtractor, YoutuReid

        roles = {} if args.no_db else _db_roles()
        from app.vision.reid import ReidAdapter

        adapter = None
        with contextlib.suppress(KeyError):
            if (ap := registry.active_file("reid_adapter", reg)).is_file():
                adapter = ReidAdapter(ap)
                logger.info("re-ID adapteri: {}", ap.name)
        extractor = AppearanceExtractor(
            YoutuReid(registry.active_file("reid", reg), use_trt=not args.no_trt), adapter=adapter
        )
        from app.storage.db import SessionLocal as _SL

        appearance = AppearanceStage(
            extractor, roles, redis=redis, session_factory=None if args.no_db else _SL
        )
    from app.storage.db import SessionLocal

    floor = sessions = None
    if not args.no_db:
        from app.vision.floor import FloorStage
        from app.vision.sessionstage import SessionStage

        floor = FloorStage(SessionLocal, redis, appearance)
        sessions = SessionStage(floor, SessionLocal, appearance)
    staff = None
    if appearance is not None:
        from app.vision.staffstage import StaffStage

        staff = StaffStage(appearance, floor, redis, None if args.no_db else SessionLocal)
    from app.config import get_settings
    from app.logic.ignorezones import IgnoreZones
    from app.vision.afterhours import AfterHoursStage
    from app.vision.healthstage import HealthStage
    from app.vision.live import LivePublisher
    from app.vision.waitingstage import WaitingStage
    from app.web.security import get_redis_bytes

    ignore = IgnoreZones(None if args.no_db else SessionLocal)
    health = HealthStage(
        [w.camera_id for w in workers],
        None if args.no_db else SessionLocal,
        redis,
        ignore=ignore,
        data_dir=get_settings().data_dir,
    )
    activator = None if sessions is None else sessions.activate
    after = AfterHoursStage(None if args.no_db else SessionLocal, models=model_versions,
                            activator=activator,
                            resolver=None if faces is None else faces.materialize)  # fmt: skip
    plog = _plog_stage(args, None if args.no_db else SessionLocal, redis)
    if faces is not None and sessions is not None:
        sessions.resolver = faces.materialize
    pipe = Pipeline(
        detector, pose, workers, redis, store, faces, appearance, floor, sessions,
        LivePublisher(get_redis_bytes()), health, after, plog,
        waiting=None if args.no_db else WaitingStage(SessionLocal),
        staff=staff,
        ignore=ignore,
        embedder=extractor.model if appearance is not None and kind == "botsort" else None,
    )  # fmt: skip

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    # birinchi kadrlarni kutish
    for w in workers:
        w.source.start()
    for w in workers:
        w.source.wait(timeout=20)
    logger.info("vision ishga tushdi: {}", ", ".join(w.camera_id for w in workers))
    tracks_fh = None
    if args.tracks_out:
        tracks_fh = open(args.tracks_out, "w")  # noqa: SIM115 - jarayon oxirigacha ochiq
        pipe.track_log = (lambda rec: tracks_fh.write(json.dumps(rec) + "\n"), 1.0)
    try:
        pipe.run(stop, args.duration, pipelined=not args.serial)
        if args.report:
            from app.logic.sysmon import gpu_stats

            used = [g["mem_used_mb"] for g in gpu_stats() if g.get("mem_used_mb") is not None]
            rep = {**pipe.report(), "gpu_mb": sum(used)}
            print(json.dumps(rep, ensure_ascii=False, indent=2))
    finally:
        for w in workers:
            w.source.stop()
        if tracks_fh is not None:
            tracks_fh.close()
        if pipe.plog is not None:
            pipe.plog.close()


if __name__ == "__main__":
    main()
