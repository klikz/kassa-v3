"""Kassa hodisasining rasmi, kliplari va o'qitish namunalari (fon oqimida).

Rasm `vision` saqlagan aniq kadrdan (`app/desk/frames.py`); u bo'lmasa klipdan. Kontur perception
logdagi nuqtalardan. Kliplar ikkala kassa kamerasi yozuvidan kesiladi. Hammasi tayyor bo'lgach (yoki
urinishlar tugagach) hodisa `confirmed` bo'ladi: Telegram zanjiri shuni kutadi.

Qo'l uchrashuvida qo'shimcha: V-JEPA modeli yoqilgan bo'lsa uning hukmi (`app/vision/handclip.py`,
`judge` bilan zid bo'lmasa turi o'zgaradi) va HOI-DETR soya dalili (`app/desk/hoi.py`).
"""

from __future__ import annotations

import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from loguru import logger

from app.desk.frames import KEEP_S, nearest
from app.desk.hoi import HoiSpool, summarize
from app.desk.plog import read_range
from app.logic import focus
from app.logic import handclip as hc
from app.logic import handfeat as hf

CLIP_PAD_S = 3.0
FIRST_TRY_S = 4.0  # yozuv diskka tushib ulgursin
RETRY_S = 10.0
MAX_TRIES = 9
OFFSETS = (-0.4, 0.0, 0.4)
HOI_KINDS = ("hand_contact", "desk_take", "desk_pass")  # qo'lda buyum bor-yo'qligi muhim


@dataclass
class Job:
    event_id: int
    kind: str  # bazadagi tur
    start: float
    end: float
    cams: dict[str, str]  # tomon -> kamera
    views: list[str]
    tracks: dict[str, list]
    due: float
    tries: int = 0


def job_of(e, cams: dict[str, str], due: float) -> Job:
    data = e.data or {}
    end = (e.ended_at or e.at).timestamp()
    return Job(e.id, e.type.value, e.at.timestamp(), end, cams, data.get("views") or [],
               data.get("tracks") or {}, due)  # fmt: skip


def moment_times(start: float, end: float) -> list[float]:
    """Uchrashuvdan olinadigan kadrlar: o'rtasi va undan oldin/keyin."""
    mid = (start + end) / 2
    return [mid + o for o in OFFSETS]


class MediaWorker:
    def __init__(
        self,
        session_factory: Callable[[], Any],
        data_dir: Path,
        plog_root: Path,
        frames_root: Path,
        geometry: Callable[[str], Any] | None = None,
        on_ready: Callable[[Any, Any], None] | None = None,
        handclip: Any | None = None,  # HandClipModel
        clock: Callable[[], float] = time.time,
        capture: Callable[[], Any] | None = None,  # () -> CaptureSettings
    ) -> None:
        self.Session = session_factory
        self.data_dir = Path(data_dir)
        self.plog_root = Path(plog_root)
        self.frames_root = Path(frames_root)
        self.geometry = geometry or (lambda _cam: None)
        self.on_ready = on_ready
        self.handclip = handclip
        self.hoi = HoiSpool(self.data_dir)
        self.hoi_pruned = 0.0
        self.clock = clock
        if capture is None:
            from app.storage.capture import CaptureCache

            capture = CaptureCache(session_factory).get
        self.capture = capture
        self.jobs: list[Job] = []

    def add(self, job: Job) -> None:
        self.jobs.append(job)

    def resume(self, cams_of: Callable[[int | None], dict[str, str]]) -> int:
        """Jarayon to'xtaganda tayyorlanmay qolgan hodisalar."""
        from sqlalchemy import select

        from app.storage.models import Event, EventStatus

        with self.Session() as db:
            rows = db.scalars(select(Event).where(Event.status == EventStatus.pending)).all()
            for e in rows:
                data = e.data or {}
                if data.get("desk"):
                    self.add(job_of(e, cams_of(e.till), 0.0))
        return len(self.jobs)

    def tick(self) -> int:
        """Vaqti kelgan ishlar; qaytaradi: tugaganlari soni."""
        now = self.clock()
        done = 0
        for job in [j for j in self.jobs if j.due <= now]:
            try:
                finished = self._run(job)
            except Exception as e:  # noqa: BLE001 - bitta hodisa qolganini to'smasin
                logger.exception("hodisa {} media xatosi: {}", job.event_id, e)
                finished = job.tries >= MAX_TRIES
            if finished:
                self.jobs.remove(job)
                done += 1
        self._hoi_results()
        return done

    def _hoi_results(self) -> None:
        """HOI-DETR tayyor javoblari hodisalarga dalil bo'lib yoziladi."""
        from app.storage.models import Event

        for event_id, result in self.hoi.results():
            try:
                with self.Session() as db:
                    e = db.get(Event, event_id)
                    if e is not None:
                        e.data = {**(e.data or {}), "hoi": summarize(result)}
                        db.commit()
            except Exception as ex:  # noqa: BLE001 - soya dalili, hodisa baribir yozilgan
                logger.warning("HOI natijasi yozilmadi ({}): {}", event_id, ex)
        if self.clock() - self.hoi_pruned > 600:
            self.hoi_pruned = self.clock()
            self.hoi.prune()

    # --- bitta hodisa -------------------------------------------------------------

    def _run(self, job: Job) -> bool:
        from app.storage.models import Event, EventStatus

        job.tries += 1
        last = job.tries >= MAX_TRIES
        image, marks, people, ready, images = self._image(job)
        # `vision` xotirasida kadr qolmagan: endi kelmaydi, rasm yozuvdan olinadi
        if not ready and (last or self.clock() - job.end > KEEP_S):
            image, marks, images = self._recorded_image(job)
            ready = image is not None
        cap = self.capture()
        # video saqlash o'chiq: hodisada faqat rasm qoladi, klip kutilmaydi
        clips = self._clips(job) if cap.session_video else {}
        complete = ready and (not cap.session_video or len(clips) == len(job.cams))
        if not complete and not last:
            job.due = self.clock() + RETRY_S
            return False
        samples, clips_in, verdict = [], [], None
        if job.kind == "hand_contact":
            samples = self._samples(job, people)
            clips_in = self._hand_clips(job)
            for cam, s in samples:
                s["clip"] = dict(clips_in).get(cam)
            verdict = self._judge_clips([c for _cam, c in clips_in])
        if job.kind in HOI_KINDS:
            self._ask_hoi(job, people)
        with self.Session() as db:
            e = db.get(Event, job.event_id)
            if e is None or e.status is not EventStatus.pending:
                return True
            data = dict(e.data or {})
            if clips:
                data["clips"] = clips
                main = job.cams.get(job.views[0]) if job.views else None
                e.clip_path = clips.get(main or "") or next(iter(clips.values()))
            if marks:
                data["focus"] = marks
            if images:
                data["images"] = images
            e.data = data
            e.image_path = image
            e.status = EventStatus.confirmed
            if verdict is not None:
                self._apply_clip(e, verdict)
            self._label(db, e, samples, cap)
            if self.on_ready is not None:
                self.on_ready(db, e)
            db.commit()
        logger.info("Hodisa {} ({}) tayyor: rasm {}, klip {}", job.event_id, job.kind,
                    "bor" if image else "yo'q", len(clips))  # fmt: skip
        return True

    def _people(self, cam: str, t: float) -> tuple[list[tuple[int, str | None, np.ndarray]], Any]:
        """Log yozuvidan shu paytdagi odamlar: (trek, rol, 17 nuqta kadrga nisbiy)."""
        rows = list(read_range(self.plog_root / cam, t - 0.5, t + 0.5))
        if not rows:
            return [], None
        rec = min(rows, key=lambda r: abs(float(r.get("tc") or r["t"]) - t))
        w, h = rec["wh"]
        out = []
        for p in rec.get("people") or []:
            k = np.array((p.get("kp") or [])[:17], float).reshape(-1, 3)
            if p.get("id") is None or len(k) < 17:
                continue
            k[:, 0] /= w
            k[:, 1] /= h
            side = (p.get("who") or {}).get("side")
            staff = (p.get("who") or {}).get("staff")
            role = "cashier" if staff or side == "cashier" else side
            out.append((int(p["id"]), role, k))
        return out, rec

    def _image(self, job: Job) -> tuple[str | None, list, dict, bool, dict]:
        """(asosiy rasm, uning konturi, kameralar bo'yicha kadrlar, topildimi, har tomon rasmi)."""
        people: dict[str, list] = {}
        found: dict[str, tuple[float, Path]] = {}
        mid = (job.start + job.end) / 2
        for side in dict.fromkeys((*job.views, *job.cams)):
            cam = job.cams.get(side)
            hit = nearest(self.frames_root, cam, mid) if cam else None
            if hit is not None:
                found[side] = hit
        for side, cam in job.cams.items():
            items = []
            for t in moment_times(job.start, job.end):
                hit = nearest(self.frames_root, cam, t)
                if hit is None:
                    continue
                who, _rec = self._people(cam, hit[0])
                items.append((hit[0], hit[1], who))
            people[side] = items
        if not found:
            return None, [], people, False, {}
        images = {}
        for side, (at, src) in found.items():
            out = self._image_path(job)
            shutil.copyfile(src, out)
            images[side] = self._side_image(job, side, at, out)
        main = images[next(iter(found))]
        return main["path"], main["focus"], people, True, images

    def _side_image(self, job: Job, side: str, at: float, out: Path) -> dict:
        """Bir tomon rasmi: yo'li, kamerasi, konturi (sahifa har kamerasini ko'rsatadi)."""
        focus = self._focus(job, side, at, out)
        return {"path": str(out), "camera": job.cams[side], "focus": focus}

    def _image_path(self, job: Job) -> Path:
        day = datetime.fromtimestamp(job.start).strftime("%Y-%m-%d")
        out = self.data_dir / "events" / day / f"{uuid.uuid4().hex[:12]}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        return out

    def _recorded_image(self, job: Job) -> tuple[str | None, list, dict]:
        """Hodisa o'rtasidagi kadr har kamera yozuvidan; asosiysi uni ko'rgan kameradan."""
        from app.capture.recorder import grab_frame

        mid = (job.start + job.end) / 2
        images = {}
        for side in dict.fromkeys((*job.views, *job.cams)):
            cam = job.cams.get(side)
            if cam is None:
                continue
            out = self._image_path(job)
            try:
                grab_frame(self.data_dir / "recordings" / cam, datetime.fromtimestamp(mid), out)
            except Exception as e:  # noqa: BLE001 - segment hali yopilmagan bo'lishi mumkin
                logger.debug("yozuvdan kadr olinmadi ({}): {}", cam, e)
                continue
            images[side] = self._side_image(job, side, mid, out)
        if not images:
            return None, [], {}
        main = next(iter(images.values()))
        return main["path"], main["focus"], images

    def _focus(self, job: Job, side: str, at: float, image: Path) -> list:
        try:
            who, _rec = self._people(job.cams[side], at)
            ids = {t for t in job.tracks.get(side) or [] if t is not None}
            img = cv2.imread(str(image))
            g = self.geometry(job.cams[side])
            return focus.regions(
                job.kind, [(t, k) for t, _r, k in who if not ids or t in ids],
                (img.shape[1], img.shape[0]), desk=g.desk if g else None,
                depth=g.cashier_depth if g else None)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - kontursiz ham hodisa yoziladi
            logger.warning("hodisa konturi hisoblanmadi: {}", e)
            return []

    def _clips(self, job: Job) -> dict[str, str]:
        from app.capture.recorder import cut_clip

        a, b = (datetime.fromtimestamp(x) for x in (job.start - CLIP_PAD_S, job.end + CLIP_PAD_S))
        day = datetime.fromtimestamp(job.start).strftime("%Y-%m-%d")
        out = {}
        for cam in job.cams.values():
            path = self.data_dir / "clips" / day / f"{job.event_id}_{cam}.mp4"
            try:
                if not path.is_file() or job.tries < MAX_TRIES:
                    out[cam] = str(cut_clip(self.data_dir / "recordings" / cam, a, b, path))
                else:
                    out[cam] = str(path)
            except Exception as e:  # noqa: BLE001 - segment hali yopilmagan bo'lishi mumkin
                logger.debug("klip hali tayyor emas ({}): {}", cam, e)
        return out

    def _samples(self, job: Job, people: dict[str, list]) -> list[tuple[str, dict]]:
        """O'qitish uchun rasm namunalari: har kameradan uchrashuv atrofidagi uch kadr."""
        out = []
        for side, items in people.items():
            frames = [(t, cv2.imread(str(p)), who) for t, p, who in items]
            try:
                s = hf.make_sample(frames)
            except Exception as e:  # noqa: BLE001
                logger.warning("namuna tayyorlanmadi: {}", e)
                s = None
            if s is not None:
                out.append((job.cams[side], s))
        return out

    def _hand_clips(self, job: Job) -> list[tuple[str, np.ndarray]]:
        """Har kameradan uchrashuv videosi kesmasi (V-JEPA uchun)."""
        out = []
        for cam in job.cams.values():
            frames, seen = [], set()
            for t in hc.clip_times(job.start, job.end):
                hit = nearest(self.frames_root, cam, t, gap_s=0.15)
                if hit is None or hit[1] in seen:
                    continue
                seen.add(hit[1])
                who, _rec = self._people(cam, hit[0])
                frames.append((hit[0], cv2.imread(str(hit[1])), who))
            try:
                clip = hc.build_clip(frames)
            except Exception as e:  # noqa: BLE001
                logger.warning("uchrashuv videosi kesilmadi: {}", e)
                clip = None
            if clip is not None:
                out.append((cam, clip))
        return out

    def _judge_clips(self, clips: list[np.ndarray]) -> dict[str, Any] | None:
        if self.handclip is None or not clips:
            return None
        from app.vision.handclip import judge_clips

        try:
            return judge_clips(self.handclip, clips)
        except Exception as e:  # noqa: BLE001 - model xato qilsa judge bilan qoladi
            logger.warning("handclip hukmi olinmadi: {}", e)
            return None

    @staticmethod
    def _apply_clip(e, verdict: dict[str, Any]) -> None:
        from app.storage.models import EventStatus, EventType

        data = dict(e.data or {})
        data["handclip"] = verdict
        kind = hc.combine(verdict["label"], (data.get("judge") or {}).get("verdict"))
        if kind is not None and kind != e.type.value:
            data.setdefault("retyped_from", e.type.value)
            e.type, e.status = EventType(kind), EventStatus.changed
        e.data = data

    def _ask_hoi(self, job: Job, people: dict[str, list]) -> None:
        frames = [
            {"camera": job.cams[side], "t": round(t, 3), "path": str(path),
             "people": [[track, role, k.round(4).tolist()] for track, role, k in who]}
            for side, items in people.items() for t, path, who in items
        ]  # fmt: skip
        try:
            self.hoi.submit(job.event_id, frames)
        except OSError as e:
            logger.warning("HOI so'rovi yozilmadi: {}", e)

    def _label(self, db, e, samples: list[tuple[str, dict]], cap) -> None:
        from app.storage.videosamples import add_video_sample
        from app.vision.labelcapture import save_samples

        if not (cap.label_images or cap.staged_videos):
            return
        try:
            with db.begin_nested():
                if cap.label_images:
                    save_samples(db, e, samples)
                if cap.staged_videos:
                    add_video_sample(db, e)
        except Exception as ex:  # noqa: BLE001 - namuna saqlanmasa ham hodisa yoziladi
            logger.warning("o'qitish namunasi saqlanmadi: {}", ex)
