"""`recorder` jarayoni: sessiyalar videosi, klip kesish, tozalash.

Uzluksiz yozuv saqlanmaydi: ffmpeg segmentlarni yozib turadi (hodisadan oldingi vaqt ham
qolishi uchun), lekin yopilgan segment sessiyaga to'g'ri kelmasa o'chiriladi (`prune_idle`).
Saqlanadigan vaqtlar bazadan: sessiyalar (faqat hodisali tashriflar), sessiyaga bog'lanmagan
hodisalar va sahnalashtirilgan yozuvlar; oldin va keyin `session_margin_s` zaxira bilan.
Hodisasiz kirib chiqqan odamning videosi qolmaydi.

Video qayta kodlanmaydi (`-c copy`), 60 soniyalik segmentlarga bo'linadi:
    <DATA_DIR>/recordings/<camera_id>/YYYYMMDD-HHMMSS.mkv   (segment boshlangan mahalliy vaqt)
Klip segmentlardan concat demuxer orqali, yana qayta kodlamasdan kesiladi (boshi eng yaqin
kalit kadrga to'g'ri keladi, shuning uchun klip so'ralganidan biroz uzunroq bo'lishi mumkin).

Ishga tushirish:  uv run python -m app.capture.recorder
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from loguru import logger

from app.capture.ffbin import ffmpeg_bin
from app.capture.source import SourceConfig, SourceKind, redact_text, redact_url

SEGMENT_FMT = "%Y%m%d-%H%M%S"
SEGMENT_EXT = ".mkv"


@dataclass
class Segment:
    path: Path
    start: datetime
    end: datetime


def segment_start(path: Path) -> datetime | None:
    try:
        return datetime.strptime(path.stem, SEGMENT_FMT)
    except ValueError:
        return None


def list_segments(cam_dir: Path, default_len_s: float = 60.0) -> list[Segment]:
    files = sorted(
        (p, s) for p in cam_dir.glob(f"*{SEGMENT_EXT}") if (s := segment_start(p)) is not None
    )
    out = []
    for i, (p, s) in enumerate(files):
        if i + 1 < len(files):
            e = files[i + 1][1]
        else:  # oxirgi (yozilayotgan) segment: o'zgartirilgan vaqti bo'yicha
            try:
                e = max(s, datetime.fromtimestamp(p.stat().st_mtime))
            except FileNotFoundError:
                e = s + timedelta(seconds=default_len_s)
        out.append(Segment(p, s, e))
    return out


def find_segments(cam_dir: Path, start: datetime, end: datetime) -> list[Segment]:
    return [s for s in list_segments(cam_dir) if s.end > start and s.start < end]


def cut_clip(cam_dir: Path, start: datetime, end: datetime, out: Path) -> Path:
    """[start, end] oralig'idagi klipni qayta kodlamasdan kesadi (mp4)."""
    segs = find_segments(cam_dir, start, end)
    if not segs:
        raise FileNotFoundError(f"{cam_dir.name}: {start:%H:%M:%S}–{end:%H:%M:%S} uchun yozuv yo'q")
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["ffconcat version 1.0"]
    for i, s in enumerate(segs):
        lines.append(f"file '{s.path.resolve().as_posix()}'")
        if i == 0 and start > s.start:
            lines.append(f"inpoint {(start - s.start).total_seconds():.3f}")
        if i == len(segs) - 1 and end < s.end:
            lines.append(f"outpoint {(end - s.start).total_seconds():.3f}")
    with tempfile.NamedTemporaryFile("w", suffix=".ffconcat", delete=False) as f:
        f.write("\n".join(lines) + "\n")
        listfile = f.name
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    try:
        cmd = [
            ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "concat", "-safe", "0", "-i", listfile,
            "-c", "copy", "-an", "-tag:v", "hvc1" if _is_hevc(segs[0].path) else "avc1",
            "-movflags", "+faststart", str(tmp),
        ]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if r.returncode != 0 or not tmp.exists():
            raise RuntimeError(redact_text(r.stderr.strip())[-300:] or "klip kesilmadi")
        tmp.replace(out)
    finally:
        os.unlink(listfile)
        tmp.unlink(missing_ok=True)
    return out


def grab_frame(cam_dir: Path, at: datetime, out: Path, width: int = 1600) -> Path:
    """Yozuvdagi `at` paytining bitta kadri (jpg)."""
    segs = find_segments(cam_dir, at, at + timedelta(milliseconds=100))
    if not segs:
        raise FileNotFoundError(f"{cam_dir.name}: {at:%H:%M:%S} uchun yozuv yo'q")
    out.parent.mkdir(parents=True, exist_ok=True)
    offset = max(0.0, (at - segs[0].start).total_seconds())
    cmd = [
        ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{offset:.3f}", "-i", str(segs[0].path), "-frames:v", "1",
        "-vf", f"scale='min({width},iw)':-2", "-q:v", "3", str(out),
    ]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not out.is_file():
        raise RuntimeError(redact_text(r.stderr.strip())[-300:] or "kadr olinmadi")
    return out


def _is_hevc(path: Path) -> bool:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=20,
    )  # fmt: skip
    return r.stdout.strip() == "hevc"


# --- Saqlash muddati -----------------------------------------------------------


def cleanup(
    recordings: Path,
    clips: Path,
    *,
    keep_segments_days: float = 7,
    keep_clips_days: float = 90,
    min_free_ratio: float = 0.05,
    max_bytes: int | None = None,
    now: datetime | None = None,
) -> dict[str, int]:
    """Muddati o'tgan segment va kliplarni o'chiradi. Disk to'lib qolsa (bo'sh joy
    `min_free_ratio` dan kam) eng eski segmentlardan boshlab qo'shimcha o'chiradi."""
    now = now or datetime.now()
    removed = {"segments": 0, "clips": 0, "disk": 0, "quota": 0}
    seg_limit = now - timedelta(days=keep_segments_days)
    for p in recordings.glob(f"*/*{SEGMENT_EXT}"):
        s = segment_start(p)
        if s is not None and s < seg_limit:
            p.unlink(missing_ok=True)
            removed["segments"] += 1
    clip_limit = (now - timedelta(days=keep_clips_days)).timestamp()
    if clips.exists():
        for p in clips.rglob("*"):
            if p.is_file() and p.stat().st_mtime < clip_limit:
                p.unlink(missing_ok=True)
                removed["clips"] += 1
    if recordings.exists():
        oldest = sorted(
            (s, p) for p in recordings.glob(f"*/*{SEGMENT_EXT}") if (s := segment_start(p))
        )
        # yozilayotgan oxirgi segmentlarga tegilmaydi
        oldest = oldest[: max(0, len(oldest) - 10)]
        if max_bytes is not None:
            # hajm chegarasi: umumiy diskni to'ldirmaslik uchun (boshqa fayllar ham bor)
            total = sum(p.stat().st_size for p in recordings.glob(f"*/*{SEGMENT_EXT}"))
            while oldest and total > max_bytes:
                _, p = oldest.pop(0)
                total -= p.stat().st_size
                p.unlink(missing_ok=True)
                removed["quota"] += 1
        while oldest and _free_ratio(recordings) < min_free_ratio:
            _, p = oldest.pop(0)
            p.unlink(missing_ok=True)
            removed["disk"] += 1
    return removed


def merge_intervals(iv: list[tuple[datetime, datetime]], margin_s: float
                    ) -> list[tuple[datetime, datetime]]:  # fmt: skip
    m = timedelta(seconds=margin_s)
    out: list[tuple[datetime, datetime]] = []
    for a, b in sorted((a - m, b + m) for a, b in iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def prune_idle(recordings: Path, activity: list[tuple[datetime, datetime]], *,
               margin_s: float = 15, min_age_s: float = 180, since: datetime | None = None,
               now: datetime | None = None) -> int:  # fmt: skip
    """Yopilgan segmentlardan keraksizlarini o'chiradi (mahalliy vaqt).

    `activity`: saqlanadigan oraliqlar. Segment tugaganiga `min_age_s` o'tmagan bo'lsa tegilmaydi
    (hodisa hali tasdiqlanib, sessiya yaratilmagan bo'lishi mumkin). `since` dan eskilari
    tekshirilmaydi."""
    now = now or datetime.now()
    iv = merge_intervals(activity, margin_s)
    removed = 0
    for cam_dir in recordings.iterdir() if recordings.exists() else []:
        if not cam_dir.is_dir():
            continue
        segs = list_segments(cam_dir)
        for seg in segs[:-1]:  # oxirgisi yozilmoqda
            if since is not None and seg.end < since:
                continue
            if (now - seg.end).total_seconds() < min_age_s:
                continue
            if not any(a < seg.end and seg.start < b for a, b in iv):
                seg.path.unlink(missing_ok=True)
                removed += 1
    return removed


def activity_intervals(
    db, since_utc: datetime, open_max_h: float = 12, *, session_video: bool = True,
    telegram_video: bool = False, render_grace_s: float = 1800,
) -> list[tuple[datetime, datetime]]:  # fmt: skip
    """Bazadan videosi saqlanadigan oraliqlar (mahalliy vaqtga o'tkazilgan, tz siz): sessiyalar,
    sahnalashtirilgan yozuvlar (yaroqsizlari hisobga olinmaydi) va sessiyasiz qolgan (rad
    etilmagan) hodisalar. Tugamagan sessiya va yozuv hozirgacha deb olinadi, lekin `open_max_h`
    dan eski tugamaganlari (jarayon to'xtab yopilmay qolganlar) hisobga olinmaydi.

    `session_video=False` (Sozlamalar → video saqlash o'chiq): faqat sahnalashtirilgan yozuvlar
    qoladi. `telegram_video` bo'lsa Telegram videosi hali tayyorlanmagan sessiyalar ham qoladi:
    ochiq, `render_grace_s` ichida yopilgan (navbatga hali tushmagan) yoki navbatda video
    topshirig'i bor sessiyalar."""
    from sqlalchemy import and_, exists, or_, select

    from app.storage.models import (
        Event,
        EventStatus,
        EventType,
        PersonSession,
        StagedTake,
        TelegramMessage,
        TelegramStatus,
    )

    now = datetime.now().astimezone()
    open_from = now - timedelta(hours=open_max_h)

    def local(d: datetime | None) -> datetime:
        return (d or now).astimezone().replace(tzinfo=None)

    def recent(a, b):
        return or_(b >= since_utc, and_(b.is_(None), a >= open_from))

    out = []
    a, b = StagedTake.started_at, StagedTake.ended_at
    rows = db.execute(select(a, b).where(recent(a, b), StagedTake.valid.is_(True))).all()
    out += [(local(x), local(y)) for x, y in rows]
    a, b = PersonSession.started_at, PersonSession.ended_at
    if session_video:
        rows = db.execute(select(a, b).where(recent(a, b))).all()
        out += [(local(x), local(y)) for x, y in rows]
    else:
        if telegram_video:
            pending = exists().where(
                TelegramMessage.session_id == PersonSession.id,
                TelegramMessage.media_type == "render",
                TelegramMessage.status == TelegramStatus.queued,
            )  # fmt: skip
            fresh = now - timedelta(seconds=render_grace_s)
            cond = or_(and_(b.is_(None), a >= open_from), b >= fresh, pending)
            rows = db.execute(select(a, b).where(recent(a, b), cond)).all()
            out += [(local(x), local(y)) for x, y in rows]
        return out
    # sessiyasiz hodisa (eshik yoki kalibrovka yo'q, egasi kuzatilmagan)
    visit_types = [t for t in EventType if not t.value.startswith(("session_", "camera_"))]
    rows = db.execute(
        select(Event.at, Event.ended_at).where(
            Event.session_id.is_(None), Event.type.in_(visit_types),
            or_(Event.status.is_(None), Event.status != EventStatus.rejected),
            or_(Event.at >= since_utc, Event.ended_at >= since_utc),
        )
    ).all()  # fmt: skip
    out += [(local(x), local(y or x)) for x, y in rows]
    return out


def pinned_intervals(redis, now: float | None = None) -> list[tuple[datetime, datetime]] | None:
    """`desk` saqlab turgan oraliqlar (ochiq va hali yozilmagan sessiyalar). Javob bo'lmasa None:
    unda hech narsa o'chirilmaydi (sessiya yozuvi yo'qolmasin)."""
    from app.desk.config import PINS_KEY

    try:
        raw = redis.get(PINS_KEY)
        data = json.loads(raw) if raw else None
    except Exception as e:  # noqa: BLE001
        logger.warning("recorder pinlari o'qilmadi: {}", e)
        return None
    if data is None:
        return None
    now = time.time() if now is None else now
    return [(datetime.fromtimestamp(a), datetime.fromtimestamp(now if b is None else b))
            for a, b in data["pins"]]  # fmt: skip


def _free_ratio(path: Path) -> float:
    u = shutil.disk_usage(path)
    return u.free / u.total if u.total else 1.0


# --- Yozuvchi ------------------------------------------------------------------


def record_command(cfg: SourceConfig, cam_dir: Path, segment_s: int = 60) -> list[str]:
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if cfg.kind is SourceKind.rtsp:
        cmd += [
            "-rtsp_transport",
            "tcp",
            "-timeout",
            "10000000",
            "-use_wallclock_as_timestamps",
            "1",
        ]
    elif cfg.kind is SourceKind.file:
        cmd += ["-re", "-stream_loop", "-1"] if cfg.loop else ["-re"]
    elif cfg.kind is SourceKind.webcam:
        cmd += ["-f", "v4l2"]
    cmd += ["-i", cfg.uri, "-map", "0:v:0"]
    cmd += (
        ["-c:v", "libx264", "-preset", "veryfast"]
        if cfg.kind is SourceKind.webcam
        else ["-c:v", "copy"]
    )
    cmd += [
        "-f", "segment", "-segment_time", str(segment_s), "-segment_atclocktime", "1",
        "-reset_timestamps", "1", "-strftime", "1", "-segment_format", "matroska",
        # klaster 1 s: yozilayotgan segment oxiri ham tez diskda bo'ladi (klip kesish uchun)
        "-segment_format_options", "cluster_time_limit=1000",
        str(cam_dir / f"{SEGMENT_FMT}{SEGMENT_EXT}"),
    ]  # fmt: skip
    return cmd


class CameraRecorder:
    """Bitta kamera uchun ffmpeg jarayonini kuzatib turadi, to'xtasa qayta ishga tushiradi."""

    def __init__(self, camera_id: str, cfg: SourceConfig, root: Path, segment_s: int = 60):
        self.camera_id = camera_id
        self.cfg = cfg
        self.dir = root / camera_id
        self.segment_s = segment_s
        self.proc: subprocess.Popen[bytes] | None = None
        self.restarts = 0
        self.last_error: str | None = None
        self.started_at: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"rec:{camera_id}", daemon=True)

    def start(self) -> CameraRecorder:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        p = self.proc
        if p and p.poll() is None:
            p.send_signal(signal.SIGINT)  # segmentni to'g'ri yopsin
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        self._thread.join(timeout=15)

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _run(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            cmd = record_command(self.cfg, self.dir, self.segment_s)
            logger.info("{}: yozish boshlandi ({})", self.camera_id, redact_url(self.cfg.uri))
            self.started_at = time.time()
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            _, err = self.proc.communicate()
            if self._stop.is_set():
                break
            text = redact_text((err or b"").decode(errors="replace").strip())
            self.last_error = text[-300:] or "jarayon tugadi"
            self.restarts += 1
            ran = time.time() - (self.started_at or 0)
            backoff = 2.0 if ran > 60 else min(backoff * 2, 60.0)
            logger.warning(
                "{}: yozish to'xtadi: {}. {:.0f} s dan keyin qayta",
                self.camera_id,
                self.last_error,
                backoff,
            )
            self._stop.wait(backoff)

    def status(self) -> dict:
        segs = sorted(self.dir.glob(f"*{SEGMENT_EXT}"))
        last = segs[-1] if segs else None
        return {
            "recording": self.running,
            "restarts": self.restarts,
            "record_error": None if self.running else self.last_error,
            "last_segment": last.name if last else None,
            "last_segment_at": last.stat().st_mtime if last and last.exists() else None,
        }


# --- Jarayon -------------------------------------------------------------------


def main() -> None:  # pragma: no cover - systemd orqali ishlaydi
    from sqlalchemy import select

    from app.capture.cameras import source_config
    from app.config import get_settings
    from app.log import setup_logging
    from app.storage.db import SessionLocal
    from app.storage.models import Camera
    from app.web.security import PREFIX, get_redis

    setup_logging("recorder")
    s = get_settings()
    rec_root, clip_root = s.data_dir / "recordings", s.data_dir / "clips"
    rec_root.mkdir(parents=True, exist_ok=True)
    recorders: dict[str, tuple[str, CameraRecorder]] = {}
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    last_cleanup = last_prune = 0.0

    while not stop.is_set():
        try:
            with SessionLocal() as db:
                cams = db.scalars(select(Camera).where(Camera.enabled, Camera.record)).all()
                wanted = {}
                for c in cams:
                    try:
                        cfg = source_config(c, s)
                        wanted[c.id] = (cfg.uri, cfg)
                    except ValueError as e:
                        logger.error("{}: {}", c.id, e)
            for cid in list(recorders):
                if cid not in wanted or wanted[cid][0] != recorders[cid][0]:
                    recorders.pop(cid)[1].stop()
            for cid, (uri, cfg) in wanted.items():
                if cid not in recorders:
                    recorders[cid] = (uri, CameraRecorder(cid, cfg, rec_root).start())
            r = get_redis()
            for cid, (_, rec) in recorders.items():
                key = f"{PREFIX}cam_status:{cid}"
                cur = json.loads(r.get(key) or "{}")
                cur.update(rec.status())
                r.set(key, json.dumps(cur))
        except Exception as e:  # noqa: BLE001 - baza/Redis uzilsa ham yozish davom etadi
            logger.error("recorder sikli xatosi: {}", e)
        if time.time() - last_prune > 60:  # faqat sessiyalar videosi qoladi
            from app.storage.retention import SETTINGS_KEY as RKEY
            from app.storage.retention import RetentionSettings as RS
            from app.storage.settings import get_setting as _gs

            try:
                from app.notify.telegram import load_settings as _tg
                from app.storage.capture import load_capture

                with SessionLocal() as db:
                    margin = _gs(db, RKEY, RS).session_margin_s
                    cap, tg = load_capture(db), _tg(db)
                    # video saqlash o'chiq: Telegram videosi tayyorlangan sessiyalar ham
                    # o'chishi uchun oyna kengroq
                    since = datetime.now() - timedelta(hours=6 if cap.session_video else 24)
                    act = activity_intervals(
                        db, since.astimezone() - timedelta(hours=1),
                        session_video=cap.session_video,
                        telegram_video=tg.session_feed and tg.send_video)  # fmt: skip
                pins = pinned_intervals(get_redis())
                n = 0
                if pins is not None:
                    n = prune_idle(rec_root, act + pins, margin_s=margin, since=since)
                if n:
                    logger.info("Sessiyasiz vaqt yozuvlari o'chirildi: {} segment", n)
            except Exception as e:  # noqa: BLE001
                logger.error("sessiyasiz yozuvlarni tozalash xatosi: {}", e)
            last_prune = time.time()
        if time.time() - last_cleanup > 600:
            from app.storage.retention import SETTINGS_KEY, RetentionSettings, purge_db
            from app.storage.settings import get_setting

            try:
                with SessionLocal() as db:
                    rc = get_setting(db, SETTINGS_KEY, RetentionSettings)
                    removed = cleanup(rec_root, clip_root, keep_segments_days=rc.segments_days,
                                      keep_clips_days=rc.clips_days,
                                      min_free_ratio=rc.min_free_ratio,
                                      max_bytes=int(rc.max_recordings_gb * 1e9))  # fmt: skip
                    removed |= purge_db(db, rc)
                if any(removed.values()):
                    logger.info("Tozalash: {}", removed)
            except Exception as e:  # noqa: BLE001
                logger.error("tozalash xatosi: {}", e)
            last_cleanup = time.time()
        stop.wait(30)

    for _, rec in recorders.values():
        rec.stop()
    logger.info("recorder to'xtadi")


if __name__ == "__main__":
    main()
