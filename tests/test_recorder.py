import os
import subprocess
import time
from datetime import UTC, datetime, timedelta

import pytest

from app.capture.recorder import CameraRecorder, cleanup, cut_clip, list_segments
from app.capture.source import SourceConfig, SourceKind
from tests.conftest import requires_db


def _duration(path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return float(out.stdout)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("rec") / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=6",
         "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip
    return path


def test_record_segments_and_cut_clip(tmp_path, video):
    cfg = SourceConfig(SourceKind.file, str(video), loop=False)
    rec = CameraRecorder("cam-test", cfg, tmp_path / "recordings", segment_s=1).start()
    t0 = datetime.now()
    deadline = time.time() + 20
    while time.time() < deadline and len(list(rec.dir.glob("*.mkv"))) < 4:
        time.sleep(0.2)
    time.sleep(1.5)
    rec.stop()
    segs = list_segments(rec.dir)
    assert len(segs) >= 4, "1 soniyalik segmentlar yozilishi kerak"
    assert all(s.end >= s.start for s in segs)

    start = segs[1].start + timedelta(milliseconds=200)
    end = start + timedelta(seconds=2)
    clip = cut_clip(rec.dir, start, end, tmp_path / "clips" / "c.mp4")
    d = _duration(clip)
    assert 1.5 <= d <= 3.5, d  # kalit kadr bo'yicha biroz uzunroq bo'lishi mumkin
    assert segs[0].start >= t0 - timedelta(seconds=2)

    with pytest.raises(FileNotFoundError):
        cut_clip(rec.dir, t0 - timedelta(days=1), t0 - timedelta(hours=23), tmp_path / "x.mp4")


def test_cleanup_respects_retention(tmp_path):
    rec, clips = tmp_path / "recordings" / "cam", tmp_path / "clips"
    rec.mkdir(parents=True)
    clips.mkdir()
    now = datetime(2026, 11, 28, 12, 0, 0)
    old = rec / (now - timedelta(days=8)).strftime("%Y%m%d-%H%M%S.mkv")
    new = rec / (now - timedelta(days=1)).strftime("%Y%m%d-%H%M%S.mkv")
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    old_clip, new_clip = clips / "a.mp4", clips / "b.mp4"
    old_clip.write_bytes(b"x")
    new_clip.write_bytes(b"x")
    t = (now - timedelta(days=91)).timestamp()
    os.utime(old_clip, (t, t))
    os.utime(new_clip, (now.timestamp(), now.timestamp()))
    removed = cleanup(tmp_path / "recordings", clips, now=now, min_free_ratio=0)
    assert removed["segments"] == 1 and removed["clips"] == 1
    assert not old.exists() and new.exists()
    assert not old_clip.exists() and new_clip.exists()


def test_cleanup_quota_removes_oldest_but_keeps_recent(tmp_path):
    rec = tmp_path / "recordings" / "cam"
    rec.mkdir(parents=True)
    now = datetime(2026, 11, 28, 12, 0, 0)
    files = []
    for i in range(20):  # 20 ta segment, har biri 1000 bayt, eng eskisi birinchi
        p = rec / (now - timedelta(minutes=20 - i)).strftime("%Y%m%d-%H%M%S.mkv")
        p.write_bytes(b"x" * 1000)
        files.append(p)
    removed = cleanup(tmp_path / "recordings", tmp_path / "clips", now=now, min_free_ratio=0,
                      max_bytes=12_500)  # fmt: skip
    assert removed["quota"] == 8
    assert [p.exists() for p in files] == [False] * 8 + [True] * 12
    # oxirgi 10 ta segmentga hech qachon tegilmaydi
    removed = cleanup(tmp_path / "recordings", tmp_path / "clips", now=now, min_free_ratio=0,
                      max_bytes=0)  # fmt: skip
    assert sum(p.exists() for p in files) == 10


def test_prune_idle_keeps_only_activity(tmp_path):
    from app.capture.recorder import prune_idle

    cam = tmp_path / "cam-a"
    cam.mkdir()
    t0 = datetime(2026, 12, 1, 10, 0, 0)
    for i in range(8):  # 10:00 .. 10:07, har biri 1 daqiqa
        (cam / f"{(t0 + timedelta(minutes=i)).strftime('%Y%m%d-%H%M%S')}.mkv").write_bytes(b"x")
    act = [(t0 + timedelta(minutes=2, seconds=30), t0 + timedelta(minutes=3, seconds=20))]
    n = prune_idle(tmp_path, act, margin_s=15, min_age_s=120, now=t0 + timedelta(minutes=8))
    left = sorted(p.stem for p in cam.iterdir())
    # 10:02 (zaxira bilan 10:02:15 dan), 10:03 qoladi; 10:06 juda yangi, 10:07 yozilmoqda
    assert left == ["20261201-100200", "20261201-100300", "20261201-100600",
                    "20261201-100700"]  # fmt: skip
    assert n == 4


@requires_db
def test_activity_ignores_tracks_without_sessions(client):
    from app.capture.recorder import activity_intervals
    from app.storage.db import SessionLocal
    from app.storage.models import Event, EventStatus, EventType, PersonSession, Track

    now = datetime.now(UTC)
    ago = lambda m: now - timedelta(minutes=m)  # noqa: E731
    with SessionLocal() as db:
        db.add(Track(camera_id="cam-general", local_id=1, started_at=ago(50), ended_at=ago(49)))
        db.add(PersonSession(started_at=ago(40), ended_at=ago(39)))
        db.add(Event(type=EventType.desk_take, at=ago(30), status=EventStatus.confirmed))
        db.add(Event(type=EventType.desk_take, at=ago(20), status=EventStatus.rejected))
        db.add(Event(type=EventType.camera_offline, at=ago(10)))
        db.commit()
        got = sorted(a for a, _ in activity_intervals(db, ago(120)))
    assert got == [t.astimezone().replace(tzinfo=None) for t in (ago(40), ago(30))]
