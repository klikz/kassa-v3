"""Sozlamalar → "Ma'lumot yig'ish va video": API, media jarayoni, recorder va Telegram."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx

from app.storage.capture import CaptureCache, CaptureSettings
from tests.conftest import requires_db

# --- media jarayoni (bazasiz) ------------------------------------------------------


class _FakeDb:
    def __init__(self, event):
        self.event = event

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, _model, _id):
        return self.event

    def begin_nested(self):
        return nullcontext()

    def commit(self):
        pass


def _worker(tmp_path, cap: CaptureSettings, event):
    from app.desk.media import MediaWorker

    return MediaWorker(lambda: _FakeDb(event), tmp_path, tmp_path / "plog", tmp_path / "frames",
                       capture=lambda: cap)  # fmt: skip


def _event():
    from app.storage.models import EventStatus

    return SimpleNamespace(id=1, status=EventStatus.pending, data={}, clip_path=None,
                           image_path=None, type=None)  # fmt: skip


def _job():
    from app.desk.media import Job

    return Job(1, "desk_put", 100.0, 101.0, {"cashier": "cas", "customer": "cus"},
               ["cashier"], {}, 0.0)  # fmt: skip


def test_video_off_confirms_with_image_only(tmp_path, monkeypatch):
    e = _event()
    w = _worker(tmp_path, CaptureSettings(session_video=False), e)
    monkeypatch.setattr(w, "_image", lambda job: ("/x.jpg", [], {}, True, {}))

    def no_clips(job):
        raise AssertionError("video o'chiq: klip kesilmasligi kerak")

    monkeypatch.setattr(w, "_clips", no_clips)
    labeled = []
    monkeypatch.setattr(w, "_label", lambda db, ev, samples, cap: labeled.append(cap))
    assert w._run(_job()) is True  # birinchi urinishda tayyor
    assert e.image_path == "/x.jpg" and e.clip_path is None and "clips" not in e.data
    assert labeled and labeled[0].session_video is False


def test_video_on_waits_for_clips(tmp_path, monkeypatch):
    e = _event()
    w = _worker(tmp_path, CaptureSettings(), e)
    monkeypatch.setattr(w, "_image", lambda job: ("/x.jpg", [], {}, True, {}))
    monkeypatch.setattr(w, "_clips", lambda job: {})
    assert w._run(_job()) is False  # klip hali yo'q: qayta urinadi
    assert e.image_path is None


def test_label_respects_toggles(tmp_path, monkeypatch):
    from app.storage import videosamples
    from app.vision import labelcapture

    calls = []
    monkeypatch.setattr(labelcapture, "save_samples", lambda db, e, s: calls.append("hand"))
    monkeypatch.setattr(videosamples, "add_video_sample", lambda db, e: calls.append("video"))
    w = _worker(tmp_path, CaptureSettings(), None)
    db = _FakeDb(None)
    for cap, want in (
        (CaptureSettings(), ["hand", "video"]),
        (CaptureSettings(label_images=False), ["video"]),
        (CaptureSettings(staged_videos=False), ["hand"]),
        (CaptureSettings(label_images=False, staged_videos=False), []),
    ):
        calls.clear()
        w._label(db, None, [], cap)
        assert calls == want, cap


def test_cache_falls_back_to_defaults_and_expires():
    t = [0.0]
    loads = []

    def factory():
        loads.append(1)
        raise RuntimeError("baza yo'q")

    c = CaptureCache(factory, ttl_s=30, clock=lambda: t[0])
    assert c.get() == CaptureSettings()
    c.get()
    assert len(loads) == 1
    t[0] = 31
    c.get()
    assert len(loads) == 2


# --- baza bilan --------------------------------------------------------------------


@requires_db
def test_capture_api_admin_only_and_audited(client):
    from app.storage.models import UserRole
    from tests.webutil import Client, make_user

    client.login("admin", "admin123")
    assert client.get("/api/settings/capture").json() == {
        "label_images": True, "staged_videos": True, "session_video": True}  # fmt: skip
    body = {"label_images": False, "staged_videos": True, "session_video": False}
    assert client.put("/api/settings/capture", json=body).json() == body
    assert client.get("/api/settings/capture").json() == body
    page = client.get("/api/audit", params={"action": "settings_capture"}).json()
    assert page["total"] == 1 and page["items"][0]["details"] == body

    make_user("kuz", UserRole.viewer)
    viewer = Client(client.app)
    viewer.login("kuz")
    assert viewer.get("/api/settings/capture").status_code == 200
    assert viewer.put("/api/settings/capture", json=body).status_code == 403


@requires_db
def test_activity_without_session_video(client):
    from app.capture.recorder import activity_intervals
    from app.storage.db import SessionLocal
    from app.storage.models import (
        Event,
        EventStatus,
        EventType,
        PersonSession,
        StagedTake,
        TelegramMessage,
        TelegramStatus,
    )

    now = datetime.now(UTC)
    ago = lambda m: now - timedelta(minutes=m)  # noqa: E731
    with SessionLocal() as db:
        old = PersonSession(started_at=ago(100), ended_at=ago(99))  # video tayyorlangan
        waiting = PersonSession(started_at=ago(90), ended_at=ago(89))  # navbatda render bor
        fresh = PersonSession(started_at=ago(10), ended_at=ago(9))  # hali navbatga tushmagan
        db.add_all([old, waiting, fresh])
        db.add(StagedTake(scenario="x", started_at=ago(80), ended_at=ago(79), valid=True))
        db.add(Event(type=EventType.desk_take, at=ago(70), status=EventStatus.confirmed))
        db.flush()
        db.add(TelegramMessage(chat_id="42", session_id=waiting.id, kind="video", text="v",
                               media_type="render", status=TelegramStatus.queued))  # fmt: skip
        db.commit()

        def starts(**kw):
            return sorted(a for a, _ in activity_intervals(db, ago(200), **kw))

        loc = lambda *ms: [ago(m).astimezone().replace(tzinfo=None) for m in ms]  # noqa: E731
        assert starts() == loc(100, 90, 80, 70, 10)
        assert starts(session_video=False) == loc(80)
        assert starts(session_video=False, telegram_video=True) == loc(90, 80, 10)


@requires_db
def test_sent_video_removed_when_saving_off(client, tmp_path):
    from app.config import get_settings
    from app.notify import telegram
    from app.storage.db import SessionLocal
    from app.storage.models import TelegramMessage, TelegramStatus
    from app.storage.settings import put_setting

    folder = get_settings().data_dir / "clips" / "sessions" / "777"
    folder.mkdir(parents=True, exist_ok=True)

    def run(cap: CaptureSettings) -> Path:
        clip = folder / "cam.mp4"
        clip.write_bytes(b"x")
        with SessionLocal() as db:
            put_setting(db, "telegram", telegram.TelegramSettings(bot_token="T", bot_id=1))
            put_setting(db, "capture", cap)
            db.add(TelegramMessage(chat_id="42", text="v", media_type="video",
                                   media_path=str(clip)))  # fmt: skip
            db.commit()
            ok = httpx.Client(
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})
                )
            )
            telegram.process_queue(db, ok)
            assert db.query(TelegramMessage).filter_by(status=TelegramStatus.sent).count() >= 1
        return clip

    assert run(CaptureSettings()).is_file()  # video saqlanadi: fayl qoladi
    assert not run(CaptureSettings(session_video=False)).exists()
