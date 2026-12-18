"""Sessiyasiz hodisa xabarlariga rasm biriktirish.

- `notify_event`: rasm hali tayyorlanmagan (`pending`) bo'lsa xabar biroz kutadi.
- `backfill_images`: hodisa rasmi (kontur bilan) kelganda xabarga qo'yadi; rasm kutilayotganda
  xabarni orqaga suradi; oxirgi chora - kamera yozuvidan kadr olish.
- `event_image(e, None)`: sessiyasiz hodisa uchun konturli nusxa rasm yoniga yoziladi.
- `HealthStage`: kamera hodisasi oxirgi kadr bilan yoziladi.
"""

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from app.notify.messages import notify_event
from app.notify.telegram import backfill_images, enqueue
from app.storage.db import SessionLocal
from app.storage.models import (
    Event,
    EventStatus,
    EventType,
    TelegramChat,
    TelegramChatStatus,
    TelegramMessage,
)
from app.storage.settings import put_setting
from tests.conftest import requires_db

pytestmark = requires_db

AT = datetime(2026, 12, 17, 9, 0, 0, tzinfo=UTC)


def _configure():
    from app.notify.telegram import TelegramSettings

    with SessionLocal() as db:
        put_setting(db, "telegram", TelegramSettings(bot_token="T"))
        db.add(
            TelegramChat(
                chat_id=42,
                title="Kassa guruhi",
                kind="group",
                status=TelegramChatStatus.approved,
                member_status="member",
                event_types=["after_hours", "desk_take", "camera_offline"],
            )
        )
        db.commit()


def _event(db, **kw) -> Event:
    e = Event(type=EventType.after_hours, at=AT, camera_id="cam-general", **kw)
    db.add(e)
    db.commit()
    return e


def test_pending_orphan_message_waits_for_image(client):
    """Rasm MediaWorker'da tayyorlanmoqda: xabar darhol emas, biroz kutadi."""
    _configure()
    with SessionLocal() as db:
        e = _event(db, status=EventStatus.pending)
        assert notify_event(db, e) == 1
        db.commit()
        m = db.query(TelegramMessage).one()
        assert m.image_path is None
        assert m.next_try_at > datetime.now(UTC)


def test_backfill_sets_image_when_event_ready(client, tmp_path):
    """Hodisa rasmi tayyor: xabar oldin rasmsiz ketmasdan rasm bilan yuboriladi."""
    _configure()
    img = tmp_path / "shot.jpg"
    cv2.imwrite(str(img), np.zeros((60, 80, 3), np.uint8))
    with SessionLocal() as db:
        e = _event(db, status=EventStatus.confirmed, image_path=str(img))
        enqueue(db, "x", event_id=e.id)
        db.commit()
        assert backfill_images(db) == 1
        m = db.query(TelegramMessage).one()
        assert m.image_path == str(img)  # kontur ma'lumoti yo'q: asl rasm


def test_backfill_draws_contour_for_orphan(client, tmp_path):
    """Kontur ma'lumoti bor sessiyasiz hodisa: konturli nusxa rasm yoniga yoziladi."""
    from app.config import get_settings
    from app.notify.sessionfeed import event_image

    _configure()
    img = tmp_path / "shot.jpg"
    cv2.imwrite(str(img), np.zeros((60, 80, 3), np.uint8))
    with SessionLocal() as db:
        e = _event(
            db,
            status=EventStatus.confirmed,
            image_path=str(img),
            data={"focus": [[[10, 10], [50, 10], [50, 40], [10, 40]]]},
        )
        enqueue(db, "x", event_id=e.id)
        db.commit()
        assert backfill_images(db) == 1
        m = db.query(TelegramMessage).one()
        assert m.image_path != str(img)
        marked = Path(m.image_path)
        assert marked.is_file()
        day = e.at.astimezone().strftime("%Y-%m-%d")
        assert marked == get_settings().data_dir / "events" / day / f"marked-{e.id}.jpg"
        assert event_image(e, None) == str(marked)


def test_backfill_delays_while_event_pending(client):
    """Rasm kutilmoqda: xabar har siklda biroz orqaga suriladi, rasmsiz ketmaydi."""
    _configure()
    with SessionLocal() as db:
        e = _event(db, status=EventStatus.pending)
        enqueue(db, "x", event_id=e.id)
        db.commit()
        before = db.query(TelegramMessage).one().next_try_at
        assert backfill_images(db) == 1
        m = db.query(TelegramMessage).one()
        assert m.image_path is None
        assert m.next_try_at > before


def test_backfill_grabs_frame_from_recording(client, tmp_path, monkeypatch):
    """Oxirgi chora: yozuvdan kadr olinadi (ffmpeg testda almashtirilgan)."""
    from app.config import get_settings

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()

    def fake_grab(cam_dir, at, out, width=1600):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\xff\xd8\xff\xd9")
        return out

    monkeypatch.setattr("app.capture.recorder.grab_frame", fake_grab)
    _configure()
    with SessionLocal() as db:
        e = Event(
            type=EventType.camera_offline,
            at=AT,
            camera_id="cam-general",
            status=EventStatus.confirmed,
        )
        db.add(e)
        db.commit()
        enqueue(db, "x", event_id=e.id)
        db.commit()
        assert backfill_images(db) == 1
        m = db.query(TelegramMessage).one()
        assert m.image_path and Path(m.image_path).is_file()
        assert Path(m.image_path).parent == tmp_path / "events" / AT.astimezone().strftime(
            "%Y-%m-%d"
        )
    get_settings.cache_clear()


def test_camera_event_gets_snapshot(client, tmp_path):
    """Kamera hodisasi yozilganda oxirgi kadr hodisa rasmi bo'ladi."""
    from app.notify.telegram import SETTINGS_KEY, TelegramSettings
    from app.vision.healthstage import HealthStage
    from tests.test_camhealth import BASE, WARM, cfg, noisy, shifted

    with SessionLocal() as db:
        put_setting(db, SETTINGS_KEY, TelegramSettings(bot_token="x"))
        db.add(
            TelegramChat(
                chat_id=-100,
                title="Nazorat",
                kind="group",
                status=TelegramChatStatus.approved,
                member_status="member",
                event_types=["camera_moved"],
            )
        )
        db.commit()
    st = HealthStage(
        ["cam-general"], SessionLocal, None, cfg(notify_cooldown_s=3600), data_dir=tmp_path
    )
    t = 1000.0

    def feed(img, n):
        nonlocal t
        for _ in range(n):
            st.observe("cam-general", noisy(img))
            t += 0.5
            st.tick({"cam-general": True}, t)

    feed(BASE, WARM)
    for _ in range(2):
        feed(shifted(BASE, 30, 12), 12)
        feed(BASE, 12)
    with SessionLocal() as db:
        evs = db.query(Event).order_by(Event.id).all()
        assert [e.type.value for e in evs] == ["camera_moved", "camera_moved"]
        assert all(e.image_path and Path(e.image_path).is_file() for e in evs)
        msgs = db.query(TelegramMessage).order_by(TelegramMessage.id).all()
        assert len(msgs) == 2
        assert msgs[0].image_path  # boshlanish xabari: rasm hodisa bilan darhol ketadi
        assert msgs[1].image_path is None  # "joyiga qaytdi": rasm yo'q, backfill topadi
        # notifier backfill "qaytdi" xabariga ham hodisa rasmini biriktiradi
        assert backfill_images(db) == 1
        assert all(m.image_path for m in db.query(TelegramMessage))
