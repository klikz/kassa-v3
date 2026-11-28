import httpx

from app.notify.telegram import TelegramSettings, enqueue, process_queue
from app.storage.db import SessionLocal
from app.storage.models import TelegramMessage, TelegramStatus
from app.storage.settings import put_setting
from tests.conftest import requires_db
from tests.webutil import Client

pytestmark = requires_db


def _configure(**kw):
    with SessionLocal() as db:
        cfg = TelegramSettings(enabled=True, silent_mode=False, bot_token="T", chat_id="42", **kw)
        put_setting(db, "telegram", cfg)
        db.commit()


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_queue_survives_network_outage_then_sends(client: Client):
    _configure()
    with SessionLocal() as db:
        enqueue(db, "birinchi")
        enqueue(db, "ikkinchi")
        db.commit()

    def down(_req):
        raise httpx.ConnectError("internet yo'q")

    with SessionLocal() as db:
        st = process_queue(db, _client(down))
    assert st == {"sent": 0, "retry": 1, "failed": 0}

    sent = []

    def up(req):
        sent.append(req.url.path)
        return httpx.Response(200, json={"ok": True})

    with SessionLocal() as db:
        # qayta urinish vaqti kelishini kutmasdan, vaqtni o'tkazib yuboramiz
        for m in db.query(TelegramMessage):
            m.next_try_at = m.created_at
        db.commit()
        st = process_queue(db, _client(up))
        assert st["sent"] == 2
        assert all(m.status == TelegramStatus.sent for m in db.query(TelegramMessage))
    assert sent == ["/botT/sendMessage"] * 2


def test_permanent_error_marks_failed(client: Client):
    _configure()
    with SessionLocal() as db:
        enqueue(db, "x")
        db.commit()
        st = process_queue(
            db, _client(lambda r: httpx.Response(400, json={"description": "chat not found"}))
        )
        assert st["failed"] == 1
        m = db.query(TelegramMessage).one()
        assert "chat not found" in m.last_error


def test_silent_mode_and_event_filter(client: Client):
    _configure(event_types=["after_hours"])
    with SessionLocal() as db:
        assert enqueue(db, "x", event_type="handshake") is None
        assert enqueue(db, "x", event_type="after_hours") is not None
    with SessionLocal() as db:
        put_setting(db, "telegram", TelegramSettings(enabled=True, silent_mode=True))
        db.commit()
        assert enqueue(db, "x", event_type="after_hours") is None


def test_settings_api_masks_token(client: Client):
    client.login("admin", "admin123")
    r = client.put(
        "/api/settings/telegram", json={"enabled": True, "chat_id": "-100", "bot_token": "123:ABC"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["has_token"] and body["token_source"] == "panel"
    assert "123:ABC" not in r.text
    # token yuborilmasa o'zgarmaydi
    r = client.put("/api/settings/telegram", json={"enabled": False, "chat_id": "-100"})
    assert r.json()["has_token"]
