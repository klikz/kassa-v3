import httpx

from app.notify.telegram import TelegramSettings, enqueue, poll_updates, process_queue
from app.storage.db import SessionLocal
from app.storage.models import TelegramChat, TelegramChatStatus, TelegramMessage, TelegramStatus
from app.storage.settings import put_setting
from tests.conftest import requires_db
from tests.webutil import Client

pytestmark = requires_db


def _configure(event_types=("after_hours",), **kw):
    with SessionLocal() as db:
        cfg = TelegramSettings(bot_token="T", bot_id=1, **kw)
        put_setting(db, "telegram", cfg)
        db.add(
            TelegramChat(
                chat_id=42,
                title="Kassa guruhi",
                kind="group",
                status=TelegramChatStatus.approved,
                event_types=list(event_types),
            )
        )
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


def test_single_permission_and_no_silent_mode(client: Client):
    _configure(event_types=["after_hours"])
    with SessionLocal() as db:
        db.add(TelegramChat(chat_id=7, title="Kutilmoqda", kind="group"))  # pending
        db.add(
            TelegramChat(
                chat_id=8,
                title="Chiqarilgan",
                kind="group",
                member_status="kicked",
                status=TelegramChatStatus.approved,
                event_types=["after_hours"],
            )
        )
        db.commit()
        msgs = enqueue(db, "x", image_path="a.jpg")
        # ruxsatli va bot turgan chatga hamma xabar rasmi bilan (hodisa turi tanlanmaydi)
        assert [(m.chat_id, m.image_path) for m in msgs] == [("42", "a.jpg")]
    # eski sozlamadagi `silent_mode` / `enabled` e'tiborga olinmaydi: xabar baribir ketadi
    with SessionLocal() as db:
        from app.storage.models import Setting

        db.merge(Setting(key="telegram", value={"enabled": False, "silent_mode": True,
                                                "bot_token": "T"}))
        db.commit()
        assert [m.chat_id for m in enqueue(db, "x")] == ["42"]


def _updates_server(updates, calls):
    def handler(req):
        calls.append(req)
        if req.url.path.endswith("/getUpdates"):
            return httpx.Response(200, json={"ok": True, "result": updates})
        if req.url.path.endswith("/getMe"):
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": {"id": 99, "username": "kassa_bot", "first_name": "Kassa"},
                },
            )
        return httpx.Response(200, json={"ok": True, "result": {}})

    return handler


def _member_update(uid, chat, status):
    return {
        "update_id": uid,
        "my_chat_member": {
            "chat": chat,
            "from": {"id": 5, "first_name": "Ali", "username": "ali"},
            "new_chat_member": {"status": status},
        },
    }


def test_poll_discovers_chats_and_tracks_membership(client: Client):
    with SessionLocal() as db:
        put_setting(db, "telegram", TelegramSettings(bot_token="T", bot_id=99))
        db.commit()
    grp = {"id": -500, "type": "group", "title": "Kassa nazorat"}
    calls: list = []
    updates = [
        _member_update(10, grp, "member"),
        {
            "update_id": 11,
            "message": {
                "chat": {"id": 77, "type": "private", "first_name": "Vali"},
                "from": {"id": 77, "first_name": "Vali"},
                "text": "/start",
            },
        },
    ]
    with SessionLocal() as db:
        assert poll_updates(db, _client(_updates_server(updates, calls))) == 2
    with SessionLocal() as db:
        chats = {c.chat_id: c for c in db.query(TelegramChat)}
        assert chats[-500].title == "Kassa nazorat"
        assert chats[-500].status == TelegramChatStatus.pending
        assert chats[-500].added_by == "Ali (@ali)"
        assert chats[77].kind == "private" and chats[77].title == "Vali"
    # keyingi so'rov offset bilan; guruh supergroup bo'ldi, keyin bot chiqarildi
    calls.clear()
    updates = [
        {"update_id": 12, "message": {"chat": grp, "migrate_to_chat_id": -100500}},
        _member_update(
            13, {"id": -100500, "type": "supergroup", "title": "Kassa nazorat 2"}, "kicked"
        ),
    ]
    with SessionLocal() as db:
        poll_updates(db, _client(_updates_server(updates, calls)))
    assert "offset=12" in calls[0].content.decode()
    with SessionLocal() as db:
        c = db.query(TelegramChat).filter_by(chat_id=-100500).one()
        assert c.title == "Kassa nazorat 2" and c.member_status == "kicked"
        assert db.query(TelegramChat).filter_by(chat_id=-500).count() == 0


def test_chat_api_flow(client: Client, monkeypatch):
    import app.web.routes.settings as routes

    grp = {"id": -500, "type": "group", "title": "Kassa nazorat"}
    calls: list = []
    handler = _updates_server([_member_update(1, grp, "administrator")], calls)
    monkeypatch.setattr(routes, "_client", lambda: _client(handler))

    client.login("admin", "admin123")
    assert client.post("/api/settings/telegram/chats/refresh").status_code == 409
    r = client.put("/api/settings/telegram/token", json={"bot_token": "123:SECRET"})
    assert r.status_code == 200, r.text
    assert r.json()["bot_username"] == "kassa_bot"
    assert "SECRET" not in r.text
    assert "SECRET" not in client.get("/api/settings/telegram").text

    chats = client.post("/api/settings/telegram/chats/refresh").json()
    assert [(c["title"], c["status"], c["active"]) for c in chats] == [
        ("Kassa nazorat", "pending", True)
    ]
    pk = chats[0]["id"]
    r = client.patch(f"/api/settings/telegram/chats/{pk}", json={"status": "approved"})
    assert r.status_code == 200 and r.json()["status"] == "approved"
    assert "event_types" not in r.json()

    r = client.post(f"/api/settings/telegram/chats/{pk}/test")
    assert r.json() == {"status": "sent", "error": None}
    sent = [c for c in calls if c.url.path.endswith("/sendMessage")]
    assert "chat_id=-500" in sent[0].content.decode()

    assert client.delete(f"/api/settings/telegram/chats/{pk}").status_code == 204
    assert client.get("/api/settings/telegram/chats").json() == []


def test_bad_token_rejected(client: Client, monkeypatch):
    import app.web.routes.settings as routes

    monkeypatch.setattr(
        routes,
        "_client",
        lambda: _client(
            lambda r: httpx.Response(401, json={"ok": False, "description": "Unauthorized"})
        ),
    )
    client.login("admin", "admin123")
    r = client.put("/api/settings/telegram/token", json={"bot_token": "bad"})
    assert r.status_code == 422 and "Unauthorized" in r.json()["detail"]
    assert not client.get("/api/settings/telegram").json()["has_token"]
