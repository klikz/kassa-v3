"""Boshqaruv paneli, amallar jurnali va saqlash muddati."""

import inspect
from datetime import UTC, datetime, timedelta

from fastapi.routing import APIRoute

from app.storage.db import SessionLocal
from app.storage.models import (
    AppearanceSample,
    Event,
    EventType,
    FaceEmbedding,
    Person,
    PersonRole,
    PersonSession,
    Track,
)
from app.storage.retention import RetentionSettings, purge_db
from tests.conftest import requires_db
from tests.webutil import Client

# O'zgartiruvchi, lekin admin sozlamasini o'zgartirmaydigan endpointlar (audit shart emas)
NO_AUDIT = {
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/password",  # o'z sessiyasi/paroli
    "/api/settings/telegram/chats/refresh",  # faqat Telegram'dan o'qish
    "/api/settings/telegram/chats/{chat_pk}/test",  # sinov xabari
    "/api/calibrations/preview",
    "/api/floorplan/coverage",  # hisoblash, saqlamaydi
}


def test_every_mutating_endpoint_writes_audit():
    """Natija: har admin o'zgarishi auditda. Yangi endpoint qo'shilsa ham tekshiriladi."""
    import importlib
    import pkgutil

    import app.web.routes as pkg

    # barcha route modullari avtomatik (yangi modul qo'shilsa ham tekshiriladi)
    mods = [importlib.import_module(f"app.web.routes.{m.name}")
            for m in pkgutil.iter_modules(pkg.__path__)]  # fmt: skip
    routers = [rt for m in mods for rt in (getattr(m, "router", None), getattr(m, "public", None))]
    all_routes = [r for rt in routers if rt for r in rt.routes]
    checked = 0
    missing = []
    for r in all_routes:
        if not isinstance(r, APIRoute) or not (r.methods - {"GET", "HEAD", "OPTIONS"}):
            continue
        checked += 1
        if r.path in NO_AUDIT:
            continue
        src = inspect.getsource(r.endpoint)
        if "audit(" not in src:
            missing.append(f"{sorted(r.methods)} {r.path}")
    assert checked > 30 and missing == []


@requires_db
def test_dashboard_and_audit_api(client: Client):
    now = datetime.now(UTC)
    with SessionLocal() as db:
        db.add(PersonSession(started_at=now, ambiguous=True))
        db.add(Event(type=EventType.desk_take, at=now, camera_id="cam-k1-cashier"))
        db.commit()
    client.login("admin", "admin123")
    d = client.get("/api/dashboard").json()
    assert d["sessions_today"] == 1 and d["open_sessions"] == 1 and d["ambiguous_today"] == 1
    assert d["events_today"] == {"desk_take": 1} and d["unreviewed_events"] == 1
    assert sum(d["sessions_by_hour"]) == 1 and len(d["sessions_by_hour"]) == 24
    assert {c["id"] for c in d["cameras"]} >= {"cam-general"}
    assert d["recent_events"][0]["type"] == "desk_take"

    s = client.get("/api/settings/retention").json()
    assert client.put("/api/settings/retention", json={**s, "clips_days": 60}).status_code == 200
    s2 = client.get("/api/settings/sessions").json()
    assert client.put("/api/settings/sessions", json={**s2, "return_s": 60}).status_code == 200
    page = client.get("/api/audit").json()
    acts = [x["action"] for x in page["items"]]
    assert acts[:2] == ["settings_sessions", "settings_retention"]
    assert page["items"][1]["details"]["clips_days"] == 60
    f = client.get("/api/audit", params={"action": "settings_retention"}).json()
    assert f["total"] == 1 and "settings_sessions" in f["actions"]


@requires_db
def test_retention_purges_old_samples_tracks_and_guest_faces(client, tmp_path):
    now = datetime.now(UTC)
    old = now - timedelta(days=400)
    img = tmp_path / "a.jpg"
    img.write_bytes(b"x")
    with SessionLocal() as db:
        g = Person(name="Mehmon #1", role=PersonRole.guest, last_seen_at=old)
        st = Person(name="Ali", role=PersonRole.cashier, last_seen_at=old)
        s = PersonSession(started_at=old)
        db.add_all([g, st, s])
        db.flush()
        db.add_all([
            AppearanceSample(session_id=s.id, model="m", vector=b"x", image_path=str(img),
                             captured_at=old),
            Track(camera_id="cam-general", local_id=1, started_at=old, ended_at=old),
            Track(camera_id="cam-general", local_id=2, started_at=now),
            FaceEmbedding(person_id=g.id, model="m", vector=b"x"),
            FaceEmbedding(person_id=st.id, model="m", vector=b"x"),
        ])  # fmt: skip
        db.commit()
        out = purge_db(db, RetentionSettings(), now)
        assert out == {"samples": 1, "tracks": 1, "guest_faces": 1, "videos": 0}
        assert not img.exists()
        assert db.query(FaceEmbedding).one().person_id == st.id  # xodim yuzi qoladi
        assert db.query(PersonSession).count() == 1


def test_sysmon_warnings():
    from app.logic.sysmon import warnings

    w = warnings({"free_gb": 50, "free_ratio": 0.05}, [{"temp_c": 90}], True,
                 {"cam-a": {"recording": False, "record_error": "uzildi"},
                  "cam-b": {"recording": True}})  # fmt: skip
    assert len(w) == 4 and any("admin123" in x for x in w) and any("cam-a" in x for x in w)
    assert warnings({"free_ratio": 0.5}, [{"temp_c": 50}], False, {}) == []


@requires_db
def test_dashboard_system_block_and_disk_alert(client: Client, monkeypatch):
    import app.logic.sysmon as sysmon
    from app.notify import telegram
    from app.notify.telegram import SETTINGS_KEY, TelegramSettings
    from app.storage.models import TelegramChat, TelegramChatStatus, TelegramMessage
    from app.storage.settings import put_setting

    client.login("admin", "admin123")
    d = client.get("/api/dashboard").json()
    assert d["system"]["disk"]["total_gb"] > 0
    assert any("admin123" in w for w in d["system"]["warnings"])  # testda standart parol

    monkeypatch.setattr(sysmon, "disk_stats", lambda p: {"total_gb": 100, "free_gb": 3,
                                                        "free_ratio": 0.03})  # fmt: skip
    with SessionLocal() as db:
        put_setting(db, SETTINGS_KEY, TelegramSettings(enabled=True, silent_mode=False,
                                                       bot_token="x"))  # fmt: skip
        db.add(
            TelegramChat(
                chat_id=-3,
                title="N",
                kind="group",
                member_status="member",
                status=TelegramChatStatus.approved,
                event_types=[],
            )
        )
        db.commit()
        assert telegram.check_disk(db) == 1
        db.commit()
        assert telegram.check_disk(db) == 0  # kuniga bir marta
        assert "Diskda joy kam" in db.query(TelegramMessage).one().text


@requires_db
def test_vision_width_settings(client: Client):
    client.login("admin", "admin123")
    assert client.get("/api/settings/vision").json() == {"widths": {}, "tracker": "bytetrack"}
    r = client.put("/api/settings/vision", json={"widths": {"cam-general": 2560}})
    assert r.status_code == 200 and r.json()["widths"]["cam-general"] == 2560
    assert client.put("/api/settings/vision", json={"widths": {"x": 1000}}).status_code == 422
