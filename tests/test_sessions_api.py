"""Sessiyalar va hodisalar API: filtrlar, vaqt chizig'i, tekshiruv, ko'chirish."""

from datetime import UTC, datetime, timedelta

from app.storage.db import SessionLocal
from app.storage.models import (
    AppearanceSample,
    AuditLog,
    Event,
    EventType,
    Person,
    PersonRole,
    PersonSession,
    SessionLink,
    SessionStatus,
    Track,
    UserRole,
)
from tests.conftest import requires_db
from tests.webutil import Client, make_user

pytestmark = requires_db


def _seed(tmp_path):
    now = datetime.now(UTC)
    img = tmp_path / "s.jpg"
    img.write_bytes(b"\xff\xd8jpg")
    with SessionLocal() as db:
        ali = Person(name="Ali", role=PersonRole.cashier)
        db.add(ali)
        db.flush()
        s1 = PersonSession(
            person_id=ali.id, started_at=now - timedelta(hours=1),
            ended_at=now - timedelta(minutes=50), status=SessionStatus.closed, faceless=False,
        )  # fmt: skip
        s2 = PersonSession(started_at=now - timedelta(minutes=10), ambiguous=True)
        db.add_all([s1, s2])
        db.flush()
        db.add_all([
            SessionLink(session_id=s1.id, person_id=ali.id, methods=["KUZATUV"], confidence=1,
                        at=s1.started_at, evidence={"gid": 1, "cameras": {"cam-general": 1}}),
            SessionLink(session_id=s1.id, person_id=ali.id, methods=["KIYIM"], confidence=0.8,
                        at=s1.started_at + timedelta(minutes=2),
                        candidates=[{"session_id": s2.id, "app": 0.7}]),
            SessionLink(session_id=s2.id, methods=["NOANIQ"], confidence=0.5, at=s2.started_at),
            AppearanceSample(session_id=s1.id, camera_id="cam-general", model="m", vector=b"x",
                             view="old", image_path=str(img), captured_at=s1.started_at),
            Track(camera_id="cam-general", local_id=1, started_at=s1.started_at,
                  session_id=s1.id),
            Event(type=EventType.session_open, at=s1.started_at, session_id=s1.id,
                  person_id=ali.id),
            Event(type=EventType.desk_take, at=s1.started_at + timedelta(minutes=5),
                  session_id=s1.id, person_id=ali.id, confidence=0.9,
                  camera_id="cam-k1-cashier", image_path=str(img)),
        ])  # fmt: skip
        db.commit()
        return ali.id, s1.id, s2.id


def test_sessions_and_events_api(client: Client, tmp_path, monkeypatch):
    from app.web.routes import sessions as routes

    monkeypatch.setattr(routes, "get_settings", lambda: type("S", (), {"data_dir": tmp_path})())
    _ali, s1, s2 = _seed(tmp_path)
    client.login("admin", "admin123")
    page = client.get("/api/sessions").json()
    assert page["total"] == 2 and page["items"][0]["id"] == s2
    amb = client.get("/api/sessions", params={"ambiguous": "true"}).json()
    assert [x["id"] for x in amb["items"]] == [s2]
    closed = client.get("/api/sessions", params={"status": "closed"}).json()["items"]
    assert [x["id"] for x in closed] == [s1]
    assert closed[0]["person_name"] == "Ali" and closed[0]["duration_s"] == 600
    assert closed[0]["methods"] == ["KUZATUV", "KIYIM"] and closed[0]["event_count"] == 2

    d = client.get(f"/api/sessions/{s1}").json()
    assert [lk["methods"] for lk in d["links"]] == [["KUZATUV"], ["KIYIM"]]
    assert d["links"][1]["candidates"][0]["session_id"] == s2
    assert d["tracks"][0]["camera_id"] == "cam-general" and len(d["samples"]) == 1
    sample = d["samples"][0]["id"]
    assert client.get(f"/api/sessions/{s1}/samples/{sample}/image").status_code == 200
    assert client.get(f"/api/sessions/{s2}/samples/{sample}/image").status_code == 404

    ev = client.get("/api/events", params={"type": "desk_take"}).json()
    assert ev["total"] == 1
    eid = ev["items"][0]["id"]
    assert ev["items"][0]["has_image"]
    assert client.get(f"/api/events/{eid}/image").status_code == 200
    assert client.get(f"/api/events/{eid}/clip").status_code == 404
    r = client.post(f"/api/events/{eid}/review", json={"correct": False, "comment": "soya"})
    assert r.json()["status"] == "rejected" and r.json()["review"]["user"] == "admin"
    assert client.get("/api/events", params={"reviewed": "false"}).json()["total"] == 1
    r = client.post(f"/api/events/{eid}/move", json={"session_id": s2})
    assert r.status_code == 200 and r.json()["session_id"] == s2 and r.json()["person_id"] is None
    assert len(r.json()["reviews"]) == 2
    assert client.post(f"/api/events/{eid}/move", json={"session_id": s2}).status_code == 422
    with SessionLocal() as db:
        assert {a.action for a in db.query(AuditLog)} >= {"event_review", "event_move"}


def test_viewer_can_read_but_not_review(client: Client, tmp_path):
    _ali, s1, _s2 = _seed(tmp_path)
    make_user("kuz", UserRole.viewer)
    client.login("kuz")
    assert client.get(f"/api/sessions/{s1}").status_code == 200
    eid = client.get("/api/events").json()["items"][0]["id"]
    assert client.post(f"/api/events/{eid}/review", json={"correct": True}).status_code == 403
