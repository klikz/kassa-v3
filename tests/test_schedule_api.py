from tests.conftest import requires_db
from tests.webutil import Client

pytestmark = requires_db


def test_schedule_crud(client: Client):
    client.login("admin", "admin123")
    week = [{"weekday": d, "start": "09:00", "end": "18:00"} for d in range(5)]
    r = client.put("/api/schedule/weekly", json=week)
    assert r.status_code == 200 and len(r.json()["weekly"]) == 5
    assert (
        client.put(
            "/api/schedule/weekly", json=[{"weekday": 7, "start": "09:00", "end": "10:00"}]
        ).status_code
        == 422
    )
    h = client.post(
        "/api/schedule/holidays", json={"day": "2026-12-08", "name": "Konstitutsiya kuni"}
    )
    assert h.status_code == 201
    assert client.post("/api/schedule/holidays", json={"day": "2026-12-08"}).status_code == 409
    assert len(client.get("/api/schedule").json()["holidays"]) == 1
    assert client.delete(f"/api/schedule/holidays/{h.json()['id']}").status_code == 204
