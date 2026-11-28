import subprocess

import pytest

from tests.conftest import requires_db
from tests.webutil import Client

pytestmark = requires_db


@pytest.fixture
def admin(client: Client) -> Client:
    client.login("admin", "admin123")
    return client


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("cam") / "kassa.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25:duration=1",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip
    return path


def test_seeded_k1_cameras(admin: Client):
    cams = {c["id"]: c for c in admin.get("/api/cameras").json()}
    assert cams["cam-general"]["host"] == "192.168.0.52"
    assert cams["cam-k1-customer"]["host"] == "192.168.0.24"
    assert cams["cam-k1-cashier"]["host"] == "192.168.0.21"
    assert cams["cam-k1-cashier"]["role"] == "cashier"
    url = cams["cam-k1-cashier"]["stream_url"]
    assert url.endswith("192.168.0.21:554/Streaming/Channels/101")
    # parol hech qachon javobda bo'lmaydi
    assert "password" not in str(cams).lower()


def test_file_camera_snapshot_and_zones(admin: Client, video):
    body = {"id": "cam-test", "name": "Test", "role": "cashier", "till": 2,
            "source_kind": "file", "source_path": str(video)}  # fmt: skip
    assert admin.post("/api/cameras", json=body).status_code == 201
    r = admin.get("/api/cameras/cam-test/snapshot?refresh=1")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    zones = [
        {"name": "Stol", "purpose": "desk", "kind": "polygon",
         "points": [[0.1, 0.5], [0.9, 0.5], [0.9, 0.9], [0.1, 0.9]]},
        {"name": "Chegara", "purpose": "entry_line", "kind": "line",
         "points": [[0, 0.3], [1, 0.3]]},
    ]  # fmt: skip
    r = admin.put("/api/cameras/cam-test/zones", json=zones)
    assert r.status_code == 200, r.text
    assert [z["purpose"] for z in admin.get("/api/cameras/cam-test/zones").json()] == [
        "desk",
        "entry_line",
    ]
    # almashtirish: eski zonalar o'chadi
    admin.put("/api/cameras/cam-test/zones", json=zones[:1])
    assert len(admin.get("/api/cameras/cam-test/zones").json()) == 1


def test_validation(admin: Client):
    bad_line = [{"name": "x", "purpose": "entry_line", "kind": "line", "points": [[0, 0]]}]
    assert admin.put("/api/cameras/cam-general/zones", json=bad_line).status_code == 422
    out = [{"name": "x", "purpose": "desk", "kind": "polygon", "points": [[0, 0], [2, 0], [0, 1]]}]
    assert admin.put("/api/cameras/cam-general/zones", json=out).status_code == 422
    leak = {"id": "cam-x", "name": "x", "role": "general",
            "rtsp_url": "rtsp://u:p@1.2.3.4/stream"}  # fmt: skip
    assert admin.post("/api/cameras", json=leak).status_code == 422
    no_till = {"id": "cam-y", "name": "y", "role": "customer", "host": "1.2.3.4"}
    assert admin.post("/api/cameras", json=no_till).status_code == 422


def test_unreachable_camera_snapshot_502(admin: Client):
    body = {"id": "cam-dead", "name": "x", "role": "general", "host": "127.0.0.1", "port": 1}
    admin.post("/api/cameras", json=body)
    r = admin.get("/api/cameras/cam-dead/snapshot")
    assert r.status_code == 502
    st = {c["id"]: c for c in admin.get("/api/cameras").json()}["cam-dead"]["status"]
    assert st["snapshot_ok"] is False
