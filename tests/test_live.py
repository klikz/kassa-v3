"""Jonli kuzatuv: kadr chizish, nashr qilish va kadr/holat API."""

import json
from types import SimpleNamespace

import cv2
import numpy as np

from app.vision.live import FRAME, WATCH, LivePublisher, render, track_label
from app.web.security import get_redis_bytes
from tests.conftest import requires_db
from tests.webutil import Client


def trk(**data):
    return SimpleNamespace(id=3, box=np.array([10, 10, 100, 200.0]), det_index=0, data=data)


def test_track_label():
    t = trk(person={"name": "Ali", "method": "KIYIM", "conf": 0.87},
            session={"id": 12, "method": "KIYIM", "conf": 0.87, "ambiguous": False})  # fmt: skip
    assert track_label(t) == ("Ali · S12 · KIYIM 87%", "KIYIM")
    t2 = trk(session={"id": 5, "method": "NOANIQ", "conf": 0.5, "ambiguous": True})
    assert track_label(t2) == ("#3 · S5? · NOANIQ 50%", "NOANIQ")
    assert track_label(trk()) == ("#3", "")


def test_render_draws_box():
    img = np.zeros((1080, 1920, 3), np.uint8)
    out = render(img, [trk(person={"name": "Ali", "method": "YUZ", "conf": 0.9})])
    assert out.shape == (540, 960, 3) and out.any()


@requires_db
def test_publish_only_when_watched_and_api(client: Client):
    r = get_redis_bytes()
    pub = LivePublisher(r)
    frame = np.full((360, 640, 3), 90, np.uint8)
    pub.publish([("cam-general", frame, [trk()])])
    assert r.get(FRAME + "cam-general") is None  # hech kim ko'rmayapti
    r.set(WATCH + "cam-general", "1", ex=5)
    pub.checked = 0
    pub.publish([("cam-general", frame, [trk()])])
    jpg = r.get(FRAME + "cam-general")
    # paketda faqat boshqa kamera bo'lgan siklda tekshirilsa ham ko'rilayotgan kamera unutilmaydi
    r.delete(FRAME + "cam-general")
    pub.checked, pub.last = 0, {}
    pub.publish([("cam-k1-cashier", frame, [])])
    pub.publish([("cam-general", frame, [trk()])])
    assert r.get(FRAME + "cam-general") is not None
    assert cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape[1] == 960

    r.set(
        "kassa3:vision:cam-general",
        json.dumps(
            {
                "size": [640, 360],
                "ts": 1.0,
                "tracks": [
                    {"id": 3, "box": [1, 2, 3, 4], "person": {"name": "Ali"}, "kps": [[0, 0, 1]]}
                ],
            }
        ),
    )
    r.set("kassa3:floor", json.dumps({"ts": 1.0, "tracks": [{"gid": 1, "x": 2, "y": 3}]}))
    client.login("admin", "admin123")
    st = client.get("/api/live/state").json()
    cam = st["cameras"]["cam-general"]
    assert cam["tracks"][0]["person"]["name"] == "Ali" and "kps" not in cam["tracks"][0]
    assert st["floor"]["tracks"][0]["gid"] == 1
    assert client.get("/api/live/nope/frame").status_code == 404
    r.set(FRAME + "cam-general", b"jpg-1")
    got = client.get("/api/live/cam-general/frame")
    assert got.status_code == 200 and got.content == b"jpg-1" and r.get(WATCH + "cam-general")
    tag = got.headers["etag"]
    assert client.get("/api/live/cam-general/frame", params={"after": tag}).status_code == 204
    r.set(FRAME + "cam-general", b"jpg-2")
    assert client.get("/api/live/cam-general/frame", params={"after": tag}).content == b"jpg-2"
    cams = client.get("/api/live/cameras").json()
    assert {c["id"] for c in cams} >= {"cam-general"} and set(cams[0]) == {
        "id",
        "name",
        "role",
        "till",
    }
