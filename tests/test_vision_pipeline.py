import json
import threading
from types import SimpleNamespace

import numpy as np

from app.capture.source import Frame
from app.storage.db import SessionLocal
from app.storage.models import Track as TrackRow
from app.vision.main import CameraWorker, Pipeline, TrackStore
from app.web.security import get_redis
from tests.conftest import requires_db
from tests.webutil import Client

pytestmark = requires_db


class FakeSource:
    """Har chaqiriqda keyingi kadr; odam 0..2 s ko'rinadi, keyin yo'qoladi."""

    def __init__(self, n=120, fps=20.0):
        self.i = -1
        self.n = n
        self.fps = fps
        self.stats = SimpleNamespace(fps=fps, connected=True)
        self.img = np.zeros((360, 640, 3), np.uint8)

    def latest(self):
        if self.i + 1 >= self.n:
            return None
        self.i += 2 if self.i == 10 else 1  # bitta kadr tashlab ketiladi
        return Frame(self.img, 1000.0 + self.i / self.fps, self.i)


class FakeDetector:
    name = "fake"

    def __call__(self, images):
        return [self.dets() for _ in images]

    def dets(self):
        return self.cur


class FakePose:
    name = "fake"

    def __call__(self, images, boxes):
        return [np.ones((len(b), 17, 3), np.float32) for b in boxes]


def test_pipeline_publishes_and_persists(client: Client):
    det = FakeDetector()
    src = FakeSource()
    w = CameraWorker("cam-general", src)
    pipe = Pipeline(det, FakePose(), [w], get_redis(), TrackStore())
    while batch := pipe.collect():
        f = batch[0][1]
        t = f.ts - 1000.0
        det.cur = (
            np.array([[100 + 20 * t, 50, 160 + 20 * t, 250, 0.9]], np.float32)
            if t < 2
            else np.zeros((0, 5), np.float32)
        )
        pipe.step(batch)
        if f.index == 20:
            js = json.loads(get_redis().get("kassa3:vision:cam-general"))
            assert js["tracks"][0]["id"] == 1 and len(js["tracks"][0]["kps"]) == 17
    pipe.run(threading.Event(), duration=0.01)  # oxirida flush
    assert w.stats.dropped == 1
    st = json.loads(get_redis().get("kassa3:vision_status:cam-general"))
    assert st["processed"] == w.stats.processed
    with SessionLocal() as db:
        assert db.query(TrackRow).count() == 0  # sessiyasiz tashrif: trek ham yozilmaydi


def test_track_of_a_session_is_stored(client: Client):
    from datetime import UTC, datetime

    from app.storage.models import PersonSession

    with SessionLocal() as db:
        s = PersonSession(started_at=datetime.now(UTC))
        db.add(s)
        db.commit()
        sid = s.id
    w = CameraWorker("cam-general", FakeSource())
    store = TrackStore()
    for pk in (sid, sid + 100):  # ikkinchisining sessiyasi yo'q
        t = w.tracker
        t.update(np.array([[0, 0, 50, 90, 0.9]], np.float32), 1.0)
        (tr,) = t.update(np.array([[0, 0, 50, 90, 0.9]], np.float32), 2.0)
        tr.data["session"] = {"sid": 1, "id": pk}
        for x in t.flush():
            store.ended(w, x)
    store.flush(force=True)
    with SessionLocal() as db:
        (row,) = db.query(TrackRow).all()
        assert row.session_id == sid and row.summary["duration_s"] == 1.0
