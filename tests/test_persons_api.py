import cv2
import numpy as np

from app.storage.db import SessionLocal
from app.storage.models import FaceEmbedding, Person, PersonRole
from app.web.security import get_redis
from tests.conftest import requires_db
from tests.test_faces import fake_obs, near, rand_vec
from tests.webutil import Client

pytestmark = requires_db


class FakeEngine:
    def __init__(self):
        self.queue = []

    def from_image(self, img, max_side=1280):
        return self.queue.pop(0) if self.queue else None


def _jpg():
    return cv2.imencode(".jpg", np.full((64, 64, 3), 128, np.uint8))[1].tobytes()


def test_staff_enrollment_flow(client: Client, monkeypatch, tmp_path):
    import app.storage.faces as repo
    import app.web.routes.persons as routes

    eng = FakeEngine()
    monkeypatch.setattr(routes, "_engine", lambda: eng)
    monkeypatch.setattr(repo, "faces_dir", lambda: tmp_path / "faces")
    client.login("admin", "admin123")
    r = client.post("/api/persons", json={"name": "Dilshod", "role": "kassir"})
    assert r.status_code == 201
    pid = r.json()["id"]
    assert r.json()["enrollment"]["complete"] is False

    v = rand_vec()
    ver0 = int(get_redis().get("kassa3:faces_version") or 0)
    eng.queue = [fake_obs(near(v, 0.9), pose=p) for p in ("old", "chap", "o'ng")]
    eng.queue.append(None)  # yuz topilmagan rasm
    files = [("files", (f"{i}.jpg", _jpg(), "image/jpeg")) for i in range(4)]
    r = client.post(f"/api/persons/{pid}/faces", files=files)
    assert [x["ok"] for x in r.json()] == [True, True, True, False]
    assert r.json()[3]["error"] == "Yuz topilmadi"
    assert int(get_redis().get("kassa3:faces_version")) > ver0

    # rakursni qo'lda belgilash va sifatsizni rad etish
    eng.queue = [fake_obs(near(v, 0.9)), fake_obs(near(v, 0.9)), fake_obs(v, q=0.05)]
    files = [("files", (f"{i}.jpg", _jpg(), "image/jpeg")) for i in range(3)]
    r = client.post(f"/api/persons/{pid}/faces", files=files, data={"pose": "yuqori"})
    assert [x["ok"] for x in r.json()] == [True, True, False]
    assert "sifati past" in r.json()[2]["error"]

    d = client.get(f"/api/persons/{pid}").json()
    assert d["enrollment"]["complete"] is True and d["face_count"] == 5
    assert d["enrollment"]["poses"]["yuqori"] == 2
    fid = d["faces"][0]["id"]
    img = client.get(f"/api/persons/{pid}/faces/{fid}/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    # ro'yxatdagi rasm: old rakursli yuzlardan biri
    listed = next(x for x in client.get("/api/persons").json() if x["id"] == pid)
    old = {f["id"] for f in d["faces"] if f["pose"] == "old" and f["has_image"]}
    assert listed["photo_face_id"] in (old or {f["id"] for f in d["faces"]})
    assert d["photo_face_id"] == listed["photo_face_id"]

    assert (
        client.post(f"/api/persons/{pid}/faces", files=files[:1], data={"pose": "yoq"}).status_code
        == 422
    )
    assert client.delete(f"/api/persons/{pid}/faces/{fid}").status_code == 204
    assert client.get(f"/api/persons/{pid}").json()["enrollment"]["complete"] is False

    staff = client.get("/api/persons", params={"role": ["kassir", "kassa_xodimi"]}).json()
    assert [s["name"] for s in staff] == ["Dilshod"]
    r = client.patch(f"/api/persons/{pid}", json={"face_threshold": 0.5, "name": "Dilshod A."})
    assert r.json()["face_threshold"] == 0.5 and r.json()["name"] == "Dilshod A."


def test_face_settings_api(client: Client):
    client.login("admin", "admin123")
    s = client.get("/api/settings/face").json()
    assert s["vote"] == 0.46
    r = client.put("/api/settings/face", json={**s, "vote": 0.5})
    assert r.json()["vote"] == 0.5
    assert client.put("/api/settings/face", json={**s, "vote": 2}).status_code == 422


def test_staff_settings_api_reaches_vision(client: Client):
    from app.storage.db import SessionLocal
    from app.vision.staffstage import StaffStage

    client.login("admin", "admin123")
    s = client.get("/api/settings/staff").json()
    assert s["reacquire_s"] == 30
    assert client.put("/api/settings/staff", json={**s, "reacquire_s": 45}).status_code == 200
    assert client.put("/api/settings/staff", json={**s, "body_ok": 2}).status_code == 422
    stage = StaffStage(appearance=None, session_factory=SessionLocal)
    stage.reload(1e9)
    assert stage.tracker.cfg.reacquire_s == 45


def test_appearance_settings_api(client: Client):
    from app.logic.appearance import AppearanceSettings
    from app.storage.db import SessionLocal
    from app.vision.appearancestage import AppearanceStage

    client.login("admin", "admin123")
    s = client.get("/api/settings/appearance").json()
    assert s["threshold"] == 0.75
    assert client.put("/api/settings/appearance", json={**s, "threshold": 0.7}).status_code == 200
    assert client.put("/api/settings/appearance", json={**s, "margin": 1}).status_code == 422
    stage = AppearanceStage.__new__(AppearanceStage)
    stage.Session, stage.settings_loaded, stage.cfg = SessionLocal, -1e9, AppearanceSettings()
    stage.reload_settings(0.0)
    assert stage.cfg.threshold == 0.7


def test_face_stage_creates_guest_and_recognizes_staff(client: Client, monkeypatch, tmp_path):
    import app.storage.faces as repo
    from app.vision.facestage import FaceStage
    from app.vision.tracker import Track

    monkeypatch.setattr(repo, "faces_dir", lambda: tmp_path / "faces")
    staff_v, guest_v = rand_vec(), rand_vec()
    with SessionLocal() as db:
        p = Person(name="Kassir Ali", role=PersonRole.cashier)
        db.add(p)
        db.flush()
        for _ in range(3):
            repo.add_face(db, p.id, near(staff_v, 0.85), quality=0.9, pose="old", source="upload")
        db.commit()
        staff_id = p.id

    class Eng:
        vec = None

        def from_track(self, frame, box, kps):
            return fake_obs(near(self.vec, 0.8), q=0.8)

    eng = Eng()
    stage = FaceStage(eng, SessionLocal, get_redis())
    stage.cfg.interval_unknown_s = 0
    stage.cfg.interval_known_s = 0
    frame = np.zeros((100, 100, 3), np.uint8)

    def track(tid):
        t = Track.__new__(Track)
        t.id, t.det_index, t.data = tid, 0, {}
        t.kf = type("K", (), {"box": np.array([0, 0, 50, 90], np.float32)})()
        return t

    eng.vec = staff_v
    t1 = track(1)
    for i in range(4):
        stage.process("cam-k1-cashier", frame, [t1], None, 1000 + i)
    assert t1.data["person"]["person_id"] == staff_id
    assert t1.data["person"]["method"] == "YUZ"

    eng.vec = guest_v
    t2 = track(2)
    for i in range(6):  # yangi mehmon uchun 5 ta sifatli kadr
        stage.process("cam-k1-customer", frame, [t2], None, 1000 + i)
    guest = t2.data["person"]
    assert guest["role"] == "mehmon" and guest["person_id"] < 0  # hali faqat xotirada
    with SessionLocal() as db:
        assert db.query(Person).count() == 1

    # o'sha mehmon boshqa kamerada qayta ko'rinadi -> yangi shaxs ochilmaydi
    t3 = track(3)
    for i in range(4):
        stage.process("cam-general", frame, [t3], None, 2000 + i)
    assert t3.data["person"]["person_id"] == guest["person_id"]
    with SessionLocal() as db:
        assert db.query(Person).count() == 1

    # hodisasi bo'ldi: `desk` so'radi -> bazaga yoziladi, treklarda raqami o'zgarmaydi
    from app.vision import guests

    r = get_redis()
    guests.ask(r, guest["person_id"])
    stage.process("cam-general", frame, [t3], None, 2010)
    pid = guests.resolved(r, guest["person_id"])
    with SessionLocal() as db:
        assert db.get(Person, pid).name == f"Mehmon #{pid}"
        assert db.query(FaceEmbedding).filter_by(person_id=pid).count() >= 3
    stage.reload(force=True)  # galereya bazadan qayta yuklandi: odam ikkita bo'lib qolmaydi
    stage.process("cam-general", frame, [t3], None, 2011)
    assert t3.data["person"]["person_id"] == guest["person_id"]
    assert t3.data["person"]["name"] == f"Mehmon #{pid}"
    assert guests.resolved(r, guests.new_id()) is None  # noma'lum raqam
    # uzoq ko'rinmasa unutiladi, bazadagi shaxs haqiqiy raqami bilan qoladi
    stage.identifier.tracks.clear()
    stage.process("cam-general", frame, [], None, 2011 + 4 * 3600)
    stage.reload(force=True)
    assert pid in stage.gallery.names and guest["person_id"] not in stage.gallery.names


def test_merge_moves_faces_sessions_events_and_delete(client: Client, monkeypatch, tmp_path):
    from datetime import UTC, datetime, timedelta

    from app.storage import faces as repo
    from app.storage.models import Event, EventType, PersonSession, SessionLink

    monkeypatch.setattr(repo, "faces_dir", lambda: tmp_path)
    client.login("admin", "admin123")
    now = datetime.now(UTC)
    with SessionLocal() as db:
        a = repo.create_guest(db, now - timedelta(hours=2))
        b = repo.create_guest(db, now)
        img = np.full((112, 112, 3), 100, np.uint8)
        repo.add_face(db, a.id, rand_vec(), quality=0.8, pose="old", image=img)
        fb = repo.add_face(db, b.id, rand_vec(), quality=0.7, pose="chap", image=img)
        s = PersonSession(person_id=b.id, started_at=now)
        db.add(s)
        db.flush()
        db.add(
            SessionLink(session_id=s.id, person_id=b.id, methods=["YUZ"], confidence=0.9, at=now)
        )
        db.add(Event(type=EventType.session_open, at=now, session_id=s.id, person_id=b.id))
        db.commit()
        a_id, b_id, s_id, fb_path = a.id, b.id, s.id, fb.image_path
    assert client.post(f"/api/persons/{a_id}/merge", json={"source_ids": [a_id]}).status_code == 422
    r = client.post(f"/api/persons/{a_id}/merge", json={"source_ids": [b_id]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["face_count"] == 2 and d["session_count"] == 1 and d["event_count"] == 1
    assert d["sessions"][0]["id"] == s_id
    with SessionLocal() as db:
        assert db.get(Person, b_id).merged_into_id == a_id
        assert db.query(SessionLink).one().person_id == a_id
        assert repo.load_gallery(db).names.keys() == {a_id}
    ids = [p["id"] for p in client.get("/api/persons").json()]
    assert a_id in ids and b_id not in ids
    assert client.get(f"/api/persons/{b_id}").json()["merged_into_id"] == a_id
    assert client.post(f"/api/persons/{a_id}/merge", json={"source_ids": [b_id]}).status_code == 409
    with SessionLocal() as db:
        from app.storage.models import AuditLog

        assert db.query(AuditLog).filter_by(action="person_merge").count() == 1
    # o'chirish: yuz vektorlari va rasmlari yo'qoladi, sessiya qoladi
    assert client.delete(f"/api/persons/{a_id}").status_code == 204
    with SessionLocal() as db:
        assert db.query(FaceEmbedding).count() == 0
        assert db.get(PersonSession, s_id).person_id == a_id
    assert not __import__("pathlib").Path(fb_path).exists()
    assert client.get(f"/api/persons/{a_id}").status_code == 404


def test_face_stage_ensemble_backfills_and_toggles(client: Client, monkeypatch, tmp_path):
    import app.storage.faces as repo
    from app.logic.faces import SETTINGS_KEY, FaceSettings
    from app.storage.models import FaceEmbedding
    from app.storage.settings import put_setting
    from app.vision.facestage import FaceStage

    monkeypatch.setattr(repo, "faces_dir", lambda: tmp_path / "faces")
    with SessionLocal() as db:
        p = Person(name="Ali", role=PersonRole.cashier)
        db.add(p)
        db.flush()
        img = np.zeros((112, 112, 3), np.uint8)
        repo.add_face(db, p.id, rand_vec(), quality=0.9, pose="old", image=img)
        db.commit()

    class Eng:
        def second(self, aligned):
            return np.ones(512, np.float32) / np.sqrt(512)

    stage = FaceStage(Eng(), SessionLocal)
    assert stage.ensemble and stage.gallery.vectors.shape == (1, 640)
    assert stage.identifier.cfg.vote == FaceSettings().vote
    with SessionLocal() as db:
        assert db.query(FaceEmbedding).one().vector2 is not None
        put_setting(db, SETTINGS_KEY, FaceSettings(ensemble=False))
        db.commit()
    stage.reload(force=True)
    assert not stage.ensemble and stage.gallery.vectors.shape == (1, 128)
    assert stage.identifier.cfg.vote == FaceSettings().for_mode(False).vote


def test_seat_tally_counts_continuous_presence():
    from datetime import date

    from app.logic.staffhint import SeatTally, totals

    class R(dict):
        def pipeline(self, transaction=False):
            return self

        def hincrbyfloat(self, key, field, v):
            self.setdefault(key, {})
            self[key][field] = self[key].get(field, 0.0) + v

        def expire(self, *_a):
            pass

        def execute(self):
            pass

        def hgetall(self, key):
            return self.get(key, {})

    t = SeatTally()
    for i in range(21):
        t.step(i * 0.5, {7})
    t.step(30.0, {7})  # uzilish: hisoblanmaydi
    t.step(30.5, set())
    assert round(t.pending[7], 1) == 10.0
    r = R()
    t.flush(r, 100.0, date(2026, 11, 30))
    assert totals(r, date(2026, 12, 1)) == {7: {"seconds": 10.0, "days": 1}}


@requires_db
def test_staff_suggestions_lists_long_seated_guests(client):
    from datetime import date

    from app.logic.staffhint import KEY
    from app.storage.db import SessionLocal
    from app.storage.models import Person, PersonRole

    with SessionLocal() as db:
        g, s = Person(name="Mehmon #16"), Person(name="Ali", role=PersonRole.cashier)
        short = Person(name="Mehmon #3")
        db.add_all([g, s, short])
        db.commit()
        ids = g.id, s.id, short.id
    key = KEY + date.today().isoformat()
    r = get_redis()
    r.delete(key)
    r.hset(key, mapping={str(ids[0]): 900, str(ids[1]): 5000, str(ids[2]): 60})
    client.login("admin", "admin123")
    res = client.get("/api/persons/staff-suggestions")
    assert res.status_code == 200, res.text
    assert [(x["id"], x["seat_seconds"]) for x in res.json()] == [(ids[0], 900)]
    r.delete(key)


def test_duplicate_suggestions_distinct_and_merge(client: Client, monkeypatch, tmp_path):
    from app.storage import faces as repo

    monkeypatch.setattr(repo, "faces_dir", lambda: tmp_path)
    client.login("admin", "admin123")
    v = rand_vec()
    with SessionLocal() as db:
        persons = [Person(name=n, role=PersonRole.guest) for n in ("Mehmon #1", "Ali", "Vali")]
        db.add_all(persons)
        db.flush()
        for p in persons:
            repo.add_face(db, p.id, near(v, 0.95), quality=0.8, pose="old")
        other = Person(name="Begona", role=PersonRole.guest)
        db.add(other)
        db.flush()
        repo.add_face(db, other.id, rand_vec(), quality=0.8, pose="old")
        db.commit()
        guest, ali, vali = (p.id for p in persons)

    def pairs():
        r = client.get("/api/persons/duplicates")
        assert r.status_code == 200, r.text
        return {frozenset((x["a"]["id"], x["b"]["id"])) for x in r.json()["pairs"]}

    assert pairs() == {frozenset(x) for x in ((guest, ali), (guest, vali), (ali, vali))}
    first = client.get("/api/persons/duplicates").json()["pairs"]
    assert all(x["a"]["id"] != guest for x in first)  # ismli shaxs asosiy bo'ladi

    body = {"a_id": vali, "b_id": guest}
    for _ in range(2):  # qayta bosilsa ham xato emas
        assert client.post("/api/persons/duplicates/distinct", json=body).status_code == 204
    assert pairs() == {frozenset((guest, ali)), frozenset((ali, vali))}
    # birlashtirilganda "boshqa odam" belgisi asosiy shaxsga o'tadi
    r = client.post(f"/api/persons/{ali}/merge", json={"source_ids": [guest]})
    assert r.status_code == 200, r.text
    assert pairs() == set()
