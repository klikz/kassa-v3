"""Sessiya menejeri: kirish/chiqish, parallel sessiyalar, bo'linish, yuz ustunligi."""

import numpy as np

from app.logic.floorplan import default_plan
from app.logic.sessions import (
    JOY,
    KIYIM,
    KUZATUV,
    NOANIQ,
    YUZ,
    SessionManager,
    SessionSettings,
    TrackState,
    doors_from_plan,
)
from tests.conftest import requires_db

# default_plan: xona 8x6, eshik y=0 da x 3.5..4.5, zona chuqurligi 1 m, chiziq y=0.5
DOOR = np.array([4.0, 0.2])


def mgr(app=None, **kw):
    return SessionManager(doors_from_plan(default_plan()), SessionSettings(**kw), app)


class Sim:
    """Sun'iy umumiy treklar: har qadamda {gid: (xy, person_id, ko'rinish)}."""

    def __init__(self, m):
        self.m, self.ts, self.alive = m, 0.0, set()
        self.events = []

    def step(self, tracks: dict, dt=0.2):
        self.ts += dt
        ended = [g for g in self.alive if g not in tracks]
        self.alive = set(tracks)
        ts = [TrackState(g, np.asarray(v[0], float), *(v[1:2] or [None]), 0.9,
                         v[2] if len(v) > 2 else None) for g, v in tracks.items()]  # fmt: skip
        ev = self.m.update(ts, ended, self.ts)
        self.events += ev
        return ev

    def walk(self, gid, a, b, n=10, extra=None, **others):
        for i in range(n):
            xy = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * i / (n - 1)
            self.step({gid: (xy, *extra) if extra else (xy,), **others})

    def idle(self, seconds, tracks=None):
        for _ in range(int(seconds / 1.0)):
            self.step(tracks or {}, dt=1.0)

    def kinds(self, kind):
        return [e for e in self.events if e.kind == kind]


def test_sequential_entries_and_exits():
    s = Sim(mgr(return_s=30))
    s.walk(1, DOOR, (2, 3))  # A kiradi
    s.walk(1, (2, 3), DOOR + (0, -0.3))  # A chiqadi (chiziqni tashqariga kesib)
    s.step({})
    s.walk(2, DOOR, (5, 3))  # B keyin kiradi
    s.walk(2, (5, 3), DOOR + (0.2, -0.3))  # va chiqadi
    s.step({})
    s.idle(40, None)
    opens = s.kinds("open")
    assert len(opens) == 2 and all(e.data["at_door"] for e in opens)
    closes = s.kinds("close")
    assert [e.sid for e in closes] == [1, 2]
    assert all(e.data["reason"] == "exit_line" for e in closes)
    assert closes[0].ts < s.m.sessions[2].opened_at  # A B kirishidan oldin chiqqan
    sess = s.m.sessions[1]
    assert sess.links[0].methods == [KUZATUV] and sess.faceless


def test_enter_together_second_leaves_first():
    s = Sim(mgr(return_s=10))
    for i in range(10):
        k = i / 9
        s.step({1: (DOOR + (-0.3, 0) + k * np.array([-1.5, 2.5]),),
                2: (DOOR + (0.3, 0) + k * np.array([1.5, 2.5]),)})  # fmt: skip
    assert len(s.kinds("open")) == 2
    # ikkinchisi oldin chiqadi, birinchisi xonada qoladi
    p1 = DOOR + (-1.8, 2.5)
    for i in range(10):
        k = i / 9
        b = DOOR + (1.8, 2.5) + k * (np.array([0.0, -0.3]) - np.array([1.8, 2.5]))
        s.step({1: (p1,), 2: (b,)})
    for _ in range(15):
        s.step({1: (p1,)}, dt=1.0)
    closes = s.kinds("close")
    assert [e.sid for e in closes] == [2]
    assert s.m.sessions[1].open


def test_short_exit_and_return_resumes_same_session():
    s = Sim(mgr(return_s=60))
    s.walk(1, DOOR, (2, 3), extra=(7,))
    s.walk(1, (2, 3), DOOR + (0, -0.3), extra=(7,))
    s.step({})
    s.idle(20)
    s.walk(5, DOOR + (0, -0.2), (3, 3), extra=(7,))  # 20 s dan keyin qaytdi, yuz o'sha
    assert len(s.kinds("open")) == 1
    assert s.kinds("resume")[0].sid == 1
    assert s.m.by_gid[5] == 1 and s.m.sessions[1].open
    # boshqa odam eshikdan kirsa yangi sessiya
    s.walk(6, DOOR, (5, 2), extra=(8,))
    assert len(s.kinds("open")) == 2


def test_faceless_session_gets_face_later():
    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3))
    assert s.m.sessions[1].faceless
    s.step({1: ((2, 3), 42)})  # mijoz kamerasidagi yuz shu umumiy trekka qo'shildi
    sess = s.m.sessions[1]
    assert sess.person_id == 42 and not sess.faceless
    assert s.kinds("person")[0].data["person_id"] == 42


def test_track_lost_mid_room_relinked_by_location():
    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3))
    s.step({}, dt=1.0)  # trek yo'qoldi (to'silish)
    s.step({2: ((2.2, 3.1),)})
    assert s.m.by_gid[2] == 1
    lk = s.m.sessions[1].link_of(2)
    assert lk.methods == [JOY]
    assert len(s.kinds("open")) == 1


def test_similar_clothes_is_marked_ambiguous():
    looks = {1: "qora", 2: "qora"}

    def app(t, sess):  # ikkala sessiya ham bir xil kiyimda
        return 0.8 if t.extra == "qora" and looks.get(sess.sid) == "qora" else 0.1

    s = Sim(mgr(app))
    for i in range(10):
        k = i / 9
        s.step({1: (DOOR + k * np.array([-2, 3]), None, "qora"),
                2: (DOOR + k * np.array([2, 3]), None, "qora")})  # fmt: skip
    s.step({}, dt=5.0)  # ikkalasi ham yo'qoldi
    s.step({3: ((4, 3), None, "qora")})  # o'rtada paydo bo'ldi: kimligi noaniq
    sid = s.m.by_gid[3]
    lk = s.m.sessions[sid].link_of(3)
    assert lk.methods == [NOANIQ] and s.m.sessions[sid].ambiguous
    assert len(lk.candidates) == 2


def test_clothes_decides_when_distinct():
    looks = {1: "qizil", 2: "ko'k"}

    def app(t, sess):
        return 0.85 if looks.get(sess.sid) == t.extra else 0.2

    s = Sim(mgr(app))
    for i in range(10):
        k = i / 9
        s.step({1: (DOOR + k * np.array([-2, 3]), None, "qizil"),
                2: (DOOR + k * np.array([2, 3]), None, "ko'k")})  # fmt: skip
    s.step({}, dt=5.0)
    s.step({3: ((2.5, 3), None, "ko'k")})  # 1-sessiyaga yaqinroq, lekin kiyimi 2-niki
    assert s.m.by_gid[3] == 2
    assert s.m.sessions[2].link_of(3).methods == [KIYIM]


def test_face_overrides_clothes_decision():
    looks = {1: "qora", 2: "kulrang"}

    def app(t, sess):
        return 0.8 if looks.get(sess.sid) == t.extra else 0.3

    s = Sim(mgr(app))
    s.walk(1, DOOR, (2, 3), extra=(10, "qora"))  # 1-sessiya: shaxs 10
    s.walk(2, DOOR, (6, 3), extra=(20, "kulrang"))  # 2-sessiya: shaxs 20
    s.step({}, dt=3.0)
    s.step({3: ((4, 3), None, "qora")})  # yuzsiz, kiyimi 1-sessiyaga o'xshaydi
    assert s.m.by_gid[3] == 1 and s.m.sessions[1].link_of(3).methods == [KIYIM]
    s.step({3: ((4, 3), 20, "qora")})  # yuz chiqdi: bu 20-shaxs
    assert s.m.by_gid[3] == 2
    assert s.m.sessions[2].link_of(3).methods == [YUZ]
    unl = s.kinds("unlink")[0]
    assert unl.sid == 1 and unl.data["reason"] == "yuz boshqa shaxs"
    assert any(lk.superseded for lk in s.m.sessions[1].links)  # tarix saqlanadi


def test_entered_together_then_split():
    s = Sim(mgr())
    s.walk(1, DOOR, (3, 3))  # ikki odam bitta trek bo'lib kirdi
    assert len(s.kinds("open")) == 1
    s.step({1: ((3, 3),), 2: ((3.5, 3.2),)})  # ajraldi
    sp = s.kinds("split")
    assert len(sp) == 1 and sp[0].sid == 1
    new = s.m.sessions[sp[0].data["new_sid"]]
    assert new.split_from == 1 and new.ambiguous and s.m.sessions[1].ambiguous


def test_timeout_closes_lost_session():
    s = Sim(mgr(timeout_s=60))
    s.walk(1, DOOR, (2, 3))
    last = s.ts
    s.step({}, dt=1.0)
    s.idle(70)
    (c,) = s.kinds("close")
    assert c.data["reason"] == "timeout" and abs(c.ts - last) < 1e-6


def test_lost_in_door_zone_counts_as_exit():
    s = Sim(mgr(return_s=5))
    s.walk(1, DOOR, (2, 3))
    s.walk(1, (2, 3), DOOR + (0, 0.1))  # eshik zonasida yo'qoldi
    s.step({})
    s.idle(10)
    (c,) = s.kinds("close")
    assert c.data["reason"] == "exit_line"


def test_unseen_entry_opens_ambiguous_session():
    s = Sim(mgr())
    s.step({1: ((4, 4),)})  # tizim ishga tushganda xona ichida
    sess = s.m.sessions[1]
    assert not sess.entered_at_door and sess.links[0].methods == [NOANIQ]


# --- vision bosqichi va baza ------------------------------------------------------


@requires_db
def test_session_stage_persists_sessions(client, tmp_path, monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from app.logic.sessions import SETTINGS_KEY
    from app.storage.db import SessionLocal
    from app.storage.models import Event, Person, PersonRole, PersonSession, SessionLink, Track
    from app.storage.settings import put_setting
    from app.vision.floor import FloorStage
    from app.vision.sessionstage import SessionStage

    client.login("admin", "admin123")
    assert (
        client.post(
            "/api/floorplan", json={"data": default_plan().model_dump(mode="json")}
        ).status_code
        == 201
    )
    # kadr (0..1) -> chizma: x*8, y*6 (xona 8x6)
    img = [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]
    plan = [[0, 0], [8, 0], [8, 6], [0, 6], [4, 3]]
    r = client.put("/api/calibrations/cam-general/floor",
                   json={"image_points": img, "plan_points": plan})  # fmt: skip
    assert r.status_code == 200, r.text
    with SessionLocal() as db:
        put_setting(db, SETTINGS_KEY, SessionSettings(return_s=2))
        staff = Person(name="Ali", role=PersonRole.cashier)
        db.add(staff)
        db.add(Track(camera_id="cam-general", local_id=1, started_at=datetime.now(UTC)))
        db.commit()
        staff_id = staff.id
    floor = FloorStage(SessionLocal, None)
    stage = SessionStage(floor, SessionLocal)
    frame = np.zeros((600, 800, 3), np.uint8)
    t = SimpleNamespace(id=1, box=None, det_index=0, data={})
    k = np.zeros((17, 3), np.float32)

    def step(xy, ts, face=False):
        u, v = xy[0] / 8 * 800, xy[1] / 6 * 600
        k[15] = k[16] = (u, v, 0.9)
        t.box = np.array([u - 30, v - 200, u + 30, v + 2], np.float32)
        t.data = {"person": {"person_id": staff_id, "method": "YUZ"}} if face else {}
        items = [("cam-general", frame, [t], k[None])]
        floor.process(items, ts)
        stage.process(items, ts)

    path = [DOOR + (np.array([2.0, 3.0]) - DOOR) * i / 9 for i in range(10)]
    for i, xy in enumerate(path):
        step(xy, 100 + i * 0.2, face=i >= 5)
    assert t.data["session"]["method"] == KUZATUV
    for i, xy in enumerate(reversed(path)):
        step(xy, 103 + i * 0.2)
    step(DOOR + (0, -0.4), 105.0)  # tashqariga
    floor.process([("cam-general", frame, [], None)], 110.0)
    stage.process([("cam-general", frame, [], None)], 110.0)
    with SessionLocal() as db:
        (s,) = db.query(PersonSession).all()
        assert s.person_id == staff_id and not s.faceless
        assert s.status.value == "closed" and s.close_reason.value == "exit_line"
        assert 4 < (s.ended_at - s.started_at).total_seconds() < 6
        (lk,) = db.query(SessionLink).filter_by(session_id=s.id).all()
        assert lk.methods == [KUZATUV] and lk.evidence["cameras"] == {"cam-general": 1}
        assert db.query(Track).one().session_id == s.id
        types = sorted(e.type.value for e in db.query(Event).filter_by(session_id=s.id))
        assert types == ["session_close", "session_open"]
