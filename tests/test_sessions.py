"""Sessiya menejeri: kirish/chiqish, parallel sessiyalar, birlashtirish, yuz ustunligi."""

import numpy as np
import pytest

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
        # qiymat: (xy, person_id, ko'rinish, rol, stol ortida, kassa oldida)
        ts = [TrackState(g, np.asarray(v[0], float), *(v[1:2] or [None]), 0.9,
                         v[2] if len(v) > 2 else None, role=v[3] if len(v) > 3 else None,
                         behind_desk=v[4] if len(v) > 4 else False,
                         desk_till=v[5] if len(v) > 5 else None)
              for g, v in tracks.items()]  # fmt: skip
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


def test_exited_session_closes_when_next_person_reaches_desk():
    """Chiqqan mijoz `return_s` kutiladi, lekin kassa oldiga boshqa odam kelsa darhol yopiladi
    (chiqish vaqti bilan). Xodim yoki boshqa kassadagi odam yopmaydi."""
    s = Sim(mgr(return_s=120))
    s.walk(1, DOOR, (4, 3))
    s.step({1: ((4, 3), None, None, None, False, 1)})  # A 1-kassa oldida
    s.walk(1, (4, 3), DOOR + (0, -0.3))
    s.step({})
    s.idle(5)
    exit_at = s.m.sessions[1].exit_at
    assert exit_at is not None and not s.kinds("close")
    s.step({9: ((4, 3), 77, None, "kassir", False, 1)})  # xodim
    s.step({3: ((6, 3), None, None, None, False, 2)})  # boshqa kassada
    assert not s.kinds("close")
    s.step({2: ((4, 3), None, None, None, False, 1)})  # B 1-kassa oldiga keldi
    (c,) = s.kinds("close")
    assert c.sid == 1 and c.ts == exit_at and c.data["next_at_desk"]
    assert c.data["reason"] == "exit_line"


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


def test_track_behind_desk_not_linked_by_location():
    """W1508: kassirning yangi treki (yuzi ko'rinmaydi) stol ortida paydo bo'ldi va yaqinda
    treki uzilgan mijoz sessiyasiga joy bo'yicha qo'shilib ketardi."""
    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3))
    s.step({}, dt=1.0)
    s.step({2: ((2.2, 3.1), None, None, None, True)})
    assert 2 not in s.m.by_gid and not s.m.sessions[1].gids
    s.step({2: ((2.2, 3.1), None, None, None, False)})  # stol oldiga chiqdi
    assert s.m.by_gid[2] == 1


def test_staff_never_joins_or_takes_over_customer_session():
    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3))  # yuzi tanilmagan mijoz
    s.step({}, dt=1.0)
    s.step({2: ((2.2, 3.1), 3, None, "kassir")})  # yaqinda paydo bo'lgan kassir
    assert 2 not in s.m.by_gid and s.m.sessions[1].person_id is None
    # yuzi hali tanilmay turib joy bo'yicha qo'shilgan trek keyin kassir bo'lib chiqdi
    s.step({3: ((2.2, 3.1),)})
    assert s.m.by_gid[3] == 1
    s.step({3: ((2.2, 3.1), 3, None, "kassir")})
    assert 3 not in s.m.by_gid and s.m.sessions[1].open
    assert s.m.sessions[1].person_id is None  # mijoz sessiyasi kassirniki bo'lib qolmadi
    assert [e.data["reason"] for e in s.kinds("unlink")] == ["xodim"]
    assert len(s.kinds("open")) == 1


def test_staff_entering_through_door_session_is_closed_when_recognized():
    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3))
    assert len(s.kinds("open")) == 1
    s.step({1: ((2, 3), 3, None, "kassir")})
    sess = s.m.sessions[1]
    assert not sess.open and sess.close_reason == "staff" and sess.person_id == 3
    assert s.kinds("person")[0].data["person_id"] == 3
    s.step({1: ((2.5, 3), 3, None, "kassir")})
    assert 1 not in s.m.by_gid and len(s.kinds("open")) == 1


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


def test_second_track_nearby_joins_active_session():
    s = Sim(mgr())
    s.walk(1, DOOR, (3, 3))
    s.step({1: ((3, 3),), 2: ((3.5, 3.2),)})  # yonida ikkinchi trek: yangi sessiya ochilmaydi
    assert len(s.kinds("open")) == 1 and s.m.by_gid[2] == 1
    assert s.m.sessions[1].link_of(2).methods == [JOY]


def test_same_face_never_gets_two_sessions():
    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3), extra=(7,))
    s.step({1: ((2, 3), 7), 2: ((6, 5), 7)})  # uzoqda o'sha yuzli ikkinchi trek
    assert len(s.kinds("open")) == 1 and s.m.by_gid[2] == 1


def test_two_sessions_merge_when_face_matches():
    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3), extra=(7,))
    for i in range(10):
        k = i / 9
        s.step({1: ((2, 3), 7), 2: (DOOR + k * np.array([2, 3]),)})
    assert len(s.m.open_sessions()) == 2
    s.step({1: ((2, 3), 7), 2: ((6, 3.2), 7)})  # ikkinchisida ham o'sha yuz chiqdi
    (only,) = s.m.open_sessions()
    assert only.sid == 1 and only.gids == {1, 2}
    (m,) = s.kinds("merge")
    assert m.sid == 1 and m.data["merged"] == 2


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


def test_mid_room_track_opens_session_only_for_recognized_guest():
    from app.logic.sessions import GUEST

    m = mgr()
    mid = np.array([4.0, 4.0])
    m.update([TrackState(1, mid)], [], 0.0)  # notanish, xona o'rtasida
    m.update([TrackState(1, mid, 5, role="kassir")], [], 1.0)  # xodim: eshiksiz ochilmaydi
    assert m.open_sessions() == []
    m.update([TrackState(2, np.array([1.0, 4.0]), 9, role=GUEST)], [], 2.0)
    (s,) = m.open_sessions()
    assert s.person_id == 9 and not s.entered_at_door and s.links[0].methods == [YUZ]


def test_track_reappearing_at_door_does_not_open_second_session():
    s = Sim(mgr())
    s.walk(1, DOOR, DOOR + (0, 0.9))
    s.step({}, dt=1.0)
    s.step({2: (DOOR + (0.1, 0.5),)})
    assert len(s.kinds("open")) == 1 and s.m.by_gid[2] == 1


def test_revoked_face_clears_session_person():
    m = SessionManager(doors_from_plan(default_plan()))
    t = TrackState(1, DOOR.copy(), 42, 0.8)
    m.update([t], [], 0.0)
    (s,) = m.open_sessions()
    assert s.person_id == 42
    ev = m.update([TrackState(1, DOOR.copy(), None, revoked=42)], [], 1.0)
    assert s.person_id is None and "person_revoked" in [e.kind for e in ev]


def test_global_track_switching_person_is_split_off():
    """s420: ko'zoynakli mijoz (4) eshikdan kirib sessiyani ochdi va tanildi; u chiqib ketayotganda
    uning umumiy treki o'rnida kelgan yangi odamga o'tib ketdi. Yangi odamning yuzi (49) chiqishi
    bilan trek eski sessiyadan ajratiladi, unga alohida sessiya ochiladi, eskisi 4 da qoladi."""
    from app.logic.sessions import GUEST

    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3), extra=(4, None, GUEST))
    first = s.m.sessions[1]
    assert first.person_id == 4
    s.step({1: ((2.1, 3), None, None)})  # yuzli kamera treki tugadi: shaxs noma'lum
    assert first.person_id == 4 and s.m.by_gid[1] == 1
    s.step({1: ((2.1, 3), 49, None, GUEST)})  # yangi odamning yuzi
    assert 1 not in first.gids and first.person_id == 4
    unl = s.kinds("unlink")[-1]
    assert unl.sid == 1 and unl.data["reason"] == "yuz boshqa shaxs"
    second = s.m.sessions[s.m.by_gid[1]]
    assert second is not first and second.person_id == 49
    assert len(s.m.open_sessions()) == 2


def test_session_person_follows_votes_not_first_glimpse():
    m = mgr()
    m.update([TrackState(1, DOOR.copy())], [], 0.0)
    (s,) = m.open_sessions()
    m.update([TrackState(1, np.array([4.0, 1.5]))], [], 0.5)
    # bir paytda ikki trek ikki xil shaxsga ovoz bersa: hech biri ustun emas -> kutiladi
    s.votes = {1: {5: 1.0}, 9: {6: 0.8}}
    m._decide_person(s, 1.0)
    assert s.person_id is None
    s.votes[1][5] = 2.0
    m._decide_person(s, 1.5)
    assert s.person_id == 5 and s.person_conf == pytest.approx(2 / 2.8, abs=1e-3)


def test_location_linked_face_counts_less_and_unsure_link_not_at_all():
    from app.logic.sessions import VOTE_WEIGHT

    assert VOTE_WEIGHT[KUZATUV] > VOTE_WEIGHT[KIYIM] > VOTE_WEIGHT[JOY] > 0
    assert NOANIQ not in VOTE_WEIGHT
    s = Sim(mgr())
    s.walk(1, DOOR, (2, 3))
    s.step({}, dt=1.0)
    s.step({2: ((2.2, 3.1), 7)})  # joy bo'yicha qo'shildi, yuzi 7: chorak ovoz
    sess = s.m.sessions[1]
    assert sess.link_of(2).methods == [JOY] and sess.person_id is None
    assert sess.votes[2][7] == pytest.approx(0.25 * 0.2)
    for _ in range(4):
        s.step({2: ((2.2, 3.1), 7)})
    assert sess.person_id == 7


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
        staff = Person(name="Ali", role=PersonRole.guest)
        db.add(staff)
        db.add(Track(camera_id="cam-general", local_id=1,
                     started_at=datetime.fromtimestamp(100, UTC)))  # fmt: skip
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
    assert t.data["session"]["id"] is None
    with SessionLocal() as db:  # hodisa yo'q: bazada hech narsa yo'q
        assert db.query(PersonSession).count() == 0 and db.query(Event).count() == 0
    sid = t.data["session"]["sid"]
    for i, xy in enumerate(reversed(path)):
        step(xy, 103 + i * 0.2)
    step(DOOR + (0, -0.4), 105.0)  # tashqariga
    floor.process([("cam-general", frame, [], None)], 110.0)
    stage.process([("cam-general", frame, [], None)], 110.0)
    with SessionLocal() as db:
        assert db.query(PersonSession).count() == 0
        db.query(Track).one().ended_at = datetime.fromtimestamp(106, UTC)
        db.commit()
    ids = stage.activate([sid], 104.0)  # yopilgandan keyin tasdiqlangan hodisa
    assert stage.activate([sid], 104.5) == ids
    with SessionLocal() as db:
        (s,) = db.query(PersonSession).all()
        assert s.person_id == staff_id and not s.faceless
        assert s.status.value == "closed" and s.close_reason.value == "exit_line"
        assert s.started_at.timestamp() == 104.0 - 10  # hodisadan 10 s oldin (kirishdan oldin)
        assert 10 < (s.ended_at - s.started_at).total_seconds() < 12
        (lk,) = db.query(SessionLink).filter_by(session_id=s.id).all()
        assert lk.methods == [KUZATUV] and lk.evidence["cameras"] == {"cam-general": 1}
        assert db.query(Track).one().session_id == s.id
        types = sorted(e.type.value for e in db.query(Event).filter_by(session_id=s.id))
        assert types == ["session_close", "session_open"]


@requires_db
def test_merge_moves_everything_to_older_session(client):
    from app.logic.sessions import SessionEvent
    from app.storage.db import SessionLocal
    from app.storage.models import Event, PersonSession, SessionLink
    from app.storage.sessions import SessionStore

    store = SessionStore(None, "m")
    with SessionLocal() as db:
        events = [
            SessionEvent("open", 1, 100.0, 1, {"at_door": True}),
            SessionEvent("open", 2, 110.0, 2, {"at_door": True}),
            SessionEvent("link", 2, 110.0, 2, {"methods": [KUZATUV]}),
        ]
        store.apply(db, events, {})
        store.activate(db, 1, 100.0)
        store.activate(db, 2, 110.0)
        db.commit()
        store.apply(db, [SessionEvent("merge", 1, 120.0, None, {"merged": 2})], {})
        db.commit()
        keep, drop = db.query(PersonSession).order_by(PersonSession.id).all()
        assert drop.status.value == "closed" and drop.close_reason.value == "merged"
        assert db.query(SessionLink).one().session_id == keep.id
        opening = db.query(Event).filter_by(session_id=drop.id).one()
        assert opening.data["merged_into"] == keep.id
        assert 2 not in store.db_ids


def _visit(sid, ts, gid):
    from app.logic.sessions import SessionEvent

    return [
        SessionEvent("open", sid, ts, gid, {"at_door": True}),
        SessionEvent("link", sid, ts, gid, {"methods": [KUZATUV]}),
    ]


@requires_db
@pytest.mark.parametrize(("event_at", "start"), [(500.0, 490.0), (103.0, 93.0)])
def test_session_starts_shortly_before_first_event(client, event_at, start):
    from app.storage.db import SessionLocal
    from app.storage.models import Event, PersonSession
    from app.storage.sessions import SessionStore

    store = SessionStore(None, "m", pre_event_s=10)
    with SessionLocal() as db:
        store.apply(db, _visit(1, 100.0, 1), {})
        assert db.query(PersonSession).count() == 0
        pk = store.activate(db, 1, event_at)
        db.commit()
        s = db.get(PersonSession, pk)
        assert s.started_at.timestamp() == start and s.status.value == "open"
        assert db.query(Event).one().at == s.started_at
        # kech tasdiqlangan oldingi hodisa boshlanishni suradi (kirishdan oldin ham: video
        # hodisadan 10 s oldin boshlanadi)
        assert store.activate(db, 1, event_at - 2) == pk
        db.commit()
        db.refresh(s)
        assert s.started_at.timestamp() == start - 2


@requires_db
@pytest.mark.parametrize("activated", [None, 1, 2])
def test_merge_with_unwritten_visits(client, activated):
    from app.logic.sessions import SessionEvent
    from app.storage.db import SessionLocal
    from app.storage.models import PersonSession, SessionLink
    from app.storage.sessions import SessionStore

    store = SessionStore(None, "m")
    with SessionLocal() as db:
        store.apply(db, _visit(1, 100.0, 1) + _visit(2, 200.0, 2), {})
        if activated:
            store.activate(db, activated, 300.0)
        store.apply(db, [SessionEvent("merge", 1, 310.0, None, {"merged": 2})], {})
        pk = store.activate(db, 2, 320.0)  # birlashib ketgan tashrifning hodisasi
        db.commit()
        keep = db.get(PersonSession, pk)
        assert keep.status.value == "open"
        assert {x.session_id for x in db.query(SessionLink)} == {pk}
        assert db.query(SessionLink).count() == 2
        assert db.query(PersonSession).filter_by(status="open").count() == 1


@requires_db
def test_staff_gets_no_session_and_written_one_is_removed(client):
    from datetime import UTC, datetime

    from app.logic.sessions import SessionEvent
    from app.storage.db import SessionLocal
    from app.storage.models import Event, EventType, Person, PersonRole, PersonSession, SessionLink
    from app.storage.sessions import SessionStore

    store = SessionStore(None, "m")
    with SessionLocal() as db:
        cashier = Person(name="Kassa 1", role=PersonRole.cashier)
        db.add(cashier)
        db.flush()
        # yuzi tanilgan xodim: sessiya yaratilmaydi
        store.apply(
            db,
            _visit(1, 100.0, 1) + [SessionEvent("person", 1, 101.0, 1, {"person_id": cashier.id})],
            {},
        )
        assert store.activate(db, 1, 105.0) is None
        assert db.query(PersonSession).count() == 0
        # yuzi kech tanilgan: yozilgan sessiya o'chiriladi, hodisa boshqa nomzodga o'tadi
        store.apply(db, _visit(2, 200.0, 2) + _visit(3, 200.0, 3), {})
        pk2, pk3 = store.activate(db, 2, 205.0), store.activate(db, 3, 205.0)
        db.add(Event(type=EventType.desk_take, at=datetime.fromtimestamp(205, UTC),
                     session_id=pk2, candidate_session_ids=[pk2, pk3]))  # fmt: skip
        at = datetime.fromtimestamp(205, UTC)
        mine = SessionLink(session_id=pk2, methods=["KIYIM"], confidence=0.5, at=at)
        db.add(mine)
        db.flush()
        other = SessionLink(session_id=pk3, methods=["KIYIM"], confidence=0.5, at=at,
                            superseded_by_id=mine.id)  # fmt: skip
        db.add(other)
        db.commit()
        store.apply(db, [SessionEvent("person", 2, 210.0, 2, {"person_id": cashier.id})], {})
        db.commit()
        assert db.get(PersonSession, pk2) is None and 2 not in store.db_ids
        ev = db.query(Event).filter_by(type=EventType.desk_take).one()
        assert ev.session_id == pk3 and ev.data["staff_session_removed"] == pk2
        db.refresh(other)
        assert other.superseded_by_id is None  # o'chirilgan bog'lanishga havola qolmaydi
        assert store.activate(db, 2, 215.0) is None


@requires_db
def test_event_after_visit_closed_is_not_bound(client):
    from app.logic.sessions import SessionEvent
    from app.storage.db import SessionLocal
    from app.storage.models import PersonSession
    from app.storage.sessions import SessionStore

    store = SessionStore(None, "m")
    with SessionLocal() as db:
        close = SessionEvent("close", 1, 130.0, None, {"reason": "exit_line"})
        store.apply(db, _visit(1, 100.0, 1) + [close], {})
        assert store.activate(db, 1, 200.0) is None  # tashrif tugagach: boshqa odamniki
        pk = store.activate(db, 1, 125.0)  # tashrif paytidagi kech tasdiqlangan hodisa
        db.commit()
        assert pk is not None and db.query(PersonSession).count() == 1
        assert store.activate(db, 1, 200.0) is None


@requires_db
def test_eventless_visit_is_forgotten(client):
    from app.logic.sessions import SessionEvent
    from app.storage.db import SessionLocal
    from app.storage.models import Event, PersonSession
    from app.storage.sessions import KEEP_CLOSED_S, SessionStore

    store = SessionStore(None, "m")
    with SessionLocal() as db:
        store.apply(db, _visit(1, 100.0, 1), {})
        store.apply(db, [SessionEvent("close", 1, 130.0, None, {"reason": "exit_line"})], {})
        store.apply(db, _visit(2, 131.0 + KEEP_CLOSED_S, 2), {})
        db.commit()
        assert 1 not in store.visits and store.activate(db, 1, 120.0) is None
        assert db.query(PersonSession).count() == 0 and db.query(Event).count() == 0


@requires_db
def test_dry_run_drops_reference_to_rolled_back_session(client):
    """`vision --dry-run`: sessiya "commit"da bekor qilinadi, keyingi hodisa unga ishora
    qilsa ham yoziladi (havola tozalanadi), aks holda stol hodisasi yo'qolardi."""
    from datetime import UTC, datetime

    from app.storage.db import DryRunSessionLocal
    from app.storage.models import Event, EventStatus, EventType, PersonSession

    with DryRunSessionLocal() as db:
        s = PersonSession(started_at=datetime.now(UTC), status="open")
        db.add(s)
        db.commit()
        sid = s.id
    with DryRunSessionLocal() as db:
        e = Event(type=EventType.hand_contact, at=datetime.now(UTC), camera_id="cam-general",
                  session_id=sid, status=EventStatus.pending, severity=1)  # fmt: skip
        db.add(e)
        db.commit()
        assert e.id and e.session_id is None


def test_temporary_guest_name_never_hits_the_database():
    """Vaqtinchalik mehmonning manfiy raqami int32 dan katta: bazadan qidirilsa `vision` qulardi."""
    from types import SimpleNamespace

    from app.vision.sessionstage import SessionStage

    def no_db():
        raise AssertionError("baza so'ralmasligi kerak")

    stage = SessionStage(SimpleNamespace(), session_factory=no_db)
    assert stage._name(-1796274770001) == ("#-1796274770001", "mehmon")


def test_one_bad_cycle_does_not_stop_vision():
    from app.vision.main import Pipeline

    pipe = Pipeline.__new__(Pipeline)
    calls = []

    def boom(x):
        calls.append(x)
        raise ValueError("buzuq kadr")

    pipe._safe(boom, 1)
    pipe._safe(boom, 2)
    assert calls == [1, 2] and pipe.errors == 2
