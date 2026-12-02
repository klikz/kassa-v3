"""`desk` jarayoni: loglardan bazagacha (sessiya, hodisa, rasm, mehmon, pinlar)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, time

import cv2
import numpy as np
import pytest

from app.desk import frames
from app.desk.config import PINS_KEY
from app.desk.main import DeskProcess
from app.desk.media import MAX_TRIES
from app.desk.plog import PlogWriter
from app.storage.db import SessionLocal
from app.storage.models import (
    Camera,
    CameraRole,
    Event,
    EventStatus,
    LabelSample,
    Person,
    PersonRole,
    PersonSession,
    Schedule,
    TelegramChat,
    TelegramChatStatus,
    TelegramMessage,
    Zone,
    ZoneKind,
)
from app.vision import guests
from app.web.security import get_redis
from tests.conftest import requires_db
from tests.test_desk_engine import cashier, person

pytestmark = requires_db
T0 = datetime(2026, 12, 2, 5, 0, tzinfo=UTC).timestamp()  # 10:00
CAMS = {"cashier": "cam-k1-cashier", "customer": "cam-k1-customer"}


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def setup(client, tmp_path):
    with SessionLocal() as db:
        for cid, role, till in (("cam-general", CameraRole.general, None),
                                ("cam-k1-cashier", CameraRole.cashier, 1),
                                ("cam-k1-customer", CameraRole.customer, 1)):  # fmt: skip
            if db.get(Camera, cid) is None:
                db.add(Camera(id=cid, name=cid, role=role, till=till))
            else:
                db.get(Camera, cid).till = till
        db.add(Person(id=7, name="Nodira", role=PersonRole.cashier))
        db.add(Person(id=3, name="Ali", role=PersonRole.guest))
        db.add(TelegramChat(chat_id=42, title="t", kind="group",
                            status=TelegramChatStatus.approved))  # fmt: skip
        db.commit()
    return tmp_path


def write(root, scene, until, start=T0, step=0.1, general=None, run="r1"):
    writers = {c: PlogWriter(root / "plog" / c) for c in (*CAMS.values(), "cam-general")}
    t = 0.0
    while t < until:
        at = round(start + t, 3)
        for i, cam in enumerate(CAMS.values()):
            people = [{**p, "conf": 0.9, "id": p["id"] + 1000 * i} for p in scene(round(t, 2))]
            writers[cam].write({"t": at, "tc": at, "seq": 0, "wh": [1000, 1000],
                                "people": people, "run": run})  # fmt: skip
        if general is not None and int(t * 10) % 5 == 0:
            writers["cam-general"].write({"t": at, "tc": at, "seq": 0, "wh": [1000, 1000],
                                          "people": general(t), "run": run})  # fmt: skip
        t += step
    for w in writers.values():
        w.close()


def visit(pid=3, sid=11, **kw):
    def scene(t):
        touch = 20 <= t < 21
        out = [cashier((600, 600) if touch else None)]
        if 10 <= t < 40:
            out.append(person(1, (610, 600) if touch else None, pid=pid, method="YUZ",
                              sid=sid, gid=5, **kw))  # fmt: skip
        return out

    return scene


def process(root, now, **kw):
    return DeskProcess(SessionLocal, get_redis(), root, clock=Clock(now), **kw)


def run(root, until=260.0):
    proc = process(root, T0 + until)
    (root / "desk").mkdir(parents=True, exist_ok=True)
    (root / "desk" / "till-1.json").write_text(json.dumps({"from": T0}))
    proc.tick()
    return proc


def test_visit_becomes_session_and_events(setup):
    root = setup
    general = lambda t: [{"id": 9, "box": [0, 0, 10, 10], "kp": [], "conf": 0.9,  # noqa: E731
                          "who": {"sid": 11}}] if 5 <= t < 45 else []  # fmt: skip
    write(root, visit(), 250, general=general)
    proc = run(root)
    with SessionLocal() as db:
        s = db.query(PersonSession).one()
        assert (s.person_id, s.cashier_person_id, s.till) == (3, 7, 1)
        assert s.started_at.timestamp() == pytest.approx(T0 + 10, abs=1)
        assert s.ended_at.timestamp() == pytest.approx(T0 + 40, abs=1)
        assert s.entered_at.timestamp() == pytest.approx(T0 + 5, abs=1)
        assert s.left_at.timestamp() == pytest.approx(T0 + 45, abs=1)
        e = db.query(Event).one()
        assert e.type.value == "hand_contact" and e.status is EventStatus.pending
        assert e.data["from_role"] == "cashier"
        assert sorted(e.data["cameras"]) == sorted(CAMS.values())
        assert e.data["judge"]["measures"]  # og'irliklarsiz ham keyin o'qitish uchun
        assert db.query(TelegramMessage).count() == 0  # darhol hech narsa yuborilmaydi
    # yozuv ham, kadr ham yo'q: urinishlar tugagach baribir tasdiqlanadi
    for _ in range(MAX_TRIES + 1):
        proc.clock.t += 11
        proc.tick()
    with SessionLocal() as db:
        assert db.query(Event).one().status is EventStatus.confirmed


def test_restart_does_not_write_twice(setup):
    root = setup
    write(root, visit(), 250)
    run(root)
    run(root)
    with SessionLocal() as db:
        assert db.query(PersonSession).count() == 1 and db.query(Event).count() == 1


def test_open_session_survives_restart_and_pins_its_recording(setup):
    root = setup
    write(root, lambda t: visit()(t) if t < 40 else visit()(39.9), 60)  # hali kassada
    proc = run(root, until=60)
    assert proc.tills[1].desk.machine.state == "open"
    pins = json.loads(get_redis().get(PINS_KEY))["pins"]
    assert min(a for a, _b in pins) <= T0 + 10 - 25
    saved = json.loads((root / "desk" / "till-1.json").read_text())
    assert saved["from"] < T0 + 10
    with SessionLocal() as db:
        assert db.query(PersonSession).count() == 0
    # jarayon qayta ishga tushdi, odam ketdi
    write(root, lambda t: [cashier()], 200, start=T0 + 60)
    again = process(root, T0 + 261)
    again.tick()
    with SessionLocal() as db:
        assert db.query(PersonSession).count() == 1 and db.query(Event).count() == 1


def test_recorder_keeps_everything_when_desk_is_silent():
    from app.capture.recorder import pinned_intervals

    r = get_redis()
    r.delete(PINS_KEY)
    assert pinned_intervals(r) is None
    r.set(PINS_KEY, json.dumps({"at": 1, "pins": [[100.0, None], [5.0, 9.0]]}))
    (a, b), (c, d) = pinned_intervals(r, now=200.0)
    assert (b - a).total_seconds() == 100 and (d - c).total_seconds() == 4


def test_new_guest_is_asked_for_and_waited(setup):
    """Yuzi yangi mijoz: vision shaxsni yozib berguncha sessiya kutadi."""
    root = setup
    temp = guests.new_id()
    write(root, visit(pid=temp), 250)
    proc = run(root)
    r = get_redis()
    assert int(r.lrange(guests.REQUESTS, 0, -1)[0]) == temp
    with SessionLocal() as db:
        assert db.query(PersonSession).count() == 0
        db.add(Person(id=50, name="Mehmon #50", role=PersonRole.guest))
        db.commit()
    r.set(f"{guests.ANSWER}{temp}", 50)
    proc.clock.t += 1
    proc.tick()
    with SessionLocal() as db:
        assert db.query(PersonSession).one().person_id == 50


def test_unanswered_guest_session_is_still_written(setup):
    root = setup
    write(root, visit(pid=guests.new_id()), 250)
    proc = run(root)
    proc.clock.t += 20
    proc.tick()
    with SessionLocal() as db:
        s = db.query(PersonSession).one()
        assert s.person_id is None and s.faceless


def test_visit_without_events_leaves_nothing(setup):
    root = setup
    temp = guests.new_id()

    def quiet(t):
        here = [person(1, pid=temp, method="YUZ", sid=1, gid=5)] if 10 <= t < 40 else []
        return [cashier(), *here]

    write(root, quiet, 250)
    run(root)
    with SessionLocal() as db:
        assert db.query(PersonSession).count() == db.query(Event).count() == 0
    assert get_redis().llen(guests.REQUESTS) == 0


def test_off_hours_staff_event_is_sent_alone(setup):
    root = setup
    with SessionLocal() as db:
        db.add(Schedule(weekday=0, start=time(9), end=time(18)))  # faqat dushanba; bu chorshanba
        db.commit()
    cells = {"box": [0, 0, 1000, 1000], "grid": [18, 32], "covered": []}
    w = {c: PlogWriter(root / "plog" / c) for c in CAMS.values()}
    t = 0.0
    while t < 250:
        at = round(T0 + t, 3)
        for i, cam in enumerate(CAMS.values()):
            p = cashier((500, 500) if 10 <= t < 30 else None)
            w[cam].write({"t": at, "tc": at, "seq": 0, "wh": [1000, 1000], "run": "r",
                          "people": [{**p, "conf": 0.9, "id": 50 + 1000 * i}] if t < 60 else [],
                          "desk": {**cells, "changed": [304] if t >= 15 else []}})  # fmt: skip
        t += 0.1
    for x in w.values():
        x.close()
    run(root)
    with SessionLocal() as db:
        assert db.query(PersonSession).count() == 0  # xodimga sessiya ochilmaydi
        e = db.query(Event).one()
        assert e.type.value == "desk_put" and e.data["after_hours"] and e.person_id == 7
        assert db.query(TelegramMessage).count() == 1
        # qo'ygan kassirning o'zi: xabarda "Mijoz" emas (dvigatel uni mijoz deb ko'rardi)
        assert e.data["from_role"] == "cashier"
        assert [p["role"] for p in e.data["persons"]] == ["cashier"]
        text = db.query(TelegramMessage).one().text
        assert text.startswith("📥 <b>Kassir stolga narsa qo'ydi</b>") and "mijoz" not in text


def test_stranger_in_the_seat_is_told_at_once(setup):
    root = setup
    write(root, lambda t: [person(5, side="cashier", pid=3, method="YUZ")], 40)
    run(root, until=45)
    with SessionLocal() as db:
        e = db.query(Event).one()
        assert e.type.value == "stranger" and e.person_id == 3 and e.till == 1
        assert "kassir joyida" in db.query(TelegramMessage).one().text


def test_media_uses_exact_frames_and_makes_training_samples(setup, monkeypatch):
    root = setup
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "data_dir", root)
    with SessionLocal() as db:
        db.add(Zone(camera_id="cam-k1-cashier", name="stol", purpose="desk", auto=False,
                    kind=ZoneKind.polygon,
                    points=[[0.3, 0.5], [0.7, 0.5], [0.7, 0.8], [0.3, 0.8]]))  # fmt: skip
        db.commit()
    buf = frames.FrameBuffer(frames.frames_root(root))
    img = np.full((1000, 1000, 3), 90, np.uint8)

    def scene(t):  # rasm namunasi uchun tana nuqtalari to'liq
        out = visit()(t)
        for p in out:
            for k in (7, 8, 9, 11, 12):
                p["kp"][k] = [p["box"][0] + 20, 600, 0.9]
        return out

    write(root, scene, 250)
    for cam in CAMS.values():
        for k in range(-10, 11):
            buf.push(cam, T0 + 20.5 + k * 0.1, img)
        buf.pending.append({"camera": cam, "times": [T0 + 20.05, T0 + 20.45, T0 + 20.85]})
    assert buf.serve(None, T0 + 22) == 6
    from app.logic.handclip import clip_times

    for cam in CAMS.values():  # V-JEPA kesmasi uchun zichroq kadrlar
        for k in range(-12, 13):
            buf.push(cam, T0 + 20.45 + k * 0.1, img)
        buf.pending.append({"camera": cam, "times": clip_times(T0 + 20, T0 + 20.9)})
    buf.serve(None, T0 + 23)
    (root / "hoi" / "in").mkdir(parents=True)

    def fake_cut(cam_dir, start, end, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return out

    monkeypatch.setattr("app.capture.recorder.cut_clip", fake_cut)
    proc = run(root)
    proc.clock.t += 6
    proc.tick()
    with SessionLocal() as db:
        e = db.query(Event).one()
        assert e.status is EventStatus.confirmed and cv2.imread(e.image_path) is not None
        assert sorted(e.data["clips"]) == sorted(CAMS.values()) and e.data["focus"]
        kinds = sorted(s.kind for s in db.query(LabelSample))
        assert kinds == ["hand", "hand", "video"]
        sample = db.query(LabelSample).filter_by(kind="hand").first()
        with np.load(sample.data_path) as z:
            assert z["clip"].shape == (16, 256, 256, 3)
    # HOI-DETR so'rovi yozildi; javobi kelsa hodisaga dalil bo'lib qo'shiladi
    (req,) = (root / "hoi" / "in").glob("*.json")
    out = root / "hoi" / "out"
    out.mkdir()
    (out / req.name).write_text(json.dumps({"event_id": 1, "model": "m", "frames": []}))
    proc.tick()
    with SessionLocal() as db:
        assert db.query(Event).one().data["hoi"]["object"] == {"cashier": 0.0, "customer": 0.0}


def test_handclip_verdict_changes_the_type_unless_judge_disagrees():
    from types import SimpleNamespace

    from app.desk.media import MediaWorker
    from app.storage.models import EventType

    def event(judge=None):
        return SimpleNamespace(type=EventType.hand_contact, status=EventStatus.confirmed,
                               data={"judge": {"verdict": judge}})  # fmt: skip

    verdict = {"label": "pul_berish", "probs": {}, "model": "m", "views": 2}
    e = event()
    MediaWorker._apply_clip(e, verdict)
    assert e.type is EventType.money_transfer and e.status is EventStatus.changed
    e = event("handshake")
    MediaWorker._apply_clip(e, verdict)
    assert e.type is EventType.hand_contact and e.data["handclip"] == verdict


def test_frame_requests_go_through_redis(tmp_path):
    r = get_redis()
    r.delete(frames.REQUESTS)
    frames.request(r, "cam", [100.0, 100.4])
    buf = frames.FrameBuffer(tmp_path)
    img = np.zeros((20, 20, 3), np.uint8)
    buf.push("cam", 100.05, img)
    assert buf.serve(r, 100.1) == 1  # ikkinchisi hali kelmagan
    buf.push("cam", 100.45, img)
    assert buf.serve(r, 100.5) == 1
    assert frames.nearest(tmp_path, "cam", 100.4)[0] == pytest.approx(100.45)
    assert frames.nearest(tmp_path, "cam", 103.0) is None


def test_hidden_events_need_no_media(setup):
    """Kassirning stolga qo'ygani panelda turadi, lekin rasm va klip tayyorlanmaydi."""
    root = setup
    cells = {"box": [0, 0, 1000, 1000], "grid": [18, 32], "covered": []}
    w = {c: PlogWriter(root / "plog" / c) for c in CAMS.values()}
    base, t = visit(), 0.0
    while t < 250:
        at = round(T0 + t, 3)
        for i, cam in enumerate(CAMS.values()):
            people = base(round(t, 2))
            if 24 <= t < 26:
                people[0] = cashier((500, 500))
            w[cam].write({"t": at, "tc": at, "seq": 0, "wh": [1000, 1000], "run": "r",
                          "people": [{**p, "conf": 0.9, "id": p["id"] + 1000 * i}
                                     for p in people],
                          "desk": {**cells, "changed": [304] if t >= 25 else []}})  # fmt: skip
        t += 0.1
    for x in w.values():
        x.close()
    proc = run(root)
    with SessionLocal() as db:
        got = {e.type.value: e.status for e in db.query(Event)}
    assert got == {"hand_contact": EventStatus.pending, "desk_put": EventStatus.confirmed}
    assert len(proc.media.jobs) == 1
