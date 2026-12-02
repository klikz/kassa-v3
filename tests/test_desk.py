"""Stol hodisalari qoidalari: qo'l egasi, kontakt, kassir tomoniga o'tish, stoldan olish."""

import cv2
import numpy as np

from app.logic.desk import DeskEvent, DeskGeometry, DeskSettings, DeskTracker, Person, fuse

ZONES = [
    {"purpose": "desk", "points": [[0.3, 0.4], [0.7, 0.4], [0.7, 0.6], [0.3, 0.6]]},
    {"purpose": "desk_divider", "points": [[0.3, 0.5], [0.7, 0.5]]},
    {"purpose": "cashier_side", "points": [[0.2, 0.05], [0.8, 0.05], [0.8, 0.4], [0.2, 0.4]]},
    {"purpose": "customer_side", "points": [[0.2, 0.6], [0.8, 0.6], [0.8, 0.98], [0.2, 0.98]]},
]


def person(tid, side, wrist, staff=False, elbow_conf=0.9):
    """side: "cashier" (tepada) yoki "customer" (pastda); o'ng qo'l bilagi `wrist` da."""
    k = np.zeros((17, 3))
    y_sh, y_hip = (0.25, 0.35) if side == "cashier" else (0.72, 0.82)
    k[5], k[6] = (0.45, y_sh, 0.9), (0.55, y_sh, 0.9)
    k[11], k[12] = (0.46, y_hip, 0.9), (0.54, y_hip, 0.9)
    sh = k[6, :2]
    wr = np.array(wrist)
    k[8] = (*((sh + wr) / 2 + [0.02, 0]), elbow_conf)
    k[10] = (*wr, 0.9)
    k[7], k[9] = (0.43, y_sh + 0.08, 0.2), (0.42, y_sh + 0.15, 0.2)  # chap qo'l ko'rinmaydi
    box = np.array([0.4, y_sh - 0.1, 0.6, y_hip + 0.1])
    return Person(tid, k, box, staff=staff)


def tracker(**kw):
    return DeskTracker("cam-k1-cashier", DeskGeometry.from_zones(ZONES), DeskSettings(**kw))


def run(tr, frames, dt=0.05, t0=0.0):
    out = []
    for i, people in enumerate(frames):
        out += tr.update(people, t0 + i * dt)
    return out


def test_divider_derived_for_manual_desk():
    zones = [dict(z, auto=True) for z in ZONES]
    zones[0] = {"purpose": "desk", "auto": False,
                "points": [[0.3, 0.42], [0.7, 0.42], [0.7, 0.62], [0.3, 0.62]]}  # fmt: skip
    g = DeskGeometry.from_zones(zones)
    assert np.allclose(g.divider[:, 1], 0.52)  # qo'lda stol o'rtasi (avtomatik 0.5 emas)
    assert g.cashier_depth(np.array([0.5, 0.47])) > 0


def test_geometry_sides():
    g = DeskGeometry.from_zones(ZONES)
    assert g.cashier_depth(np.array([0.5, 0.45])) > 0 > g.cashier_depth(np.array([0.5, 0.55]))


def test_hand_contact_between_cashier_and_customer():
    tr = tracker()
    frames = [[person(1, "cashier", (0.5, 0.49), staff=True), person(2, "customer", (0.51, 0.51))]
              for _ in range(30)]  # fmt: skip
    assert run(tr, frames) == []  # qo'llar hali ajralmagan: hodisa uchrashuv tugagach
    apart = [[person(1, "cashier", (0.4, 0.45), staff=True), person(2, "customer", (0.6, 0.55))]
             for _ in range(15)]  # fmt: skip
    ev = run(tr, apart, t0=1.5)
    assert [e.kind for e in ev] == ["hand_contact"]
    roles = {p["track_id"]: p["role"] for p in ev[0].persons}
    assert roles == {1: "cashier", 2: "customer"} and ev[0].confidence > 0.5
    assert 1.4 <= ev[0].end - ev[0].start <= 1.5  # butun uchrashuv
    assert ev[0].data["since_arrival_s"] == 0.0 and ev[0].data["duration_s"] >= 1.4


def test_contact_when_cashier_hand_is_beyond_desk_polygon():
    """Pul uzatish: mijoz qo'li stolda, kassir qo'li stol poligonidan tashqarida."""
    tr = tracker()
    frames = [[person(1, "cashier", (0.5, 0.36), staff=True), person(2, "customer", (0.5, 0.42))]
              for _ in range(15)]  # fmt: skip
    apart = [[person(1, "cashier", (0.4, 0.3), staff=True), person(2, "customer", (0.6, 0.55))]
             for _ in range(15)]  # fmt: skip
    assert run(tr, frames) == []
    ev = run(tr, apart, t0=0.75)
    assert [e.kind for e in ev] == ["hand_contact"]
    # ikkala qo'l ham stoldan tashqarida: kontakt emas
    out = [[person(1, "cashier", (0.5, 0.3)), person(2, "customer", (0.5, 0.65))]] * 20
    assert run(tracker(), out) == []


def test_long_contact_reported_without_waiting_for_end():
    tr = tracker(contact_max_s=1.0)
    frames = [[person(1, "cashier", (0.5, 0.49), staff=True), person(2, "customer", (0.51, 0.51))]
              for _ in range(40)]  # fmt: skip
    ev = run(tr, frames)
    assert [e.kind for e in ev] == ["hand_contact"]


def test_far_hands_or_broken_arm_no_contact():
    tr = tracker()
    far = [[person(1, "cashier", (0.35, 0.45)), person(2, "customer", (0.65, 0.55))]] * 20
    assert run(tr, far) == []
    tr = tracker()
    broken = [[person(1, "cashier", (0.5, 0.49)),
               person(2, "customer", (0.51, 0.51), elbow_conf=0.1)]] * 20  # fmt: skip
    assert run(tr, broken) == []


def test_customer_reaches_cashier_side():
    tr = tracker()
    ok = [[person(2, "customer", (0.5, 0.53))]] * 10  # o'z tomonida
    assert run(tr, ok) == []
    deep = [[person(2, "customer", (0.5, 0.43))]] * 10  # o'rtadan 0.07 o'tdi
    assert run(tr, deep, t0=1.0) == []  # qo'l hali tortilmagan
    ev = run(tr, ok, t0=1.5)
    assert [e.kind for e in ev] == ["desk_cross"] and ev[0].persons[0]["role"] == "customer"
    assert ev[0].data["share"] == 0.7
    # qisqa (0.2 s) yoki chetiga yetmagan o'tish hodisa emas
    tr = tracker()
    assert run(tr, ok + deep[:4] + ok) == []
    tr = tracker()
    shallow = [[person(2, "customer", (0.5, 0.455))]] * 20  # chegaradan o'tdi, yarmigacha emas
    assert run(tr, ok + shallow + ok) == []


def test_cashier_crossing_desk_edge_is_not_an_event():
    ok = [[person(2, "customer", (0.5, 0.53))]] * 10
    deep = [[person(2, "customer", (0.5, 0.43))]] * 10
    # kassir (xodim yuzi bilan) stol chegarasidan qo'l uzatdi
    staff = [[person(2, "customer", (0.5, 0.43), staff=True)]] * 10
    assert run(tracker(), ok + staff + ok) == []
    # kassir tomonida ko'p turgan trek bir lahza mijoz tomonga tushib, o'tdi
    tr = tracker()
    home = [[person(2, "cashier", (0.5, 0.3))]] * 40
    assert run(tr, home + deep + ok, ) == []
    # oddiy mijoz hamon hodisa beradi
    assert [e.kind for e in run(tracker(), ok + deep + ok)] == ["desk_cross"]


def test_cashier_cross_recognised_late_is_dropped_at_flush():
    from app.vision.deskstage import DeskStage

    tr = tracker()
    tr.known[7] = person(7, "customer", (0.5, 0.43), staff=True)
    st = DeskStage(None, background=False)
    st.trackers = {"cam": tr}
    emitted = []
    st._emit = lambda ev, *a: emitted.append(ev.kind)
    st.pending = {"cam": [DeskEvent("desk_cross", 1.0, 2.0,
                                    [{"role": "customer", "track_id": 7}], 0.8)]}
    st._flush(100.0, force=True)
    assert emitted == [] and st.stats["skipped"] == 1


def test_reaching_for_a_handshake_is_not_a_cross():
    """S390: qo'l berish uchun cho'zilgan qo'l o'rtadan o'tadi, bu kontakt, o'tish emas."""
    tr = tracker()
    cashier = person(1, "cashier", (0.5, 0.40), staff=True)
    reach = [[cashier, person(2, "customer", (0.5, 0.43))]] * 8  # cho'zildi, hali tegmadi
    shake = [[person(1, "cashier", (0.5, 0.42), staff=True),
              person(2, "customer", (0.5, 0.43))]] * 20  # fmt: skip
    back = [[person(1, "cashier", (0.45, 0.3), staff=True),
             person(2, "customer", (0.5, 0.56))]] * 15  # fmt: skip
    ev = run(tr, reach + shake + back)
    assert [e.kind for e in ev] == ["hand_contact"]


def test_person_too_close_to_camera_ignored():
    tr = tracker()
    p = person(2, "customer", (0.5, 0.43))
    p.box = np.array([0.0, 0.0, 0.9, 0.9])  # kadrning katta qismi: kamera oldida turibdi
    ok = [[person(2, "customer", (0.5, 0.53))]]
    assert run(tr, [[p]] * 20 + ok * 10) == []
    # kassirning o'z tomonidagi qo'li hodisa emas
    tr = tracker()
    assert run(tr, [[person(1, "cashier", (0.5, 0.43), staff=True)]] * 10) == []


def desk_frame(obj: bool):
    img = np.full((400, 600, 3), 90, np.uint8)
    cv2.rectangle(img, (180, 160), (420, 240), (110, 110, 110), -1)  # stol
    if obj:
        for i in range(6):  # yo'l-yo'l buyum (qirralari ko'p)
            cv2.rectangle(img, (280 + i * 8, 185), (284 + i * 8, 215), (250, 250, 250), -1)
    return img


def _take_put(tr, who, t=0.0):
    """Buyum olinadi, keyin qaytib qo'yiladi; `who` qo'li buyum ustida."""
    out = []
    for _ in range(5):  # buyum stolda, qo'l yo'q
        out += tr.update([], t, desk_frame(True))
        t += 0.1
    for _ in range(5):  # qo'l buyum ustida
        out += tr.update([who], t, desk_frame(True))
        t += 0.1
    for _ in range(6):  # qo'l ketdi, buyum yo'q
        out += tr.update([], t, desk_frame(False))
        t += 0.1
    for _ in range(5):  # qo'yish: buyum yana paydo bo'ladi
        out += tr.update([who], t, desk_frame(False))
        t += 0.1
    for _ in range(6):
        out += tr.update([], t, desk_frame(True))
        t += 0.1
    return out


def test_customer_take_and_put_detected():
    out = _take_put(tracker(take_settle_s=0.3), person(2, "customer", (0.53, 0.5)))
    assert [e.kind for e in out] == ["desk_take", "desk_put"]
    assert all(e.persons[0]["role"] == "customer" for e in out)


def test_cashier_take_and_put_ignored():
    # kassir tomonida turgan odam va yuz bo'yicha xodim: hodisa yo'q
    assert _take_put(tracker(take_settle_s=0.3), person(1, "cashier", (0.53, 0.47))) == []
    staff = person(2, "customer", (0.53, 0.5), staff=True)
    assert _take_put(tracker(take_settle_s=0.3), staff) == []


def test_cashier_flipping_to_customer_side_for_a_moment_ignored():
    tr = tracker(take_settle_s=0.3)
    cashier = person(1, "cashier", (0.53, 0.47))
    run(tr, [[cashier]] * 40)
    # xuddi shu trek keyingi kadrlarda mijoz tomonida ko'rinadi (pol xaritasi adashdi)
    assert _take_put(tr, person(1, "customer", (0.53, 0.5)), t=2.0) == []


def test_desk_change_by_person_without_role_ignored():
    who = person(3, "customer", (0.53, 0.5))
    who.kps[[5, 6, 11, 12], 2] = 0.1  # son ham, yelka ham ko'rinmaydi: rol noma'lum
    assert _take_put(tracker(take_settle_s=0.3), who) == []


def test_desk_change_without_hand_owner_ignored():
    tr = tracker(take_settle_s=0.3)
    out = []
    t = 0.0
    for _ in range(5):
        out += tr.update([], t, desk_frame(True))
        t += 0.1
    # qo'l bor edi, lekin hech kimning qo'li qayd etilmagan
    for _ in range(6):
        out += tr.update([], t, desk_frame(False))
        t += 0.1
    assert out == []


def test_combine_prefers_customer_face_camera():
    from app.logic.desk import combine

    a = DeskEvent("hand_contact", 10.0, 10.4, [{"role": "cashier"}, {"role": "customer"}], 0.9)
    b = DeskEvent("hand_contact", 10.3, 10.6, [{"role": "customer"}, {"role": "cashier"}], 0.6)
    ev, cams, _ = combine([(a, "cash"), (b, "cust")], ("cust",))
    assert cams == ["cust", "cash"] and ev is b and ev.data["camera"] == "cust"
    b.confidence = 0.6
    ev, cams, _ = combine([(a, "cash"), (b, "cust")])
    assert cams[0] == "cash"  # afzal kamera berilmasa: ishonchi yuqorisi


def test_fuse_two_cameras():
    a = DeskEvent("hand_contact", 10.0, 10.4, [{"role": "cashier"}, {"role": "customer"}], 0.7)
    b = DeskEvent("hand_contact", 10.3, 10.6, [{"role": "customer"}, {"role": "cashier"}], 0.6)
    c = DeskEvent("hand_contact", 20.0, 20.4, [{"role": "customer"}, {"role": "customer"}], 0.6)
    d = DeskEvent("hand_contact", 20.2, 20.5, [{"role": "cashier"}, {"role": "customer"}], 0.6)
    res = fuse({"cash": [a, c], "cust": [b, d]})
    assert len(res) == 2
    (e1, cams1, amb1), (_e2, cams2, amb2) = res
    assert cams1 == ["cash", "cust"] and not amb1 and e1.confidence == 0.8
    assert amb2 and len(cams2) == 2


@__import__("tests.conftest", fromlist=["requires_db"]).requires_db
def test_desk_stage_two_step_and_notify(client):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from app.notify.telegram import SETTINGS_KEY, TelegramSettings
    from app.storage.db import SessionLocal
    from app.storage.models import (
        Event,
        PersonSession,
        SessionStatus,
        TelegramChat,
        TelegramChatStatus,
        TelegramMessage,
        Zone,
    )
    from app.storage.settings import put_setting
    from app.vision.deskstage import DeskStage

    with SessionLocal() as db:
        for z in ZONES:
            db.add(Zone(camera_id="cam-k1-cashier", name=z["purpose"], purpose=z["purpose"],
                        kind="line" if z["purpose"] == "desk_divider" else "polygon",
                        points=z["points"], auto=True))  # fmt: skip
        tg = TelegramSettings(session_feed=False, bot_token="x")
        put_setting(db, SETTINGS_KEY, tg)
        db.add(TelegramChat(chat_id=-5, title="Nazorat", kind="group", member_status="member",
                            status=TelegramChatStatus.approved,
                            event_types=["hand_contact", "handshake",
                                         "desk_cross"]))  # fmt: skip
        db.commit()
    asked = []

    def activate(sids, at):
        asked.append(sids)
        with SessionLocal() as db:
            s = PersonSession(status=SessionStatus.open, started_at=datetime.now(UTC))
            db.add(s)
            db.commit()
            return {sids[0]: s.id}

    st = DeskStage(SessionLocal, background=False, activator=activate)
    frame = np.full((400, 600, 3), 90, np.uint8)
    W, H = 600, 400

    def tracks_for(people):
        ts, kps = [], []
        for i, p in enumerate(people):
            k = p.kps.copy()
            k[:, 0] *= W
            k[:, 1] *= H
            kps.append(k)
            data = {"person": {"role": "kassir", "person_id": None}} if p.staff else {}
            data["session"] = {"sid": p.track_id * 10, "id": None}
            ts.append(SimpleNamespace(id=p.track_id, det_index=i, box=p.box * [W, H, W, H],
                                      data=data))  # fmt: skip
        return ts, np.array(kps)

    t = 100.0
    for _ in range(40):  # 2 s qo'l kontakti
        tr, k = tracks_for([person(1, "cashier", (0.5, 0.49), staff=True),
                            person(2, "customer", (0.51, 0.51))])  # fmt: skip
        st.process([("cam-k1-cashier", frame, tr, k)], t)
        t += 0.05
    for _ in range(60):  # odamlar ketdi: qo'llar ajralgani va birlashtirish oynasi o'tadi
        st.process([("cam-k1-cashier", frame, [], None)], t)
        t += 0.05
    with SessionLocal() as db:
        (e,) = db.query(Event).all()
        # o'ng qo'l o'ng qo'lga, mijoz endigina kelgan: qo'l berib ko'rishish
        assert e.type.value == "handshake" and e.status.value == "changed"
        assert e.stage2_result["stage1_type"] == "hand_contact"
        assert e.stage2_result["verifier"] == "consistency-v1"
        assert e.stage2_result["verdict"] == "confirmed" and e.image_path
        assert e.data["cameras"] == ["cam-k1-cashier"] and len(e.data["persons"]) == 2
        assert asked == [[20]]  # faqat mijoz, kassirga sessiya ochilmaydi
        assert e.session_id and e.candidate_session_ids == [e.session_id]
        (m,) = db.query(TelegramMessage).all()
        assert "Qo'l berib ko'rishish" in m.text
    assert st.stats["events"] == 1 and st.stats["confirmed"] == 1


def test_rejected_event_opens_no_session():
    from app.logic.desk import DeskEvent
    from app.vision.deskstage import DeskStage, Job

    asked = []
    st = DeskStage(None, background=False, activator=lambda s, at: asked.append(s) or {})
    ev = DeskEvent("hand_contact", 1.0, 2.0, [{"role": "customer", "sid": 1}], 0.0)
    st._stage2(Job(0, ev, ["cam"], {}, True, clip_due=0))
    assert asked == []


def test_session_only_for_customer_events_with_cashier():
    from app.logic.desk import session_customers

    cashier = {"role": "cashier", "sid": 1}
    staff = {"role": None, "staff": True, "sid": 2}
    cust = {"role": "customer", "sid": 3}
    other = {"role": "customer", "sid": 4}
    assert session_customers("hand_contact", [cashier, cust]) == [cust]
    assert session_customers("money_transfer", [staff, cust]) == [cust]
    assert session_customers("hand_contact", [cashier, staff]) == []  # kassirning o'zi
    assert session_customers("handshake", [cust, other]) == []  # kassirsiz
    assert session_customers("desk_take", [cust]) == [cust]
    assert session_customers("desk_put", [cust]) == [cust]  # kassirdan boshqasi qo'ydi
    assert session_customers("after_hours", [cust]) == []
    assert session_customers("desk_cross", [cust]) == []
    assert session_customers("desk_cross", [cust], {"item_taken": True}) == [cust]


def test_cashier_only_contact_is_not_recorded():
    from app.logic.desk import DeskEvent
    from app.vision.deskstage import DeskStage

    st = DeskStage(None, background=False)
    st.trackers = {"cam": object()}
    pair = [{"role": "cashier", "track_id": 1}, {"role": "cashier", "track_id": 2, "staff": True}]
    st.pending = {"cam": [DeskEvent("hand_contact", 1.0, 2.0, pair, 0.6)]}
    emitted = []
    st._emit = lambda *a: emitted.append(a)
    st._flush(100.0, force=True)
    assert emitted == [] and st.stats["skipped"] == 1
    mixed = [pair[0], {"role": "customer", "track_id": 3}]
    st.pending = {"cam": [DeskEvent("hand_contact", 1.0, 2.0, mixed, 0.8)]}
    st._flush(100.0, force=True)
    assert len(emitted) == 1


def test_after_hours_cashier_only_contact_is_recorded():
    from app.logic.desk import DeskEvent
    from app.vision.deskstage import DeskStage

    st = DeskStage(None, background=False, after_hours=lambda: True)
    st.trackers = {"cam": object()}
    pair = [{"role": "cashier", "track_id": 1}, {"role": "cashier", "track_id": 2, "staff": True}]
    st.pending = {"cam": [DeskEvent("hand_contact", 1.0, 2.0, pair, 0.6)]}
    emitted = []
    st._emit = lambda ev, *a: emitted.append(ev)
    st._flush(100.0, force=True)
    assert len(emitted) == 1 and emitted[0].data["after_hours"]


def test_cashier_take_put_recognised_late_is_dropped_at_flush():
    from app.vision.deskstage import DeskStage

    tr = tracker()
    # hodisa chiqqanda trek mijoz deb ko'ringan, kutish paytida xodim qulflandi
    tr.known[7] = person(7, "customer", (0.53, 0.5), staff=True)
    st = DeskStage(None, background=False)
    st.trackers = {"cam": tr}
    emitted = []
    st._emit = lambda ev, *a: emitted.append(ev.kind)
    who = [{"role": "customer", "track_id": 7, "staff": False}]
    for kind in ("desk_take", "desk_put"):
        st.pending = {"cam": [DeskEvent(kind, 1.0, 2.0, who, 0.7)]}
        st._flush(100.0, force=True)
    assert emitted == [] and st.stats["skipped"] == 2
    # boshqa trek (oddiy mijoz): yoziladi
    st.pending = {"cam": [DeskEvent("desk_take", 1.0, 2.0,
                                    [{"role": "customer", "track_id": 8}], 0.7)]}
    st._flush(100.0, force=True)
    assert emitted == ["desk_take"]


def test_after_hours_cashier_take_is_still_recorded():
    from app.vision.deskstage import DeskStage

    tr = tracker()
    tr.known[7] = person(7, "customer", (0.53, 0.5), staff=True)
    st = DeskStage(None, background=False, after_hours=lambda: True)
    st.trackers = {"cam": tr}
    emitted = []
    st._emit = lambda ev, *a: emitted.append(ev.kind)
    st.pending = {"cam": [DeskEvent("desk_take", 1.0, 2.0,
                                    [{"role": "customer", "track_id": 7}], 0.7)]}
    st._flush(100.0, force=True)
    assert emitted == ["desk_take"]


def test_put_opens_session_plain_cross_does_not():
    from types import SimpleNamespace

    from app.logic.desk import DeskEvent
    from app.vision.deskstage import DeskStage

    asked = []
    st = DeskStage(None, background=False, activator=lambda s, at: asked.append(s) or {})
    e = SimpleNamespace(session_id=None, data={})
    ev = DeskEvent("desk_cross", 1.0, 2.0, [{"role": "customer", "sid": 7}], 0.8)
    st._open_sessions(e, ev, "desk_cross", {})
    assert asked == []
    st._open_sessions(e, ev, "desk_cross", {"item_taken": True})
    st._open_sessions(e, ev, "desk_put", {})
    assert asked == [[7], [7]]


def _kp(wrist, shoulder_x=0.3, y=0.5, conf=0.9):
    k = np.zeros((17, 3))
    k[5] = (shoulder_x, y, conf)
    k[6] = (shoulder_x + 0.1, y, conf)
    k[9] = (*wrist, conf)
    return k


def test_group_views_by_start_or_end_one_per_camera():
    from app.logic.desk import group_views

    a = DeskEvent("desk_take", 10.0, 12.0, [], 0.6)
    b = DeskEvent("desk_take", 10.5, 15.0, [], 0.5)  # boshi yaqin
    c = DeskEvent("desk_take", 13.0, 14.8, [], 0.5)  # oxiri b ga yaqin, lekin o'sha kamera
    d = DeskEvent("desk_put", 10.2, 12.1, [], 0.5)  # boshqa tur
    groups = group_views([(a, "k1"), (b, "k2"), (c, "k2"), (d, "k2")])
    assert sorted(len(g) for g in groups) == [1, 1, 2]
    assert {c for _, c in next(g for g in groups if len(g) == 2)} == {"k1", "k2"}


def test_angle_only_veto():
    from app.logic.desk import angle_only

    far = {"people": [(1, "customer", _kp((0.2, 0.5))), (2, "cashier", _kp((0.8, 0.5), 0.7))]}
    near = {"people": [(1, "customer", _kp((0.5, 0.5))), (2, "cashier", _kp((0.52, 0.5), 0.7))]}
    frames = [(10 + i * 0.1, far) for i in range(8)]
    assert angle_only(frames, 10.2, 10.5)  # ikkinchi kamera qo'llarni uzoqda ko'rdi
    assert not angle_only([*frames, (10.4, near)], 10.2, 10.5)  # bir marta yaqinlashdi
    assert not angle_only(frames[:3], 10.2, 10.5)  # kam ko'rgan: hodisa qoladi
    alone = {"people": [(1, "customer", _kp((0.2, 0.5)))]}
    assert not angle_only([(10 + i * 0.1, alone) for i in range(8)], 10.2, 10.5)


def test_stage_waits_for_second_camera():
    from types import SimpleNamespace

    from app.vision.deskstage import DeskStage

    st = DeskStage(None, background=False)
    st.trackers = {"k1": SimpleNamespace(), "k2": SimpleNamespace()}
    out = []
    st._emit = lambda ev, cams, amb, ts: out.append((ev.kind, sorted(cams)))
    pair = [{"role": "cashier", "track_id": 1}, {"role": "customer", "track_id": 2}]
    st.pending = {"k1": [DeskEvent("hand_contact", 10.0, 10.3, pair, 0.6)], "k2": []}
    st._flush(11.5)
    assert out == []  # ikkinchi kamera kutilmoqda
    st.pending["k2"].append(DeskEvent("hand_contact", 10.6, 10.9, pair, 0.5))
    st._flush(11.5)
    assert out == []  # bo'laklari ham yetib kelishi kutiladi
    st._flush(13.0)
    assert out == [("hand_contact", ["k1", "k2"])]  # 0.6 s keyin kelgan ko'rinish birlashdi
    st.pending["k1"].append(DeskEvent("desk_cross", 20.0, 20.2, [], 0.6))
    st._flush(22.0)
    assert len(out) == 1
    st._flush(24.3)
    assert out[-1] == ("desk_cross", ["k1"])  # kutish tugadi: bitta kamera bilan


def test_angle_only_contact_is_recorded_but_marked_weak():
    from app.vision.deskstage import DeskStage, Job

    st = DeskStage(None, background=False)
    st.verifier = type("V", (), {"name": "t", "verify": lambda *_: {"verdict": "confirmed"}})()
    st.stats = __import__("collections").defaultdict(int)
    ev = DeskEvent("hand_contact", 1.0, 2.0, [], 0.9, data={"angle_only": "k2"})
    st._stage2(Job(0, ev, ["k1"], {}, True, clip_due=0))
    # har qo'l uchrashuvi yoziladi: burchak aldovi rad etmaydi
    assert st.stats["confirmed"] == 1 and not st.stats.get("rejected")
    # tur ajratish yoqilsa, eski qoida: burchak aldovi rad etadi
    st = DeskStage(None, background=False)
    st.classify_hands = True
    st.verifier = type("V", (), {"name": "t", "verify": lambda *_: {"verdict": "confirmed"}})()
    st.stats = __import__("collections").defaultdict(int)
    st._stage2(Job(0, ev, ["k1"], {}, True, clip_due=0))
    assert st.stats["rejected"] == 1


def test_plain_contact_never_typed_never_rejected():
    from app.vision.deskstage import DeskStage

    res = {"verdict": "rejected", "reason": "kadrlar kam", "type": "handshake", "motion_p": 0.1,
           "action": "qol_berish"}
    DeskStage._plain_contact(res)
    assert res["verdict"] == "confirmed" and "type" not in res and "motion_p" not in res
    assert res["weak"] == "kadrlar kam" and res["model_hint"] == {"action": "qol_berish"}
    greet = {"verdict": "confirmed", "type": "handshake", "reason": "qo'l berib so'rashish"}
    DeskStage._plain_contact(greet)
    assert greet == {"verdict": "confirmed"}


def test_body_passing_over_desk_edge_is_not_a_take():
    """S390: eshikka ketayotgan mijozning boshi stol chetini to'sdi. Ramka ostidagi kataklar u
    ketmaguncha hal qilinmaydi, ketgach stol avvalgidek: hodisa yo'q."""
    tr = tracker(take_settle_s=0.3)
    walker = person(2, "customer", (0.53, 0.5))
    walker.box = np.array([0.40, 0.35, 0.62, 0.95])  # tanasi stol ustida
    head = desk_frame(False)
    cv2.rectangle(head, (280, 185), (330, 215), (20, 20, 20), -1)  # boshi stolni to'sdi
    out, t = [], 0.0
    for _ in range(5):
        out += tr.update([], t, desk_frame(False))
        t += 0.1
    for _ in range(15):  # 1.5 s turdi (settle_s dan uzoq)
        out += tr.update([walker], t, head)
        t += 0.1
    for _ in range(10):
        out += tr.update([], t, desk_frame(False))
        t += 0.1
    assert out == []


def test_item_put_while_standing_is_reported_after_leaving():
    tr = tracker(take_settle_s=0.3)
    who = person(2, "customer", (0.53, 0.5))
    who.box = np.array([0.40, 0.35, 0.62, 0.95])
    out, t = [], 0.0
    for _ in range(5):
        out += tr.update([], t, desk_frame(False))
        t += 0.1
    for _ in range(5):  # qo'ydi
        out += tr.update([who], t, desk_frame(False))
        t += 0.1
    away = person(2, "customer", (0.53, 0.5))  # qo'lini oldi, lekin turibdi
    away.kps[10, 2] = away.kps[8, 2] = 0.1
    away.box = who.box
    for _ in range(20):
        out += tr.update([away], t, desk_frame(True))
        t += 0.1
    assert out == []  # turgan joyida: hali hal qilinmaydi
    for _ in range(15):  # ketdi (ramka yana 1 s eslab turiladi)
        out += tr.update([], t, desk_frame(True))
        t += 0.1
    assert [e.kind for e in out] == ["desk_put"]
    assert out[0].start < 1.1  # vaqti qo'yilgan payt


def test_merge_fragments_of_one_change():
    from app.logic.desk import merge_into

    p = [{"track_id": 18, "role": "customer"}]
    a = DeskEvent("desk_take", 10.0, 11.0, p, 0.55, {"cells": 2, "area": 0.006, "at": [0.5, 0.8],
                                                     "box": [0.5, 0.79, 0.51, 0.84]})  # fmt: skip
    b = DeskEvent("desk_take", 10.0, 11.2, p, 0.6, {"cells": 3, "area": 0.01, "at": [0.6, 0.78],
                                                    "box": [0.59, 0.74, 0.61, 0.82]})  # fmt: skip
    c = DeskEvent("desk_put", 10.0, 11.1, p, 0.55, {"cells": 2, "area": 0.006})
    other = DeskEvent("desk_take", 10.0, 11.0, [{"track_id": 5, "role": "customer"}], 0.5,
                      {"cells": 2, "area": 0.006})  # fmt: skip
    pend = [a]
    assert merge_into(pend, b) and not merge_into(pend, c) and not merge_into(pend, other)
    assert a.data["cells"] == 5 and a.data["at"] == [0.6, 0.78] and a.data["merged"] == 2
    assert a.data["box"] == [0.5, 0.74, 0.61, 0.84] and a.end == 11.2 and a.confidence == 0.7


def test_role_from_floor_and_staff_always_cashier():
    from app.logic.desk import person_role

    g = DeskGeometry.from_zones(ZONES)
    p = person(1, "customer", (0.5, 0.6))
    assert person_role(p, g, 0.35) == "customer"
    p.floor_side = "cashier"  # pol xaritasi ustun (kadrdagi zona noto'g'ri bo'lishi mumkin)
    assert person_role(p, g, 0.35) == "cashier"
    staff = person(2, "customer", (0.5, 0.6), staff=True)
    staff.floor_side = "customer"  # kassir stoldan chiqib mijoz tomonida yuribdi
    assert person_role(staff, g, 0.35) == "cashier"


def test_cashier_walking_on_customer_side_makes_no_events():
    tr = tracker()
    cashier = person(1, "customer", (0.5, 0.45), staff=True)
    evs = run(tr, [[cashier]] * 40)
    assert evs == []


def test_body_cross_needs_floor_position_beyond_desk_edge():
    """Pol xaritasi bor bo'lsa mijoz tanasi kassir tomonida deb faqat pol bo'yicha olinadi
    (stolga suyangan mijozning soni kadrda istiqbol tufayli kassir tomoniga tushadi)."""

    def go(**floor):
        tr = tracker()
        arrive = [[person(2, "customer", (0.5, 0.53))]] * 60  # mijoz deb ko'rildi
        behind = person(2, "cashier", (0.5, 0.3))  # kadrda tanasi kassir tomonida
        for k, v in floor.items():
            setattr(behind, k, v)
        return [e for e in run(tr, arrive + [[behind]] * 80) if e.kind == "desk_cross"]

    assert go(floored=True) == []  # stol o'rtasiga yaqin: pol tomoni noaniq
    assert go(floored=True, floor_side="cashier", floor_edge=-0.2) == []  # stol ustida
    (ev,) = go(floored=True, floor_side="cashier", floor_edge=0.3)
    assert ev.data["body"] is True and ev.data["body_by"] == "floor"
    (ev,) = go()  # pol joyi noma'lum: kadr bo'yicha
    assert ev.data["body_by"] == "frame"


def test_two_cameras_disagree_on_direction():
    from app.logic.desk import combine, group_views

    put = DeskEvent("desk_put", 10.0, 11.0, [{"role": "customer"}], 0.6,
                    {"direction": 0.05, "cells": 4})
    take = DeskEvent("desk_take", 10.2, 11.1, [{"role": "customer"}], 0.7,
                     {"direction": -0.6, "cells": 8})
    (g,) = group_views([(put, "cam-a"), (take, "cam-b")])
    ev, cams, _amb = combine(g)
    assert ev.kind == "desk_take" and cams[0] == "cam-b" and ev.data["camera"] == "cam-b"
    assert ev.data["direction_views"] == ["desk_put", "desk_take"]
    assert "direction_uncertain" not in ev.data
    weak = DeskEvent("desk_take", 10.0, 11.0, [{"role": "customer"}], 0.7,
                     {"direction": -0.08, "cells": 4})
    put2 = DeskEvent("desk_put", 10.0, 11.0, [{"role": "customer"}], 0.6,
                     {"direction": 0.07, "cells": 4})
    ev, _c, _a = combine(group_views([(weak, "cam-a"), (put2, "cam-b")])[0])
    assert ev.data["direction_uncertain"] is True


def test_stage2_flips_direction_from_before_after_crops():
    from app.vision.deskstage import ConsistencyVerifier

    desk = np.full((200, 300, 3), 80, np.uint8)
    item = desk.copy()
    item[80:120, 120:180] = 220

    def jpg(img):
        return cv2.imencode(".jpg", img)[1].tobytes()

    # 1-bosqich "qo'yish" degan, lekin oldin narsa bor edi, keyin yo'q: aslida olish
    ev = DeskEvent("desk_put", 10.0, 11.0, [{"role": "customer"}], 0.7,
                   {"box": [0.35, 0.35, 0.65, 0.65], "camera": "cam"})
    hist = {"cam": [(9.0, jpg(item), {"hands": False}), (10.5, jpg(item), {"hands": True}),
                    (11.5, jpg(desk), {"hands": False})]}
    res = ConsistencyVerifier().verify(ev, hist, DeskSettings())
    assert res["verdict"] == "confirmed" and res["type"] == "desk_take"
    assert res["direction_check"] < -0.15
    ev.kind = "desk_take"
    res = ConsistencyVerifier().verify(ev, hist, DeskSettings())
    assert "type" not in res


def test_stage2_cross_confirmed_when_item_gone_from_cashier_side():
    from app.vision.deskstage import ConsistencyVerifier

    desk = np.full((200, 300, 3), 80, np.uint8)
    item = desk.copy()
    item[45:60, 140:160] = 220

    def jpg(img):
        return cv2.imencode(".jpg", img)[1].tobytes()

    ev = DeskEvent("desk_cross", 10.0, 11.0, [{"role": "customer"}], 0.8,
                   {"reach": [0.5, 0.27], "camera": "cam"})
    # kadrlarda o'tish belgisi kam (rad etilardi), lekin narsa yo'qolgan
    hist = {"cam": [(9.0, jpg(item), {"hands": False}),
                    (10.5, jpg(item), {"hands": True, "cross": False}),
                    (11.5, jpg(desk), {"hands": False})]}
    res = ConsistencyVerifier().verify(ev, hist, DeskSettings())
    assert res["verdict"] == "confirmed" and res["item_taken"] is True
    hist["cam"][-1] = (11.5, jpg(item), {"hands": False})  # narsa joyida: rad etiladi
    res = ConsistencyVerifier().verify(ev, hist, DeskSettings())
    assert res["verdict"] == "rejected" and "item_taken" not in res


def test_cross_event_records_reach_point():
    tr = tracker()
    cashier = person(1, "cashier", (0.6, 0.3))
    frames = [[cashier, person(2, "customer", (0.5, 0.42))]] * 20 + [[cashier]] * 10
    evs = [e for e in run(tr, frames) if e.kind == "desk_cross"]
    assert evs and evs[0].data["reach"] == [0.5, 0.42]
