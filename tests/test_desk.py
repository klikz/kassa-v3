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
    ev = run(tr, frames)
    assert [e.kind for e in ev] == ["hand_contact"]
    roles = {p["track_id"]: p["role"] for p in ev[0].persons}
    assert roles == {1: "cashier", 2: "customer"} and ev[0].confidence > 0.5
    assert 0.25 <= ev[0].end - ev[0].start <= 0.35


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
    ev = run(tr, deep, t0=1.0)
    assert [e.kind for e in ev] == ["desk_cross"] and ev[0].persons[0]["role"] == "customer"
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


def test_desk_change_without_hand_owner_ignored():
    tr = tracker(take_settle_s=0.3)
    out = []
    t = 0.0
    for _ in range(5):
        out += tr.update([], t, desk_frame(True))
        t += 0.1
    tr.had_hands = True  # qo'l bor edi, lekin hech kimning qo'li qayd etilmagan
    for _ in range(6):
        out += tr.update([], t, desk_frame(False))
        t += 0.1
    assert out == []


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
    from types import SimpleNamespace

    from app.notify.telegram import SETTINGS_KEY, TelegramSettings
    from app.storage.db import SessionLocal
    from app.storage.models import Event, TelegramChat, TelegramChatStatus, TelegramMessage, Zone
    from app.storage.settings import put_setting
    from app.vision.deskstage import DeskStage

    with SessionLocal() as db:
        for z in ZONES:
            db.add(Zone(camera_id="cam-k1-cashier", name=z["purpose"], purpose=z["purpose"],
                        kind="line" if z["purpose"] == "desk_divider" else "polygon",
                        points=z["points"], auto=True))  # fmt: skip
        put_setting(db, SETTINGS_KEY, TelegramSettings(enabled=True, silent_mode=False,
                                                       bot_token="x"))  # fmt: skip
        db.add(TelegramChat(chat_id=-5, title="Nazorat", kind="group", member_status="member",
                            status=TelegramChatStatus.approved,
                            event_types=["hand_contact", "desk_cross"]))  # fmt: skip
        db.commit()
    st = DeskStage(SessionLocal, background=False)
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
            ts.append(SimpleNamespace(id=p.track_id, det_index=i, box=p.box * [W, H, W, H],
                                      data=data))  # fmt: skip
        return ts, np.array(kps)

    t = 100.0
    for _ in range(40):  # 2 s qo'l kontakti
        tr, k = tracks_for([person(1, "cashier", (0.5, 0.49), staff=True),
                            person(2, "customer", (0.51, 0.51))])  # fmt: skip
        st.process([("cam-k1-cashier", frame, tr, k)], t)
        t += 0.05
    for _ in range(30):  # odamlar ketdi, birlashtirish oynasi o'tadi
        st.process([("cam-k1-cashier", frame, [], None)], t)
        t += 0.05
    with SessionLocal() as db:
        (e,) = db.query(Event).all()
        assert e.type.value == "hand_contact" and e.status.value == "confirmed"
        assert e.stage2_result["verifier"] == "consistency-v1"
        assert e.stage2_result["verdict"] == "confirmed" and e.image_path
        assert e.data["cameras"] == ["cam-k1-cashier"] and len(e.data["persons"]) == 2
        (m,) = db.query(TelegramMessage).all()
        assert "Qo'l kontakti" in m.text
    assert st.stats["events"] == 1 and st.stats["confirmed"] == 1
