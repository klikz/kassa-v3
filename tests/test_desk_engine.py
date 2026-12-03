"""Bitta kassa dvigateli: sessiyalar, hodisa egalari, boshdagi salomlashish, ishdan tashqari."""

from __future__ import annotations

import numpy as np
import pytest

from app.desk.desk import Desk, replay

CONFIG = {"till": 1, "zones": {"cashier": {}, "customer": {}}, "customer_near_m": 1.2}


def person(track, hand=None, side="customer", box=(250, 400, 350, 900), **who):
    """Pol xaritasida joyi ma'lum odam; `hand`: o'ng qo'l barmoqlari shu nuqtada."""
    kp = np.zeros((65, 3))
    kp[5], kp[6] = [box[0], 450, 0.9], [box[2], 450, 0.9]  # yelka eni 100 px
    if hand is not None:
        kp[10] = [*hand, 0.9]
        kp[44:65] = [*hand, 0.9]
    info = {"floored": True, "side": side, "till": 1, "edge": 0.3, **who}
    return {"id": track, "box": list(box), "kp": kp.tolist(), "who": info}


def cashier(hand=None, track=50, **who):
    return person(track, hand, "cashier", (750, 400, 850, 900), staff=True, pid=7, method="YUZ",
                  role="kassir", **who)  # fmt: skip


def frames(until, scene, step=0.1, sides=("cashier", "customer")):
    """`scene(t)` -> kadrdagi odamlar; ikkala kamera bir xil ko'radi (treklari har xil raqamli)."""
    out, t = [], 0.0
    while t < until:
        for i, side in enumerate(sides):
            people = [{**p, "id": p["id"] + 1000 * i} for p in scene(round(t, 2))]
            out.append(
                (
                    round(t + 0.01 * i, 3),
                    side,
                    {
                        "wh": [1000, 1000],
                        "people": people,
                        "run": "r1",
                        "tc": round(t + 0.01 * i, 3),
                    },
                )
            )
        t += step
    return out  # fmt: skip


def kinds(session):
    return [m.kind for m in session.moments]


def test_meeting_makes_one_session_with_customer_and_cashier():
    def scene(t):
        here = 10 <= t < 40
        touch = (600, 600) if 20 <= t < 21 else None
        mine = (610, 600) if touch else None
        out = [cashier(touch)]
        return out + ([person(1, mine, pid=3, method="YUZ", sid=11, gid=5)] if here else [])

    (s,) = replay(frames(250, scene), CONFIG)
    assert kinds(s) == ["hands_meet"] and s.moments[0].shown
    assert s.moments[0].views == ["cashier", "customer"] and s.moments[0].from_role == "cashier"
    assert s.customer.pid == 3 and s.cashier_pid == 7 and s.customer.sids == {("r1", 11)}
    assert s.start == pytest.approx(10, abs=0.6) and s.end == pytest.approx(40, abs=0.6)


def test_visit_without_events_is_no_session():
    def scene(t):
        return [cashier()] + ([person(1, gid=5)] if 10 <= t < 60 else [])

    assert replay(frames(260, scene), CONFIG) == []


def test_greeting_on_arrival_is_found_and_kept_however_short():
    """Kelgan zahoti salomlashib, 3 soniyaga yetmay ketgan odam ham yo'qolmaydi."""

    def scene(t):
        if not 10 <= t < 12:
            return [cashier()]
        touch = 10.5 <= t < 11.2
        return [cashier((600, 600) if touch else None),
                person(1, (610, 600) if touch else None, gid=5)]  # fmt: skip

    (s,) = replay(frames(200, scene), CONFIG)
    assert kinds(s) == ["hands_meet"]
    assert s.moments[0].start == pytest.approx(10.5, abs=0.15)


def test_meeting_before_the_session_opens_is_found_once():
    def scene(t):
        if not 10 <= t < 40:
            return [cashier()]
        touch = 11 <= t < 12  # sessiya odatda 13 s da ochilardi
        return [cashier((600, 600) if touch else None),
                person(1, (610, 600) if touch else None, gid=5)]  # fmt: skip

    (s,) = replay(frames(250, scene), CONFIG)
    assert kinds(s) == ["hands_meet"]


def test_two_customers_together_get_their_own_events():
    a_box, b_box = (250, 400, 350, 900), (100, 400, 200, 900)

    def scene(t):
        out = [cashier((600, 600) if 20 <= t < 21 or 30 <= t < 31 else None)]
        if 10 <= t < 60:
            hand = (610, 600) if 20 <= t < 21 else None
            out.append(person(1, hand, box=a_box, pid=3, method="YUZ", sid=11, gid=5))
        if 12 <= t < 50:
            hand = (610, 600) if 30 <= t < 31 else None
            out.append(person(2, hand, box=b_box, pid=4, method="YUZ", sid=12, gid=6))
        return out

    a, b = replay(frames(260, scene), CONFIG)
    assert (a.customer.pid, b.customer.pid) == (3, 4)
    assert a.moments[0].start == pytest.approx(20, abs=0.3)
    assert b.moments[0].start == pytest.approx(30, abs=0.3)
    assert len(a.moments) == len(b.moments) == 1
    assert b.end < a.end  # keyin kirgan oldin ketdi, birinchisi yopilmadi


def test_companion_without_events_is_not_a_session():
    def scene(t):
        out = [cashier((600, 600) if 20 <= t < 21 else None)]
        if 10 <= t < 60:
            hand = (610, 600) if 20 <= t < 21 else None
            out.append(person(1, hand, pid=3, method="YUZ", sid=11, gid=5))
            out.append(person(2, box=(100, 400, 200, 900), pid=4, method="YUZ", sid=12, gid=6))
        return out

    (s,) = replay(frames(260, scene), CONFIG)
    assert s.customer.pid == 3


def test_same_person_on_new_track_is_one_customer():
    """Trek uzilib yangi raqam bilan qaytsa ham (umumiy trek o'sha) bitta sessiya."""

    def scene(t):
        touch = 20 <= t < 21 or 40 <= t < 41
        out = [cashier((600, 600) if touch else None)]
        if 10 <= t < 30:
            out.append(person(1, (610, 600) if touch else None, sid=11, gid=5))
        elif 31 <= t < 50:
            out.append(person(2, (610, 600) if touch else None, sid=11, gid=5))
        return out

    (s,) = replay(frames(250, scene), CONFIG)
    assert kinds(s) == ["hands_meet", "hands_meet"]


def test_people_known_apart_are_never_joined():
    """Umumiy trek almashib ketsa ham yuzidan har xil tanilganlar bir odam bo'lmaydi."""

    def scene(t):
        touch = 20 <= t < 21 or 40 <= t < 41
        out = [cashier((600, 600) if touch else None)]
        if 10 <= t < 30:
            out.append(person(1, (610, 600) if touch else None, pid=3, method="YUZ", gid=5))
        elif 31 <= t < 50:
            out.append(person(2, (610, 600) if touch else None, pid=4, method="YUZ", gid=5))
        return out

    a, b = replay(frames(250, scene), CONFIG)
    assert (a.customer.pid, b.customer.pid) == (3, 4)


def test_people_waiting_or_staff_do_not_count():
    def scene(t):
        touch = 20 <= t < 21
        out = [cashier((600, 600) if touch else None)]
        if 10 <= t < 60:
            hand = (610, 600) if touch else None
            out.append(person(1, hand, waiting=True, gid=5))
            out.append(person(2, hand, staff=True, pid=9, method="YUZ", gid=6))
        return out

    assert replay(frames(260, scene), CONFIG) == []


def test_giver_who_is_not_the_cashier_is_named_off_hours_only():
    def scene(t):
        touch = 20 <= t < 21
        out = [cashier()]
        if 10 <= t < 60:
            out.append(person(1, (610, 600) if touch else None, pid=3, method="YUZ", gid=5))
        if 18 <= t < 25:  # stol yonida boshqa odam (mijoz joyida emas)
            out.append(person(2, (600, 600) if touch else None, side=None,
                              box=(500, 400, 600, 900), pid=8, method="YUZ", gid=6))  # fmt: skip
        return out

    assert replay(frames(260, scene), CONFIG) == []
    (s,) = replay(frames(260, scene), CONFIG, off_hours=lambda _t: True)
    (meet,) = [m for m in s.moments if m.from_role == "other"]
    assert meet.giver_pid == 8


def test_two_tills_do_not_mix():
    """Boshqa kassa oldida turgan odam bu kassaning mijozi emas."""

    def scene(t):
        touch = 20 <= t < 21
        out = [cashier((600, 600) if touch else None)]
        if 10 <= t < 60:
            out.append(person(1, (610, 600) if touch else None, till=2, gid=5))
        return out

    assert replay(frames(260, scene), CONFIG) == []


def test_off_hours_everything_is_shown():
    cells = {"box": [0, 0, 1000, 1000], "grid": [18, 32], "covered": []}

    def desk_frames():
        for tc, side, rec in frames(250, lambda t: [cashier((500, 500)) if 10 <= t < 30
                                                    else cashier()]):  # fmt: skip
            yield tc, side, {**rec, "desk": {**cells, "changed": [304] if tc >= 15 else []}}

    assert replay(desk_frames(), CONFIG) == []
    (s,) = replay(desk_frames(), CONFIG, off_hours=lambda _t: True)
    assert s.off_hours and all(m.shown for m in s.moments) and s.customer.pid == 7


def test_crossing_is_shown_when_both_cameras_saw_it():
    from app.logic.deskgeom import DeskGeometry

    zones = [{"purpose": "desk", "points": [[0.3, 0.5], [0.7, 0.5], [0.7, 0.8], [0.3, 0.8]]},
             {"purpose": "cashier_side",
              "points": [[0.3, 0.3], [0.7, 0.3], [0.7, 0.4]]}]  # fmt: skip
    zones = [{**z, "auto": False} for z in zones]
    g = DeskGeometry.from_zones(zones)

    def scene(t):
        out = [cashier()]
        if 10 <= t < 60:
            out.append(person(1, (500, 520) if 20 <= t < 22 else None, gid=5))
        return out

    (s,) = replay(frames(260, scene), {**CONFIG, "geometry": {"cashier": g, "customer": g}})
    assert kinds(s) == ["desk_cross"] and s.moments[0].views == ["cashier", "customer"]
    one = replay(frames(260, scene), {**CONFIG, "geometry": {"cashier": g}})
    assert one == []  # bitta kamera ko'rgan o'tish ko'rsatilmaydi


def test_stranger_in_the_cashiers_seat_is_told_once():
    desk = Desk({**CONFIG, "stranger_s": 5.0})
    for tc, side, rec in frames(20, lambda t: [person(3, side="cashier", pid=5, method="YUZ")]):
        desk.observe(tc, side, rec)
    assert [(s.pid, s.till) for s in desk.strangers] == [(5, 1)]


def test_open_session_holds_its_recording():
    desk = Desk(CONFIG)
    scene = lambda t: [cashier(), person(1, gid=5)] if t >= 10 else [cashier()]  # noqa: E731
    for tc, side, rec in frames(600, scene, step=0.2):
        desk.observe(tc, side, rec)
    assert desk.active_since == pytest.approx(10, abs=0.3)
    assert len(desk.light) < 4000  # uzoq sessiya xotirani to'ldirmaydi


def test_unknown_floor_uses_the_drawn_zones():
    """Kalibrovkasiz kamera: zonalar kadrda chizilgan."""
    config = {"zones": {"cashier": {"customer": [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]],
                                    "cashier": [[0.6, 0.5], [1, 0.5], [1, 1], [0.6, 1]]},
                        "customer": {}}}  # fmt: skip

    def scene(t):
        touch = 20 <= t < 21
        out = [cashier((600, 600) if touch else None)]
        if 10 <= t < 60:
            out.append(person(1, (610, 600) if touch else None))
        for p in out:
            p["who"] = {}
        return out

    (s,) = replay(frames(260, scene, sides=("cashier",)), config)
    assert kinds(s) == ["hands_meet"] and s.customer.tracks == {("cashier", 1)}
