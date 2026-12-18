"""Candidate events of a kassa session from perception records: hands meeting, things put on the desk and taken."""

import numpy as np
import pytest

from app.desk.candidates import MeetWatch, fuse_meets

CONFIG = {"contact_ratio": 0.35, "meet_min_s": 0.3, "meet_gap_s": 0.5}


def person(track, right=None, left=None, box=None):
    box = box or (track * 150, 0, track * 150 + 100, 400)
    kp = np.zeros((65, 3))
    if left is not None:
        kp[23:44] = [left[0], left[1], 0.9]
    if right is not None:
        kp[44:65] = [right[0], right[1], 0.9]
    return {"id": track, "box": list(box), "kp": kp.tolist()}


def record(*people):
    return {"wh": [1000, 1000], "people": list(people)}


def run(watch, side, frames, cashier={1}, customer={2}, step=0.1, anyone=False):
    """`frames(t)` gives the record at t; returns every meet that ended."""
    found = []
    t = 0.0
    while t <= 20.0:
        found += watch.step(round(t, 3), side, frames(t), cashier, customer, anyone)
        t += step
    return found + watch.flush(21.0)


def meeting(start, stop):
    def frames(t):
        if start <= t < stop:
            return record(person(1, right=(500, 500)), person(2, left=(510, 505)))
        return record(person(1, right=(300, 500)), person(2, left=(700, 500)))

    return frames


def test_hands_meeting_for_a_while_is_a_meet():
    found = run(MeetWatch(CONFIG), "cashier", meeting(5.0, 6.5))
    assert len(found) == 1
    meet = found[0]
    assert meet.start == pytest.approx(5.0, abs=0.11) and meet.end == pytest.approx(6.4, abs=0.11)
    assert (meet.cashier_track, meet.customer_track, meet.hands) == (1, 2, ("right", "left"))


def test_a_brush_shorter_than_the_minimum_is_not():
    assert run(MeetWatch(CONFIG), "cashier", meeting(5.0, 5.2)) == []


def test_a_short_break_does_not_cut_a_meet():
    def frames(t):
        if 5.0 <= t < 6.0 or 6.3 <= t < 7.0:
            return record(person(1, right=(500, 500)), person(2, left=(510, 505)))
        return record(person(1, right=(300, 500)), person(2, left=(700, 500)))

    found = run(MeetWatch(CONFIG), "cashier", frames)
    assert len(found) == 1 and found[0].end == pytest.approx(6.9, abs=0.11)


def test_a_persons_own_hands_never_meet():
    frames = lambda t: record(
        person(1, right=(500, 500), left=(505, 500)), person(2, left=(900, 500))
    )  # noqa: E731
    assert run(MeetWatch(CONFIG), "cashier", frames) == []


def test_someone_who_is_not_the_cashier_counts_only_with_anyone():
    frames = lambda t: record(person(3, right=(500, 500)), person(2, left=(505, 500)))  # noqa: E731
    assert run(MeetWatch(CONFIG), "cashier", frames) == []
    found = run(MeetWatch(CONFIG), "cashier", frames, anyone=True)
    assert [(meet.cashier_track, meet.giver_role) for meet in found] == [(3, "other")]
    assert fuse_meets(found)[0]["from_role"] == "other"


def test_the_cashiers_meeting_counts_in_the_waiting_area_too():
    def frames(t):
        rec = meeting(5.0, 6.5)(t)
        for p in rec["people"]:
            p["who"] = {**(p.get("who") or {}), "waiting": True}
        return rec

    assert len(run(MeetWatch(CONFIG), "cashier", frames)) == 1
    assert run(MeetWatch(CONFIG), "cashier", frames, anyone=True) == []


def test_the_sessions_customers_meeting_each_other_never_count():
    frames = lambda t: record(person(2, right=(500, 500)), person(4, left=(505, 500)))  # noqa: E731
    assert run(MeetWatch(CONFIG), "cashier", frames, customer={2, 4}) == []


def test_the_cashier_is_preferred_as_the_giver():
    frames = lambda t: record(
        person(1, right=(500, 500)), person(3, right=(500, 500)), person(2, left=(505, 500))
    )  # noqa: E731
    assert [meet.giver_role for meet in run(MeetWatch(CONFIG), "cashier", frames)] == ["cashier"]


def test_both_cameras_seeing_it_are_one_candidate():
    k1 = run(MeetWatch(CONFIG), "cashier", meeting(5.0, 6.5))
    k2 = run(MeetWatch(CONFIG), "customer", meeting(5.4, 6.8), cashier={1}, customer={2})
    later = run(MeetWatch(CONFIG), "cashier", meeting(15.0, 16.0))
    fused = fuse_meets(k1 + k2 + later)
    assert [(item["kind"], item["views"]) for item in fused] == [
        ("hands_meet", ["cashier", "customer"]),
        ("hands_meet", ["cashier"]),
    ]
    assert fused[0]["start"] == pytest.approx(5.0, abs=0.11) and fused[0]["end"] == pytest.approx(
        6.7, abs=0.11
    )


from app.desk.candidates import DeskPasses  # noqa: E402

CELL_INDEX = 5 * 32 + 10  # row 5, column 10 of a 320x180 desk: around (105, 55)


def desk_record(t, hands=(), changed=(), covered=()):
    people = [person(track, right=point) for track, point in hands]
    return {
        "wh": [320, 180],
        "people": people,
        "desk": {
            "box": [0, 0, 320, 180],
            "grid": [18, 32],
            "changed": list(changed),
            "covered": list(covered),
        },
    }


def run_desk(frames, roles, until=12.0, step=0.1):
    passes = DeskPasses()
    found = []
    t = 0.0
    while t <= until:
        found += passes.step(round(t, 3), "cashier", frames(round(t, 3)), roles)
        t += step
    return found


def test_the_cashier_puts_and_the_customer_takes():
    def frames(t):
        hands = [(1, (105, 55))] if t < 1.0 else [(2, (105, 55))] if 5.0 <= t < 6.0 else []
        changed = [CELL_INDEX] if 1.2 <= t < 6.0 else []
        covered = [CELL_INDEX] if t < 1.0 or 5.0 <= t < 6.0 else []
        return desk_record(t, hands, [c for c in changed if c not in covered], covered)

    found = run_desk(frames, {1: "cashier", 2: "customer"})
    assert [item["kind"] for item in found] == ["desk_put", "desk_take", "desk_pass"]
    passed = found[-1]
    assert (passed["from_role"], passed["to_role"]) == ("cashier", "customer")
    assert passed["start"] == pytest.approx(1.2, abs=0.11) and passed["end"] == pytest.approx(
        7.0, abs=0.21
    )


def test_putting_and_taking_back_oneself_is_no_pass():
    def frames(t):
        hands = [(1, (105, 55))] if t < 1.0 or 5.0 <= t < 6.0 else []
        changed = [CELL_INDEX] if 1.2 <= t < 5.0 else []
        return desk_record(t, hands, changed, [])

    assert [item["kind"] for item in run_desk(frames, {1: "cashier"})] == ["desk_put", "desk_take"]


def test_a_change_no_hand_made_is_nobodys():
    frames = lambda t: desk_record(t, [], [CELL_INDEX] if t >= 1.0 else [], [])  # noqa: E731
    assert run_desk(frames, {1: "cashier"}) == []


def test_hands_working_over_the_desk_put_nothing():
    frames = lambda t: desk_record(t, [(1, (105, 55))], [], [CELL_INDEX])  # noqa: E731
    assert run_desk(frames, {1: "cashier"}) == []


def test_recall_counts_labelled_candidates_against_missed_ones():
    from app.desk.candidates import candidate_recall

    events = [
        {"kind": "hands_meet", "label": "money"},
        {"kind": "hands_meet", "label": "handshake"},
        {"kind": "desk_pass", "label": "nothing"},
        {"kind": "hands_meet", "label": None},
        {"kind": "missed", "label": None},
    ]
    found = candidate_recall(events)
    assert found == {
        "found": 2,
        "missed": 1,
        "recall": pytest.approx(2 / 3),
        "false": 1,
        "unlabelled": 1,
    }


def test_replay_finds_the_candidates_of_a_session():
    from app.desk.desk import replay

    config = {
        "zones": {
            "cashier": {
                "customer": [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]],
                "cashier": [[0.6, 0.5], [1.0, 0.5], [1.0, 1.0], [0.6, 1.0]],
            },
            "customer": {},
        },
    }
    records = []
    t = 0.0
    while t < 300:
        people = []
        if 10 <= t < 50:
            kp_c = np.zeros((65, 3))
            kp_c[15] = [800, 900, 0.9]
            kp_c[16] = [810, 900, 0.9]
            kp_m = np.zeros((65, 3))
            kp_m[15] = [300, 900, 0.9]
            kp_m[16] = [310, 900, 0.9]
            if 20 <= t < 22:
                kp_c[44:65] = [600, 600, 0.9]
                kp_m[23:44] = [605, 600, 0.9]
            people = [
                {"id": 50, "box": [750, 400, 850, 910], "kp": kp_c.tolist()},
                {"id": 1, "box": [250, 400, 350, 910], "kp": kp_m.tolist()},
            ]
        records.append((t, "cashier", {"wh": [1000, 1000], "people": people}))
        t += 0.25
    (done,) = replay(records, config)
    assert [m.kind for m in done.moments] == ["hands_meet"]
    assert done.moments[0].from_role == "cashier" and done.customer.tracks == {("cashier", 1)}


def test_a_desk_learnt_anew_takes_nothing_off_it():
    """When the desk camera switches to infrared the desk watch learns the desk anew: what it had seen put is not
    taken by whoever's hand is near then."""

    def frames(t):
        hands = [(1, (105, 55))] if t < 1.0 else [(2, (105, 55))] if 4.0 <= t < 5.0 else []
        changed = [CELL_INDEX] if 1.2 <= t < 4.0 else []
        record = desk_record(t, hands, changed, [])
        if 4.0 <= t < 4.05:
            record["desk"]["reset"] = True
        return record

    assert [item["kind"] for item in run_desk(frames, {1: "cashier", 2: "customer"})] == [
        "desk_put"
    ]


def test_desk_events_tell_the_page_their_cells_but_keep_them_out_of_the_session():
    from types import SimpleNamespace

    from app.desk.candidates import CandidateWatch

    watch = CandidateWatch({})
    event = {
        "kind": "desk_put",
        "start": 1.0,
        "end": 2.0,
        "from_role": "cashier",
        "to_role": None,
        "views": ["cashier"],
        "features": {"cashier": {"cells": 2, "track": 1}},
        "live_cells": [3, 4],
    }
    other = {
        **event,
        "views": ["customer"],
        "features": {"customer": {"cells": 1, "track": 7}},
        "live_cells": [9],
    }
    watch.passes = SimpleNamespace(step=lambda *args: [dict(event)])
    watch.step(2.0, "cashier", {"people": []}, None, set())
    assert watch.drain() == []
    watch.passes = SimpleNamespace(step=lambda *args: [dict(other)])
    watch.step(2.2, "customer", {"people": []}, None, set())
    assert watch.drain() == [
        {
            **{key: value for key, value in event.items() if key != "live_cells"},
            "side": "cashier",
            "cells": [3, 4],
        },
        {
            **{key: value for key, value in other.items() if key != "live_cells"},
            "side": "customer",
            "cells": [9],
        },
    ]
    assert watch.drain() == []
    assert "live_cells" not in watch.take(3.0)[0]


def test_a_desk_event_one_camera_alone_saw_is_not_kept():
    from types import SimpleNamespace

    from app.desk.candidates import CONFIRM_WAIT_S, CandidateWatch

    def desk(kind, side, start, end, role="customer"):
        return {
            "kind": kind,
            "start": start,
            "end": end,
            "from_role": role if kind == "desk_put" else None,
            "to_role": None if kind == "desk_put" else role,
            "views": [side],
            "features": {side: {"cells": 1}},
        }

    watch = CandidateWatch({})
    steps = [
        (2.0, "cashier", desk("desk_put", "cashier", 1.0, 2.0)),  # the cashier camera's angle only
        (
            12.0,
            "cashier",
            desk("desk_put", "cashier", 11.0, 12.0),
        ),  # seen by both, named apart: kept as the customer camera named it
        (12.5, "customer", desk("desk_put", "customer", 11.2, 12.5, "cashier")),
        (13.0, "customer", desk("desk_take", "customer", 12.0, 13.0)),  # a take is no put
        (30.0, "customer", desk("desk_put", "customer", 29.0, 30.0)),
        (
            30.0 + CONFIRM_WAIT_S + 1,
            "cashier",
            desk("desk_put", "cashier", 29.5, 30.0 + CONFIRM_WAIT_S + 1),
        ),
    ]
    for tc, side, event in steps:
        watch.passes = SimpleNamespace(step=lambda *args, event=event: [event])
        watch.step(tc, side, {"people": []}, None, set())
    found = watch.take(40.0)
    assert [(item["kind"], item["views"], item["from_role"]) for item in found] == [
        ("desk_put", ["cashier", "customer"], "cashier"),
    ]


def _desk_take(side, start, end, role, track=7):
    return {
        "kind": "desk_take",
        "start": start,
        "end": end,
        "from_role": None,
        "to_role": role,
        "views": [side],
        "features": {side: {"cells": 1, "track": track}},
    }


def _run_takes(steps, config=None):
    from types import SimpleNamespace

    from app.desk.candidates import CandidateWatch

    watch = CandidateWatch(config or {})
    for tc, side, record, event in steps:
        watch.passes = SimpleNamespace(step=lambda *args, event=event: [event] if event else [])
        watch.step(tc, side, record, None, set())
    return watch.take(40.0)


def _standing(edge):
    return {"people": [{"id": 7, "box": [0, 0, 10, 10], "kp": [], "who": {"edge": edge}}]}


def test_the_customer_camera_names_whose_take_it_was():
    # The cashier camera saw the customer's hand over the cells; the customer camera saw the cashier take.
    found = _run_takes(
        [
            (2.0, "cashier", {"people": []}, _desk_take("cashier", 1.0, 2.0, "customer", track=3)),
            (2.2, "customer", {"people": []}, _desk_take("customer", 1.1, 2.2, "cashier")),
        ]
    )
    assert [(item["to_role"], item["views"]) for item in found] == [
        ("cashier", ["cashier", "customer"])
    ]


def test_a_customer_out_of_reach_takes_nothing_off_the_desk():
    far = _run_takes(
        [
            (1.0, "customer", _standing(1.5), None),
            (2.0, "cashier", {"people": []}, _desk_take("cashier", 1.0, 2.0, "customer", track=3)),
            (2.2, "customer", _standing(1.5), _desk_take("customer", 1.1, 2.2, "customer")),
        ]
    )
    assert [item["to_role"] for item in far] == []
    near = _run_takes(
        [
            (1.0, "customer", _standing(0.3), None),
            (2.0, "cashier", {"people": []}, _desk_take("cashier", 1.0, 2.0, "customer", track=3)),
            (2.2, "customer", _standing(0.3), _desk_take("customer", 1.1, 2.2, "customer")),
        ]
    )
    assert [item["to_role"] for item in near] == ["customer"]
    assert near[0]["features"]["customer"]["edge"] == 0.3
    # The reach is a setting.
    wide = _run_takes(
        [
            (1.0, "customer", _standing(1.5), None),
            (2.0, "cashier", {"people": []}, _desk_take("cashier", 1.0, 2.0, "customer", track=3)),
            (2.2, "customer", _standing(1.5), _desk_take("customer", 1.1, 2.2, "customer")),
        ],
        {"customer_reach_m": 2.0},
    )
    assert [item["to_role"] for item in wide] == ["customer"]


def test_where_the_customer_stands_unknown_keeps_the_take():
    found = _run_takes(
        [
            (2.0, "cashier", {"people": []}, _desk_take("cashier", 1.0, 2.0, "customer", track=3)),
            (2.2, "customer", {"people": []}, _desk_take("customer", 1.1, 2.2, "customer")),
        ]
    )
    assert [item["to_role"] for item in found] == ["customer"]


def test_the_default_minimum_keeps_a_quick_hand_over():
    # A real handover (2026-10-24 10:15:42) stayed under the contact ratio for 0.2 s on the customer camera.
    assert len(run(MeetWatch({}), "customer", meeting(4.95, 5.25))) == 1
    assert run(MeetWatch({}), "customer", meeting(5.0, 5.05)) == []


def test_seat_reaches_a_little_past_its_edge_and_the_picture_edge():
    from shapely.geometry import Polygon

    from app.desk.session import in_seat

    seat = Polygon([(400, 300), (600, 300), (600, 985), (400, 985)])
    standing = lambda y: {"box": [450, 100, 550, y], "kp": np.zeros((65, 3)).tolist()}  # noqa: E731
    assert in_seat(standing(1000), seat, 1000)  # cut by the picture's bottom edge
    assert in_seat(standing(320), seat, 1000) and not in_seat(standing(250), seat, 1000)
    assert not in_seat(standing(500), None, 1000)


def test_a_mostly_seated_cashier_stays_the_cashier_while_leaning_out():
    from shapely.geometry import Polygon

    from app.desk.candidates import CandidateWatch

    seat = Polygon([(0, 0), (300, 0), (300, 600), (0, 600)])
    watch = CandidateWatch({})
    seated = {"id": 1, "box": [100, 100, 200, 500], "kp": np.zeros((65, 3)).tolist()}
    leaning = {"id": 1, "box": [400, 300, 600, 900], "kp": np.zeros((65, 3)).tolist()}
    stranger = {"id": 3, "box": [700, 300, 800, 900], "kp": np.zeros((65, 3)).tolist()}
    for _ in range(20):
        assert watch._cashiers("cashier", [seated, stranger], seat, 1000, set()) == {1}
    assert watch._cashiers("cashier", [leaning, stranger], seat, 1000, set()) == {1}
    assert watch._cashiers("cashier", [stranger], seat, 1000, {3}) == {3}


def test_a_body_found_twice_never_meets_itself():
    frames = lambda t: record(
        person(3, right=(500, 500), box=(0, 0, 100, 400)),
        person(2, left=(505, 500), box=(10, 10, 95, 390)),
    )  # noqa: E731
    assert run(MeetWatch(CONFIG), "cashier", frames) == []


def test_a_meeting_the_other_camera_saw_apart_is_the_angle_not_kept():
    from app.desk.candidates import CandidateWatch

    apart = record(person(1, right=(300, 500)), person(2, left=(700, 500)))

    def watch_with(other_frames):
        watch = CandidateWatch(CONFIG)
        for step in range(200):
            t = round(step * 0.1, 3)
            watch.step(t, "cashier", meeting(5.0, 6.0)(t), None, {2}, {1})
            other = other_frames(t)
            if other is not None:
                watch.step(t + 0.05, "customer", other, None, {2}, {1})
        return [item["views"] for item in watch.take(25.0) if item["kind"] == "hands_meet"]

    # The customer camera saw the two a person's size apart all along: the cashier camera's angle.
    assert watch_with(lambda t: apart) == []
    # It saw their hands come near (within the veto, not the contact): kept.
    assert watch_with(
        lambda t: (
            record(person(1, right=(500, 500)), person(2, left=(580, 500)))
            if 5.0 <= t < 6.0
            else apart
        )
    ) == [["cashier"]]
    # Too few looks to tell (a camera dropping frames): kept.
    assert watch_with(lambda t: apart if 5.0 <= t < 5.3 else None) == [["cashier"]]
    # Nobody there to compare: kept.
    assert watch_with(lambda t: record(person(1, right=(300, 500)))) == [["cashier"]]


def test_only_meetings_and_the_customers_takes_are_shown():
    from app.desk.candidates import shown

    assert shown("hands_meet", "customer") and shown("missed", None)
    assert shown("desk_take", "customer") and shown("desk_pass", "customer")
    assert (
        not shown("desk_put", None)
        and not shown("desk_take", "cashier")
        and not shown("desk_pass", "cashier")
    )


def test_the_same_moment_back_to_back_is_one_group():
    from app.desk.candidates import group_repeats

    take = lambda at: {
        "kind": "desk_take",
        "from_role": None,
        "to_role": "customer",
        "start": at,
        "end": at + 1.0,
    }  # noqa: E731
    meet = {
        "kind": "hands_meet",
        "from_role": "cashier",
        "to_role": "customer",
        "start": 1.5,
        "end": 1.7,
    }
    missed = [
        {"kind": "missed", "start": 30.0, "end": None},
        {"kind": "missed", "start": 30.5, "end": None},
    ]
    groups = group_repeats([take(1.0), take(1.0), meet, take(2.5), take(5.4), take(9.0), *missed])
    # A meeting between them does not cut the takes; one 2.6 s after the last one's end starts anew; missed marks stay alone.
    assert [[item["kind"] for item in group] for group in groups] == [
        ["desk_take"] * 4,
        ["hands_meet"],
        ["desk_take"],
        ["missed"],
        ["missed"],
    ]


def test_a_thing_that_stood_on_the_desk_is_taken():
    """Less on the desk than it had when learnt: taken, though nobody put it there while watched."""

    def frames(t):
        hands = [(2, (105, 55))] if t < 1.0 else []
        record = desk_record(t, hands, [CELL_INDEX] if t >= 1.2 else [], [])
        record["desk"]["dir"] = [-0.4] if t >= 1.2 else []
        return record

    found = run_desk(frames, {2: "customer"})
    assert [(item["kind"], item["to_role"]) for item in found] == [("desk_take", "customer")]
    assert found[0]["start"] == pytest.approx(1.2, abs=0.11)


def test_cameras_that_disagree_go_by_the_surer_one():
    from types import SimpleNamespace

    from app.desk.candidates import CandidateWatch

    def seen(kind, side, direction, cells):
        put = kind == "desk_put"
        return {
            "kind": kind,
            "start": 1.0,
            "end": 2.0,
            "from_role": "customer" if put else None,
            "to_role": None if put else "customer",
            "views": [side],
            "features": {side: {"cells": cells, "track": 1, "dir": direction}},
            "live_cells": [],
        }

    watch = CandidateWatch({})
    for tc, side, event in (
        (2.0, "cashier", seen("desk_put", "cashier", 0.15, 2)),
        (2.2, "customer", seen("desk_take", "customer", -0.5, 6)),
    ):
        watch.passes = SimpleNamespace(step=lambda *args, e=event: [e])
        watch.step(tc, side, {"people": []}, None, set())
    (one,) = watch.take(5.0)
    assert (one["kind"], one["to_role"], one["views"]) == (
        "desk_take",
        "customer",
        ["cashier", "customer"],
    )


def test_desk_watch_tells_a_thing_gone_from_a_thing_come():
    from app.desk.desk_watch import DeskWatch

    rng = np.random.default_rng(1)
    desk = np.full((180, 320, 3), 120, np.uint8)
    thing = rng.integers(0, 255, (40, 40, 3), np.uint8)
    full = desk.copy()
    full[60:100, 100:140] = thing
    corners = [(0, 0), (320, 0), (320, 180), (0, 180)]
    for first, then, sign in ((full, desk, -1), (desk, full, 1)):
        watch = DeskWatch(corners)
        for i in range(5):
            watch.update(i * 0.1, first, [])
        out = watch.update(1.0, then, [])
        assert out["changed"] and len(out["dir"]) == len(out["changed"])
        assert np.sign(np.mean(out["dir"])) == sign
