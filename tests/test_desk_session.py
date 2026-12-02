"""The kassa's customer sessions as a pure state machine over who stands where."""

import pytest
from shapely.geometry import Polygon

from app.desk.session import in_zone

ZONE = Polygon([(100, 100), (300, 100), (300, 300), (100, 300)])


def person(box, feet=None, score=0.9):
    kp = [[0, 0, 0.0]] * 65
    if feet is not None:
        kp = [list(point) for point in kp]
        kp[15] = [feet[0] - 5, feet[1], score]
        kp[16] = [feet[0] + 5, feet[1], score]
    return {"id": 1, "box": box, "kp": kp}


def test_in_zone_uses_feet_then_box_bottom():
    assert in_zone(
        person([0, 0, 400, 250], feet=(200, 200)), ZONE
    )  # feet inside, box bottom inside too
    assert not in_zone(person([150, 0, 250, 500], feet=(200, 450)), ZONE)  # feet below the zone
    assert in_zone(person([150, 0, 250, 250]), ZONE)  # no feet seen: the box bottom
    assert in_zone(
        person([150, 0, 250, 250], feet=(200, 450), score=0.1), ZONE
    )  # unsure feet: the box bottom
    assert not in_zone(person([150, 0, 250, 250]), None)


from app.desk.session import SessionMachine, presence  # noqa: E402


def run(machine, timeline, step=0.1, allowed=lambda t: True):
    """`timeline`: (from, to, cashier tracks, customer tracks); the gaps between are nobody. Returns the events."""
    events = []
    end = max(item[1] for item in timeline) + 200
    t = 0.0
    while t <= end:
        cashier, customer = set(), set()
        for start, stop, k1, k2 in timeline:
            if start <= t < stop:
                cashier |= set(k1)
                customer |= set(k2)
        events += machine.step(
            round(t, 3), {"cashier": cashier, "customer": customer}, allowed=allowed(t)
        )
        t += step
    return events


def kinds(events):
    return [event.kind for event in events]


def test_a_visit_opens_after_three_seconds_and_finalizes_after_return_window():
    events = run(SessionMachine(), [(10, 70, {1}, {5})])
    assert kinds(events) == ["open", "close", "finalize"]
    opened, closed, final = events
    assert opened.start == pytest.approx(10, abs=0.11) and opened.at == pytest.approx(13, abs=0.11)
    assert closed.end == pytest.approx(70, abs=0.11) and closed.at == pytest.approx(90, abs=0.11)
    assert final.at == pytest.approx(190, abs=0.11) and final.tracks == {
        "cashier": {1},
        "customer": {5},
    }


def test_leaning_out_of_view_for_ten_seconds_keeps_one_session():
    events = run(SessionMachine(), [(10, 40, {1}, set()), (50, 80, {2}, set())])
    assert kinds(events) == ["open", "close", "finalize"]
    assert events[-1].tracks["cashier"] == {1, 2}


def test_coming_back_within_two_minutes_reopens():
    events = run(SessionMachine(), [(10, 40, {1}, set()), (120, 150, {3}, set())])
    assert kinds(events) == ["open", "close", "reopen", "close", "finalize"]
    assert events[-1].start == pytest.approx(10, abs=0.11) and events[-1].end == pytest.approx(
        150, abs=0.11
    )


def test_a_passer_by_under_min_session_is_discarded():
    events = run(SessionMachine(), [(10, 15, {1}, set())])
    assert kinds(events) == ["open", "close", "discard"]


def test_a_glimpse_under_three_seconds_opens_nothing():
    assert run(SessionMachine(), [(10, 12, {1}, set())]) == []


def test_two_customers_together_are_one_session():
    events = run(SessionMachine(), [(10, 60, {1, 2}, {5, 6})])
    assert kinds(events) == ["open", "close", "finalize"] and events[-1].tracks == {
        "cashier": {1, 2},
        "customer": {5, 6},
    }


def test_only_the_cashier_camera_opens_a_session():
    assert run(SessionMachine(), [(10, 60, set(), {5})]) == []


def test_the_customer_camera_keeps_an_open_session():
    events = run(SessionMachine(), [(10, 20, {1}, {5}), (20, 60, set(), {5})])
    assert kinds(events) == ["open", "close", "finalize"]
    assert events[1].end == pytest.approx(60, abs=0.11)


def test_no_session_off_hours_unless_own_people_work():
    assert run(SessionMachine(), [(10, 60, {1}, set())], allowed=lambda t: False) == []
    assert kinds(run(SessionMachine(), [(10, 60, {1}, set())], allowed=lambda t: True)) == [
        "open",
        "close",
        "finalize",
    ]


def test_a_restored_open_session_goes_on():
    machine = SessionMachine()
    machine.restore(start=100.0, last_seen=130.0)
    events = []
    for step in range(0, 3000):
        t = 131.0 + step * 0.1
        events += machine.step(t, {"cashier": {9} if t < 140 else set(), "customer": set()})
    assert kinds(events) == ["close", "finalize"] and events[0].start == 100.0


def frame(people, wh=(1000, 1000)):
    return {"wh": list(wh), "people": people}


def test_staff_tracks_never_count():
    record = frame(
        [
            {"id": 1, "box": [150, 0, 250, 250], "kp": []},
            {"id": 2, "box": [160, 0, 240, 250], "kp": []},
        ]
    )
    assert presence(record, ZONE, staff_tracks={2}) == {1}


def test_small_far_people_on_the_customer_camera_are_not_customers():
    near = {"id": 1, "box": [150, 0, 250, 250], "kp": []}  # a quarter of the picture tall
    record = frame([near])
    assert presence(record, ZONE, staff_tracks=set(), min_height=0.2) == {1}
    assert presence(record, ZONE, staff_tracks=set(), min_height=0.35) == set()


def test_replay_over_records_gives_the_sessions():
    from app.desk.session import replay

    config = {
        "zones": {
            "cashier": {"customer": [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]]},
            "customer": {},
        },
    }
    at_desk = {"id": 1, "box": [100, 400, 200, 900], "kp": []}
    records = []
    t = 0.0
    while t < 300:
        people = [at_desk] if 10 <= t < 50 else []
        records.append((t, "cashier", {"wh": [1000, 1000], "people": people}))
        t += 0.5
    assert [event.kind for event in replay(records, config)] == ["open", "close", "finalize"]


def test_a_gap_in_the_records_longer_than_leave_is_a_leaving():
    machine = SessionMachine()
    events = []
    for step in range(0, 400):  # someone at the desk 0..40 s
        events += machine.step(step * 0.1, {"cashier": {1}, "customer": set()})
    events += machine.step(
        1000.0, {"cashier": {2}, "customer": set()}
    )  # the logs went quiet (a restart), someone new
    assert [event.kind for event in events] == ["open", "close", "finalize"]
    assert events[1].end == pytest.approx(39.9, abs=0.11)
    assert events[2].end == pytest.approx(39.9, abs=0.11)


def test_a_restored_session_long_unseen_is_closed_not_continued():
    machine = SessionMachine()
    machine.restore(start=100.0, last_seen=130.0)
    events = machine.step(2000.0, {"cashier": {4}, "customer": set()})
    assert [event.kind for event in events] == ["close", "finalize"] and events[0].end == 130.0


def test_ankles_guessed_below_the_box_are_not_where_one_stands():
    """Behind a desk the model still guesses ankles, below the box it drew: the box's bottom is where one stands."""
    import numpy as np

    from app.desk.session import foot_point

    kp = np.zeros((65, 3))
    kp[15], kp[16] = [480, 1120, 0.7], [520, 1125, 0.7]
    assert foot_point({"box": [400, 300, 600, 1020], "kp": kp}) == (500, 1020)
    kp[15], kp[16] = [480, 1010, 0.7], [520, 1015, 0.7]  # seen inside the box: they are the feet
    assert foot_point({"box": [400, 300, 600, 1020], "kp": kp}) == (500, 1012.5)
