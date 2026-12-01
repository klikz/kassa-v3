"""Kutish joyi: zona hisobi, sessiya va yuz qoidalari."""

from types import SimpleNamespace

import numpy as np

from app.logic.sessions import SessionManager, TrackState, doors_from_plan
from app.logic.waiting import hip_point, inside
from app.vision.live import track_label
from app.vision.waitingstage import WaitingStage
from tests.test_sessions import DOOR, default_plan

SOFA = np.array([[0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0]])
FRAME = np.zeros((1000, 1000, 3), np.uint8)


def test_hip_point_and_inside():
    k = np.zeros((17, 3))
    k[11], k[12] = (700, 700, 0.9), (800, 700, 0.9)
    box = np.array([650, 300, 850, 900])
    assert hip_point(box, k).tolist() == [750, 700]
    assert hip_point(box, None).tolist() == [750, 690]  # nuqtalar yo'q: taxmin
    assert inside(np.array([0.75, 0.7]), [SOFA])
    assert not inside(np.array([0.25, 0.7]), [SOFA])


def test_stage_needs_dwell_both_ways():
    stage = WaitingStage(zones={"cam": [SOFA]}, dwell_s=3)
    t = SimpleNamespace(id=1, det_index=0, data={}, box=None)

    def at(x, ts):
        t.box = np.array([x - 50, 400, x + 50, 900])
        stage.process("cam", FRAME, [t], None, ts)
        return t.data.get("waiting", False)

    assert [at(750, ts) for ts in (0, 1, 3.5)] == [False, False, True]
    assert at(250, 4) and at(750, 5)  # bir zumlik chiqish hisobga olinmaydi
    assert at(250, 6) and not at(250, 9.5)
    other = SimpleNamespace(id=1, det_index=0, data={}, box=t.box)
    stage.process("cam-boshqa", FRAME, [other], None, 20)  # zonasiz kamera
    assert "waiting" not in other.data


def test_waiting_track_opens_no_session_until_it_leaves():
    m = SessionManager(doors_from_plan(default_plan()))
    mid = np.array([3.0, 3.0])
    m.update([TrackState(1, mid, waiting=True)], [], 0.0)
    assert m.open_sessions() == []
    m.update([TrackState(1, mid, 9, role="mehmon")], [], 5.0)  # o'rnidan turdi, yuzi tanildi
    assert len(m.open_sessions()) == 1


def test_waiting_session_is_not_resumed_by_location():
    m = SessionManager(doors_from_plan(default_plan()))
    m.update([TrackState(1, DOOR.copy())], [], 0.0)
    m.update([TrackState(1, DOOR + (0, 1.0), waiting=True)], [], 1.0)
    m.update([], [1], 2.0)  # kutish joyida yo'qoldi
    m.update([TrackState(2, DOOR + (0.2, 1.0))], [], 3.0)  # yonidan boshqa odam
    assert len(m.open_sessions()) == 1 and 2 not in m.by_gid  # sessiyaga yopishtirilmadi


def test_live_label():
    t = SimpleNamespace(id=4, data={"waiting": True, "person": {
        "name": "Ali", "method": "YUZ", "conf": 0.8}})  # fmt: skip
    assert track_label(t) == ("Ali · Kutmoqda · YUZ 80%", "KUTISH")
