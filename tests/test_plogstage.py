"""Perception log bosqichi: tezlik, shaxs ma'lumoti, stol kataklari, modelsiz ishlash."""

from __future__ import annotations

import numpy as np
import pytest

from app.desk.plog import read_range
from app.vision.plogstage import PlogStage, who_of
from app.vision.tracker import Kalman, State, Track

ROLES = {"k": "cashier", "g": "general", "x": "boshqa"}
IMG = np.full((360, 640, 3), 120, np.uint8)


def track(tid=1, **data):
    t = Track(tid, Kalman(np.array([100, 50, 200, 300], float)), 0.9, 0.0, 0.0, State.tracked)
    t.det_index, t.data = 0, data
    return t


class Model:
    def __init__(self):
        self.calls = []

    def __call__(self, images, boxes):
        self.calls.append([len(b) for b in boxes])
        return [np.ones((len(b), 65, 3), np.float32) for b in boxes]


def stage(tmp_path, model=None, **kw):
    return PlogStage(None, model, tmp_path, roles=ROLES, background=False, **kw)


def rows(tmp_path, cam):
    return list(read_range(tmp_path / cam, 0, 1e6))


def test_rates_and_keypoints(tmp_path):
    m = Model()
    s = stage(tmp_path, m)
    for i in range(50):  # 25 kadr/s, 2 s
        ts = 1000 + i / 25
        s.process([("k", IMG, [track()], ts), ("g", IMG, [track(2)], ts),
                   ("x", IMG, [track(3)], ts)])  # fmt: skip
    s.close()
    k, g = rows(tmp_path, "k"), rows(tmp_path, "g")
    assert len(k) == pytest.approx(20, abs=1) and len(g) == pytest.approx(4, abs=1)
    assert len(k[0]["people"][0]["kp"]) == 65 and g[0]["people"][0]["kp"] == []
    assert not (tmp_path / "x").exists()
    assert k[0]["run"] == s.run_id and all(c == [1] for c in m.calls)


def test_who_carries_identity_floor_and_visit():
    t = track(person={"person_id": -5, "name": "M", "role": "mehmon", "method": "YUZ"},
              floor={"gid": 4, "x": 1, "y": 2,
                     "desk": {"till": 1, "side": "customer", "edge_m": 0.4}},
              session={"sid": 9, "id": None}, waiting=False)  # fmt: skip
    assert who_of(t) == {"pid": -5, "name": "M", "role": "mehmon", "method": "YUZ", "gid": 4,
                         "sid": 9, "floored": True, "side": "customer", "till": 1,
                         "edge": 0.4}  # fmt: skip
    assert who_of(track(person={"person_id": 2, "role": "kassir", "method": "TANA"}))["staff"]
    assert who_of(track()) == {}


def test_desk_cells_are_written_and_missing_model_is_fine(tmp_path):
    desk = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    s = stage(tmp_path, desks={"k": desk})
    for i in range(10):
        s.process([("k", IMG, [track()], 1000 + i / 10)])
    s.close()
    got = rows(tmp_path, "k")
    with_desk = [r for r in got if "desk" in r]
    assert 3 <= len(with_desk) < len(got)  # siyrak yoziladi
    assert with_desk[0]["desk"]["grid"] == [18, 32]


def test_slow_model_drops_old_frames(tmp_path):
    s = stage(tmp_path, Model())
    s.thread = object()  # fon oqimi bor deb: kadrlar navbatda qoladi
    s.process([("k", IMG, [track()], 1000.0)])
    s.process([("k", IMG, [track()], 1000.2)])
    assert s.stats["dropped"] == 1
    s.thread = None
    s.drain()
    s.close()
    assert [r["t"] for r in rows(tmp_path, "k")] == [1000.2]


def test_lost_tracks_are_not_written(tmp_path):
    s = stage(tmp_path, Model())
    t = track()
    t.det_index = -1
    s.process([("k", IMG, [t], 1000.0)])
    s.close()
    assert rows(tmp_path, "k")[0]["people"] == []
