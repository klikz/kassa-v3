"""Pol xaritasida umumiy trek: sun'iy treklar."""

import numpy as np
import pytest

from app.logic.fusion import FloorFusion, FusionSettings, Obs
from tests.conftest import requires_db

DT = 0.1


def path(a, b, n):
    return [np.array(a) + (np.array(b) - np.array(a)) * i / (n - 1) for i in range(n)]


def run(fusion, frames):
    """frames: har qadamda [(kamera, mahalliy_id, haqiqiy_odam, xy, sigma, person_id)].
    Natija: har qadamda {haqiqiy_odam: {kamera: gid}}."""
    out = []
    for i, fr in enumerate(frames):
        obs = [Obs(c, lid, np.asarray(xy, float), s, pid) for c, lid, _who, xy, s, pid in fr]
        fusion.update(obs, i * DT)
        step = {}
        for c, lid, who, *_ in fr:
            step.setdefault(who, {})[c] = fusion.gid_of(c, lid)
        out.append(step)
    return out


def crossing_frames(swap_cam1=True, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n = 60  # 6 s, ~0.9 m/s
    a, b = path((0, 0), (4, 4), n), path((4, 0), (0, 4), n)
    frames = []
    for i in range(n):
        fr = []
        # cam1 (umumiy): kesishgandan keyin mahalliy ID lar almashadi (ByteTrack xatosi)
        swapped = swap_cam1 and i >= n // 2
        ida, idb = (2, 1) if swapped else (1, 2)
        fr.append(("cam1", ida, "A", a[i] + rng.normal(0, noise, 2), 0.4, None))
        fr.append(("cam1", idb, "B", b[i] + rng.normal(0, noise, 2), 0.4, None))
        # cam2 (kassir): kesishishda trek uziladi, yangi ID bilan davom etadi
        if not (n // 2 - 3 <= i < n // 2 + 3):
            sfx = 10 if i >= n // 2 else 0
            fr.append(("cam2", 3 + sfx, "A", a[i] + rng.normal(0, noise, 2), 0.25, None))
            fr.append(("cam2", 4 + sfx, "B", b[i] + rng.normal(0, noise, 2), 0.25, None))
        frames.append(fr)
    return frames


@pytest.mark.parametrize("seed", range(20))
def test_two_people_crossing_do_not_swap(seed):
    res = run(FloorFusion(), crossing_frames(noise=0.1, seed=seed))
    first, last = res[0], res[-1]
    ga, gb = first["A"]["cam1"], first["B"]["cam1"]
    assert ga != gb
    assert first["A"]["cam2"] == ga and first["B"]["cam2"] == gb  # ikki kamera birlashdi
    # kesishgandan keyin ham (cam1 da ID almashgan, cam2 da yangi trek) har odam o'z trekida
    assert last["A"] == {"cam1": ga, "cam2": ga}
    assert last["B"] == {"cam1": gb, "cam2": gb}
    swaps = sum(1 for st in res[40:] if st["A"]["cam1"] != ga)
    assert swaps == 0


def test_single_camera_track_break_at_crossing_keeps_identity():
    """Bitta kamera: kesishishda ikkala trek uziladi va yangi ID bilan davom etadi.
    Umumiy trek harakat bashorati bo'yicha to'g'ri odamga ulanadi."""
    frames = [[o for o in fr if o[0] == "cam2"] for fr in crossing_frames(swap_cam1=False)]
    res = run(FloorFusion(), frames)
    ga, gb = res[0]["A"]["cam2"], res[0]["B"]["cam2"]
    assert res[-1]["A"]["cam2"] == ga and res[-1]["B"]["cam2"] == gb


def test_face_conflict_prevents_merge():
    f = FloorFusion()
    f.update([Obs("cam1", 1, np.array([1.0, 1.0]), 0.4, person_id=7)], 0.0)
    f.update([Obs("cam2", 5, np.array([1.1, 1.0]), 0.25, person_id=8)], 0.1)
    assert f.gid_of("cam1", 1) != f.gid_of("cam2", 5)
    f.update([Obs("cam2", 6, np.array([1.0, 1.05]), 0.25, person_id=7)], 0.2)
    assert f.gid_of("cam2", 6) == f.gid_of("cam1", 1)


def test_new_observations_from_two_cameras_merge_and_lost_tracks_end():
    f = FloorFusion(FusionSettings(lost_s=1.0))
    f.update([Obs("cam1", 1, np.array([2.0, 2.0]), 0.4), Obs("cam2", 1, np.array([2.3, 2.1]), 0.25),
              Obs("cam2", 2, np.array([5.0, 1.0]), 0.25)], 0.0)  # fmt: skip
    assert f.gid_of("cam1", 1) == f.gid_of("cam2", 1) != f.gid_of("cam2", 2)
    g = f.tracks[f.gid_of("cam1", 1)]
    assert np.linalg.norm(g.xy - [2.2, 2.07]) < 0.05  # kassir kamerasi og'irroq
    f.update([], 2.0)
    assert not f.tracks and {t.gid for t in f.ended} == {1, 2}
    assert f.gid_of("cam1", 1) is None


def test_appearance_breaks_tie_for_new_local_track():
    def sim(o, g):
        return 1.0 if o.extra == g.data.get("look") else 0.0

    f = FloorFusion(app_sim=sim)
    f.update(
        [Obs("cam1", 1, np.array([1.0, 1.0]), 0.4), Obs("cam1", 2, np.array([1.6, 1.0]), 0.4)], 0
    )
    f.tracks[f.gid_of("cam1", 1)].data["look"] = "qizil"
    f.tracks[f.gid_of("cam1", 2)].data["look"] = "ko'k"
    # cam2 da yangi trek ikkalasining o'rtasida: kiyim hal qiladi
    f.update([Obs("cam2", 9, np.array([1.3, 1.0]), 0.25, extra="ko'k")], 0.1)
    assert f.gid_of("cam2", 9) == f.gid_of("cam1", 2)


# --- vision bosqichi -----------------------------------------------------------


def test_foot_point():
    from app.vision.floor import foot_point

    box = np.array([100, 50, 200, 400], np.float32)
    k = np.zeros((17, 3), np.float32)
    k[15], k[16] = (140, 390, 0.9), (160, 394, 0.9)
    pt, est = foot_point(box, k, (480, 640, 3))
    assert not est and np.allclose(pt, [150, 392])
    # stol oyoqni to'sgan: yelka va sondan taxmin
    k2 = np.zeros((17, 3), np.float32)
    k2[5], k2[6], k2[11], k2[12] = (
        (130, 100, 0.9),
        (170, 100, 0.9),
        (135, 200, 0.9),
        (165, 200, 0.9),
    )
    pt, est = foot_point(box, k2, (480, 640, 3))
    assert est and np.allclose(pt, [150, 370])
    pt, est = foot_point(box, None, (480, 640, 3))
    assert est and np.allclose(pt, [150, 400])


@requires_db
def test_floor_stage_with_db_calibration(client):
    """Bazadagi kalibrovka bilan ikki kamera bitta odamni bitta umumiy trekka birlashtiradi."""
    import json
    from types import SimpleNamespace

    from app.logic import calibration
    from app.logic.floorplan import default_plan
    from app.storage.db import SessionLocal
    from app.vision.floor import FloorStage
    from app.web.security import get_redis

    client.login("admin", "admin123")
    r = client.post("/api/floorplan", json={"data": default_plan().model_dump(mode="json")})
    assert r.status_code == 201
    plan = np.array([[x, y] for x in (1, 4, 7) for y in (1, 3, 5)], float)
    # ikki kamera: har xil perspektiv (chizma -> kadr nisbiy)
    Hs = {
        "cam-general": np.array([[0.11, 0.02, 0.05], [0.005, 0.13, 0.02], [0.004, 0.03, 1.0]]),
        "cam-k1-cashier": np.array([[0.09, -0.01, 0.2], [0.01, 0.1, 0.1], [0.002, 0.02, 1.0]]),
    }
    for cam, H in Hs.items():
        img = calibration.apply(H, plan).tolist()
        r = client.put(f"/api/calibrations/{cam}/floor",
                       json={"image_points": img, "plan_points": plan.tolist()})  # fmt: skip
        assert r.status_code == 200, r.text
    stage = FloorStage(SessionLocal, get_redis())
    frame = np.zeros((1080, 1920, 3), np.uint8)
    k = np.zeros((17, 3), np.float32)

    def track_at(cam, tid, xy):
        u, v = calibration.apply(Hs[cam], [xy])[0] * (1920, 1080)
        k[15] = k[16] = (u, v, 0.9)
        box = np.array([u - 40, v - 300, u + 40, v + 5], np.float32)
        return SimpleNamespace(id=tid, box=box, det_index=0, data={}), k.copy()

    for i in range(10):
        xy = (2 + 0.1 * i, 3.0)
        tg, kg = track_at("cam-general", 1, xy)
        tc, kc = track_at("cam-k1-cashier", 5, (xy[0] + 0.05, xy[1]))
        stage.process([("cam-general", frame, [tg], kg[None]),
                       ("cam-k1-cashier", frame, [tc], kc[None])], i * 0.1)  # fmt: skip
    assert tg.data["floor"]["gid"] == tc.data["floor"]["gid"]
    assert abs(tg.data["floor"]["x"] - 2.93) < 0.1
    js = json.loads(get_redis().get("kassa:floor"))
    assert len(js["tracks"]) == 1 and js["tracks"][0]["cameras"] == {
        "cam-general": 1, "cam-k1-cashier": 5,
    }  # fmt: skip
    stage.forget("cam-general", 1)
    assert stage.fusion.gid_of("cam-general", 1) is None
