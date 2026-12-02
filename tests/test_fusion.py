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


def test_global_track_identity_follows_bound_camera_tracks():
    """s420: yuzli kamera treki tugab, o'sha joyda yangi (yuzi hali tanilmagan) kamera treki
    shu umumiy trekka ulansa, oldingi odamning ismi unga o'tmaydi."""
    f = FloorFusion()
    xy = np.array([1.0, 1.0])
    for i in range(3):
        f.update([Obs("cam1", 1, xy, 0.25, person_id=4)], i * 0.1)
    gid = f.gid_of("cam1", 1)
    assert f.tracks[gid].person_id == 4
    f.update([Obs("cam1", 1, xy, 0.25)], 0.3)  # yuz qarori yo'qoldi
    assert f.tracks[gid].person_id is None
    f.update([Obs("cam1", 1, xy, 0.25, person_id=4)], 0.4)
    f.forget("cam1", 1)  # kamera treki tugadi
    assert f.tracks[gid].person_id is None
    f.update([Obs("cam1", 2, xy, 0.25)], 0.5)
    assert f.gid_of("cam1", 2) == gid and f.tracks[gid].person_id is None
    # bekor qilingan qaror sessiyaga belgi qoldiradi
    f.update([Obs("cam1", 2, xy, 0.25, person_id=7)], 0.6)
    f.update([Obs("cam1", 2, xy, 0.25, revoked=7)], 0.7)
    assert f.tracks[gid].person_id is None and f.tracks[gid].data["revoked"] == 7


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
    js = json.loads(get_redis().get("kassa3:floor"))
    assert len(js["tracks"]) == 1 and js["tracks"][0]["cameras"] == {
        "cam-general": 1, "cam-k1-cashier": 5,
    }  # fmt: skip
    stage.forget("cam-general", 1)
    assert stage.fusion.gid_of("cam-general", 1) is None


def _pol_stage():
    from app.vision.floor import CameraModel, FloorStage

    H = np.diag([10.0, 10.0, 1.0])  # kadr (0..1) -> 10x10 m
    cams = {c: CameraModel(c, H, r) for c, r in (("cam-a", "general"), ("cam-b", "cashier"))}
    return FloorStage(cameras=cams)


def _tr(tid, xy, person=None):
    from types import SimpleNamespace

    u, v = xy[0] * 100, xy[1] * 100  # 1000x1000 kadr, oyoq = ramka pastki o'rtasi
    t = SimpleNamespace(id=tid, box=np.array([u - 20, v - 200, u + 20, v], np.float32),
                        det_index=0, data={})  # fmt: skip
    if person:
        t.data["person"] = person
    return t


FRAME = np.zeros((1000, 1000, 3), np.uint8)
ALI = {"person_id": 7, "name": "Ali", "role": "cashier", "method": "YUZ", "conf": 0.9}


def test_floor_name_passes_to_other_camera_by_position():
    stage = _pol_stage()
    ta, tb = _tr(1, (3, 5), ALI), _tr(2, (3.05, 5))
    for i in range(8):
        stage.process([("cam-a", FRAME, [ta], None), ("cam-b", FRAME, [tb], None)], i * 0.1)
    assert tb.data["person"]["method"] == "POL"
    assert tb.data["person"]["name"] == "Ali" and tb.data["person"]["person_id"] == 7
    assert ta.data["person"]["method"] == "YUZ"
    # yuz qarori bekor qilinsa ism tushadi
    del ta.data["person"]
    ta.data["face_revoked"] = 7
    stage.process([("cam-a", FRAME, [ta], None), ("cam-b", FRAME, [tb], None)], 0.9)
    assert "person" not in tb.data


def test_floor_name_not_passed_when_someone_is_near_or_track_is_new():
    stage = _pol_stage()
    ta, tb = _tr(1, (3, 5), ALI), _tr(2, (3.05, 5))
    stage.process([("cam-a", FRAME, [ta], None), ("cam-b", FRAME, [tb], None)], 0.0)
    assert "person" not in tb.data  # trek hali yangi
    stage = _pol_stage()
    ta, tb, other = _tr(1, (3, 5), ALI), _tr(2, (3.05, 5)), _tr(3, (3.6, 5))
    for i in range(8):
        stage.process([("cam-a", FRAME, [ta], None), ("cam-b", FRAME, [tb, other], None)],
                      i * 0.1)  # fmt: skip
    assert "person" not in tb.data and "person" not in other.data


def test_pol_is_weaker_than_session_and_stronger_than_clothes():
    from app.logic.identity import strength

    pol = {"method": "POL", "conf": 0.5}
    assert strength({"method": "SESSIYA", "conf": 0.1}) > strength(pol)
    assert strength(pol) > strength({"method": "KIYIM", "conf": 0.99})


def test_desk_side_by_floor_position():
    from app.logic.floorplan import Desk, desk_side

    # 90 gradusga burilgan stol (haqiqiy kassa kabi): kassir "bottom" -> x kichik tomonda
    d = Desk(id="d", till=1, x=1.4, y=3.5, w=2.6, h=1.0, rotation=90, cashier_side="bottom")
    assert desk_side((0.4, 3.5), [d])["side"] == "cashier"
    assert desk_side((2.4, 3.0), [d])["side"] == "customer"
    assert desk_side((1.45, 3.5), [d]) is None  # stol o'rtasi: noaniq
    assert desk_side((4.5, 3.5), [d]) is None  # stoldan uzoq
    assert desk_side((0.4, 3.5), [d])["till"] == 1


def test_floor_stage_marks_desk_side_on_tracks():
    from app.logic.floorplan import Desk

    stage = _pol_stage()
    stage.desks = [Desk(id="d", till=1, x=5, y=5, w=2, h=1, cashier_side="top")]
    ta, tb = _tr(1, (5, 3.9)), _tr(2, (5, 6.2))
    for i in range(5):
        stage.process([("cam-a", FRAME, [ta, tb], None)], i * 0.1)
    assert ta.data["floor"]["desk"]["side"] == "cashier"
    assert tb.data["floor"]["desk"]["side"] == "customer"


def _seated_cam():
    """Sintetik kamera: (0, 0) da, 2.5 m balandlikda, +x tomonga 35° pastga qaragan."""
    from app.logic import camerapose
    from app.logic.camerapose import Pose
    from app.vision.floor import CameraModel

    pose = Pose(x=0, y=0, height=2.5, yaw=0, pitch=35, roll=0, hfov=90, k1=-0.1)
    return CameraModel("cam-a", camerapose.homography(pose), "general", pose), pose


def _kps_at(pose, wh, hip=None, sh=None, ank=None):
    """Berilgan dunyo nuqtalari (x, y, z) dan nuqtalar (17x3) kadr pikselida."""
    from app.logic.camerapose import project

    k = np.zeros((17, 3), np.float32)
    for idx, p in ((11, hip), (12, hip), (5, sh), (6, sh), (15, ank), (16, ank)):
        if p is not None:
            k[idx, :2] = project(pose, np.array([p]))[0] * wh
            k[idx, 2] = 0.9
    return k


def test_body_point_seated_cashier_and_standing_customer():
    from app.logic.floorplan import Desk
    from app.vision.floor import HIP_Z, SHOULDER_Z, body_point

    cm, pose = _seated_cam()
    wh, shape = (1920, 1080), (1080, 1920, 3)
    box = np.array([800, 300, 1100, 1079], np.float32)  # kadr pastigacha: oyoq ko'rinmaydi
    # stol x 2.5..3.3 da, kassir tomoni +x (kameradan uzoq)
    desk = Desk(id="d", till=1, x=2.9, y=0.0, w=2.0, h=0.8, rotation=90, cashier_side="top")
    k = _kps_at(pose, wh, hip=(3.6, 0.1, HIP_Z["sit"]))
    xy, est, how = body_point(cm, box, k, shape, [desk])
    assert est and how == "son" and np.allclose(xy, [3.6, 0.1], atol=0.02)
    # mijoz tomonida tik turgan: son 0.92 m da
    k = _kps_at(pose, wh, hip=(2.0, 0.2, HIP_Z["stand"]))
    xy, est, how = body_point(cm, box, k, shape, [desk])
    assert np.allclose(xy, [2.0, 0.2], atol=0.02)
    # faqat yelka ko'rinadi, kutish joyida o'tirgan
    k = _kps_at(pose, wh, sh=(4.0, -1.0, SHOULDER_Z["sit"]))
    xy, est, how = body_point(cm, box, k, shape, [desk], waiting=True)
    assert how == "yelka" and np.allclose(xy, [4.0, -1.0], atol=0.02)


def test_body_point_ankles_and_fallback():
    from app.vision.floor import CameraModel, body_point

    cm, pose = _seated_cam()
    wh, shape = (1920, 1080), (1080, 1920, 3)
    k = _kps_at(pose, wh, ank=(3.0, 0.5, 0.0), hip=(3.0, 0.5, 0.92))
    box = np.array([800, 300, 1100, 900], np.float32)
    xy, est, how = body_point(cm, box, k, shape)
    assert not est and how == "oyoq" and np.allclose(xy, [3.0, 0.5], atol=0.02)
    # sonlar ko'rinmasa to'piqlar o'ylab topilgan bo'lishi mumkin: yelka bo'yicha
    k = _kps_at(pose, wh, ank=(2.0, 0.5, 0.0), sh=(3.6, 0.1, 1.42))
    assert body_point(cm, box, k, shape)[2] == "yelka"
    # kamera modeli yo'q: eski usul (homografiya + foot_point)
    old = CameraModel("cam-a", cm.H, "general")
    xy, est, how = body_point(old, box, None, shape)
    assert est and how == "ramka" and np.isfinite(xy).all()


def test_pose_for_rejects_model_that_contradicts_calibration():
    from app.logic import camerapose
    from app.vision.floor import pose_for

    _, pose = _seated_cam()
    m = pose.model_dump()
    pts = camerapose.project(pose, np.array([[2, 0, 0], [3, 1, 0], [4, -1, 0], [2.5, 0.5, 0]]))
    H = np.linalg.inv(camerapose.plane_to_image(pose.model_copy(update={"k1": 0.0})))
    H = H / H[2, 2]
    assert pose_for({"camera_id": "a", "model": m}, H, pts.tolist()) is not None
    wrong = dict(m, yaw=15)  # kamera boshqa tomonga qaragan model
    assert pose_for({"camera_id": "a", "model": wrong}, H, pts.tolist()) is None
    assert pose_for({"camera_id": "a"}, H, pts.tolist()) is None


def test_point_above_horizon_has_no_floor_position():
    cm, pose = _seated_cam()
    # kamera (2.5 m) dan yuqori tekislik: pastga qaragan nur uni faqat kamera ortida kesadi
    assert np.isnan(cm.to_plan(np.array([960, 5]), (1920, 1080), 2.6)).all()
    assert np.isfinite(cm.to_plan(np.array([960, 900]), (1920, 1080), 0.0)).all()
