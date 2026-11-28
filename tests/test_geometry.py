import numpy as np
import pytest

from app.logic import calibration
from app.logic.floorplan import (
    CameraPlacement,
    Column,
    Desk,
    Door,
    FloorplanData,
    Room,
    coverage,
    default_plan,
    desk_corners,
    desk_sides,
    door_line,
    door_zone,
)


def _true_h():
    # Haqiqiy kamera: pol (m) -> kadr (px) perspektiv o'zgarishi
    return np.array([[180.0, 40.0, 300.0], [10.0, 90.0, 200.0], [0.01, 0.08, 1.0]])


def test_homography_recovers_known_mapping():
    Hp2i = _true_h()
    plan = np.array([[0, 0], [4, 0], [4, 3], [0, 3], [2, 1.5], [1, 2.5]], dtype=float)
    img = calibration.apply(Hp2i, plan)
    res = calibration.compute(img.tolist(), plan.tolist())
    assert res.method == "loo"
    assert res.error_m < 1e-4
    np.testing.assert_allclose(calibration.plan_to_image(res.H, plan), img, atol=1e-6)


def test_homography_error_with_noise_is_reported():
    rng = np.random.default_rng(0)
    plan = np.array([[x, y] for x in (0, 2, 4) for y in (0, 1.5, 3)], dtype=float)
    img = calibration.apply(_true_h(), plan) + rng.normal(0, 2, (9, 2))
    res = calibration.compute(img, plan)
    assert 0.005 < res.error_m < 0.15  # 2 px shovqin -> santimetrlar


def test_check_points_error():
    plan = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], dtype=float)
    img = calibration.apply(_true_h(), plan)
    check_plan = np.array([[2, 1.5]])
    check_img = calibration.apply(_true_h(), check_plan) + [[30, 0]]  # 30 px xato
    res = calibration.compute(img, plan, check_img, check_plan)
    assert res.method == "check"
    assert res.error_m > 0.05


def test_poorly_spread_points_show_large_error():
    # deyarli bir chiziqdagi nuqtalar: LOO xatosi katta chiqib, ogohlantiradi
    plan = np.array([[0, 0], [1, 0.7], [2, 1.5], [3, 2.2], [4, 0], [0, 3]], dtype=float)
    img = calibration.apply(_true_h(), plan) + np.random.default_rng(1).normal(0, 3, (6, 2))
    assert calibration.compute(img, plan).max_error_m > 0.15


def test_homography_rejects_bad_input():
    with pytest.raises(ValueError):
        calibration.compute([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 1], [2, 2]])
    with pytest.raises(ValueError):
        calibration.compute([[0, 0], [1, 1], [2, 2], [3, 3]], [[0, 0], [1, 0], [2, 1], [0, 2]])


def test_desk_sides_follow_rotation():
    d = Desk(id="d", till=1, x=2, y=2, w=2, h=1, rotation=0, cashier_side="top", side_depth=0.5)
    sides = desk_sides(d)
    assert sides["cashier_side"][:, 1].max() == pytest.approx(1.5)  # stol tepasi y=1.5
    assert sides["customer_side"][:, 1].min() == pytest.approx(2.5)
    d180 = d.model_copy(update={"rotation": 180})
    assert desk_sides(d180)["cashier_side"][:, 1].min() == pytest.approx(2.5)
    assert desk_corners(d).shape == (4, 2)


def test_door_zone_points_inside_room():
    room = Room(width=8, height=6)
    z = door_zone(Door(id="d", x1=3.5, y1=0, x2=4.5, y2=0, depth=1), room)
    assert z[:, 1].max() == pytest.approx(1.0)
    line = door_line(Door(id="d", x1=8, y1=2, x2=8, y2=3), room, offset=0.5)
    assert line[:, 0] == pytest.approx([7.5, 7.5])


def test_coverage_and_gaps():
    fp = FloorplanData(
        room=Room(width=4, height=4),
        cameras=[CameraPlacement(camera_id="c", x=0, y=0, yaw=45, fov=60, range=10)],
    )
    cov = coverage(fp, cell=0.5)
    assert 0 < cov["uncovered_ratio"] < 1
    assert cov["gaps"], "60 graduslik kamera burchaklarni ko'rmaydi"
    full = fp.model_copy(update={"cameras": [fp.cameras[0].model_copy(update={"fov": 120})]})
    assert coverage(full, 0.5)["uncovered_ratio"] < cov["uncovered_ratio"]


def test_column_blocks_view():
    base = FloorplanData(
        room=Room(width=6, height=2),
        cameras=[CameraPlacement(camera_id="c", x=0, y=1, yaw=0, fov=40, range=10)],
    )
    with_col = base.model_copy(update={"columns": [Column(x=2, y=0.7, w=0.6, h=0.6)]})
    assert coverage(with_col, 0.25)["uncovered_ratio"] > coverage(base, 0.25)["uncovered_ratio"]


def test_default_plan_has_k1_cameras():
    fp = default_plan()
    assert {c.camera_id for c in fp.cameras} == {"cam-general", "cam-k1-customer", "cam-k1-cashier"}
    cov = coverage(fp)
    assert cov["per_camera"]["cam-general"] > 0.3


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        FloorplanData(
            room=Room(width=1, height=1),
            cameras=[CameraPlacement(camera_id="a", x=0, y=0)] * 2,
        )


def test_autozones_project_into_frame():
    from app.logic import autozones

    fp = default_plan()
    # Soxta kamera: chizmaning 8x6 m qismini kadrga (0..1) tekis joylaydi
    H_plan2img = np.array([[1 / 8, 0, 0], [0, 1 / 6, 0], [0, 0, 1.0]])
    H = np.linalg.inv(H_plan2img)  # kadr -> chizma
    zones = autozones.build(fp, {"floor": H}, till=1)
    purposes = {z["purpose"] for z in zones}
    assert {"door", "entry_line", "desk", "cashier_side", "customer_side"} <= purposes
    for z in zones:
        assert all(0 <= x <= 1 and 0 <= y <= 1 for x, y in z["points"])
    desk = next(z for z in zones if z["purpose"] == "desk")
    xs = [p[0] for p in desk["points"]]
    assert min(xs) == pytest.approx((2.5 - 0.8) / 8, abs=1e-3)


def test_autozones_clip_and_skip_other_tills():
    from app.logic import autozones

    fp = default_plan()
    # Faqat xonaning chap yarmini ko'radigan kamera: eshik (x=3.5..4.5) chetda kesiladi
    H = np.linalg.inv(np.array([[1 / 4, 0, 0], [0, 1 / 6, 0], [0, 0, 1.0]]))
    zones = autozones.build(fp, {"floor": H}, till=2)
    assert not any(z["purpose"] == "desk" for z in zones)  # 2-kassa stoli yo'q
    assert all(0 <= x <= 1 for z in zones for x, _ in z["points"])
