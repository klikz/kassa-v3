"""Kamera modeli: proyeksiya, homografiya, egrilik va nuqtalar bo'yicha aniqlashtirish."""

import numpy as np
import pytest

from app.logic.camerapose import (
    Pose,
    distort,
    fit,
    homography,
    image_to_plane,
    project,
    undistort,
)

TRUE = Pose(x=3.98, y=5.88, height=2.7, yaw=-100, pitch=38, roll=2, hfov=105, k1=-0.12)


def test_projection_basics():
    p = Pose(x=0, y=0, height=3, yaw=0, pitch=45, roll=0, hfov=90)
    # oldinda, kamera balandligida 45° pastda pol nuqtasi kadr markazida
    assert np.allclose(project(p, np.array([[3.0, 0, 0]])), [[0.5, 0.5]], atol=1e-9)
    # y pastga: +y tomondagi nuqta kameraning o'ng tomonida (u > 0.5)
    assert project(p, np.array([[3.0, 1.0, 0]]))[0, 0] > 0.5
    assert np.isnan(project(p, np.array([[-3.0, 0, 0]]))).all()  # ortda


def test_homography_matches_projection_and_desk_plane():
    pts = np.array([[1.0, 2.0], [3.0, 1.5], [2.0, 4.0], [4.5, 3.0]])
    for z in (0.0, 0.75):
        uv = project(TRUE, np.column_stack([pts, np.full(4, z)]))
        back = image_to_plane(TRUE, uv, z)
        assert np.allclose(back, pts, atol=1e-6)
    H = homography(TRUE)
    assert np.isclose(H[2, 2], 1.0)


def test_distort_roundtrip():
    uv = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.3]])
    assert np.allclose(undistort(TRUE, distort(TRUE, uv)), uv, atol=1e-6)


def test_fit_recovers_angles_from_few_points():
    plan = np.array([[0.5, 0.5], [5.5, 0.4], [5.5, 5.0], [0.6, 4.8], [2.4, 0.2], [3.0, 3.0]])
    img = project(TRUE, np.column_stack([plan, np.zeros(len(plan))]))
    start = TRUE.model_copy(update={"yaw": -90, "pitch": 30, "roll": 0, "hfov": 95, "k1": 0})
    got, info = fit(start, img, plan, free=("yaw", "pitch", "roll", "hfov", "k1"))
    assert abs(got.yaw - TRUE.yaw) < 0.5 and abs(got.pitch - TRUE.pitch) < 0.5
    assert abs(got.hfov - TRUE.hfov) < 1.0 and info["error_m"] < 0.02
    with pytest.raises(ValueError):
        fit(start, img[:2], plan[:2], free=("yaw", "pitch", "roll", "hfov", "k1"))
