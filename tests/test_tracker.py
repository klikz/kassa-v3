import numpy as np
import pytest

from app.vision.models import box_to_center_scale, crop_affine, letterbox, nms
from app.vision.tracker import ByteTracker, iou_matrix

FPS = 20


def _box(cx, cy, w=60, h=160, s=0.9):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, s]


def run(frames):
    tr = ByteTracker()
    ids = []
    for i, dets in enumerate(frames):
        out = tr.update(np.array(dets, np.float32).reshape(-1, 5), i / FPS)
        ids.append({t.id: t.box.copy() for t in out})
    return tr, ids


def test_iou():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    assert np.allclose(iou_matrix(a, b), [[1 / 3, 0]], atol=1e-4)


def test_two_people_walking_keep_ids():
    frames = [[_box(100 + 4 * i, 300), _box(600 - 3 * i, 320)] for i in range(60)]
    _, ids = run(frames)
    assert all(len(f) == 2 for f in ids[2:])
    assert set(ids[-1]) == set(ids[5])
    # chapdagi chapdan o'ngga yuradi
    left = min(ids[5], key=lambda k: ids[5][k][0])
    assert ids[-1][left][0] > ids[5][left][0]


def test_short_occlusion_resumes_same_id():
    frames = [[_box(100 + 5 * i, 300)] for i in range(20)]
    frames += [[] for _ in range(15)]  # 0.75 s ko'rinmadi
    frames += [[_box(100 + 5 * i, 300)] for i in range(35, 50)]
    tr, ids = run(frames)
    assert set(ids[19]) == set(ids[-1])
    assert tr.next_id == 2


def test_low_score_keeps_track_but_does_not_create():
    frames = [[_box(200, 300)] for _ in range(10)]
    frames += [[_box(200, 300, s=0.3)] for _ in range(10)]  # to'silib xiralashdi
    frames += [[_box(500, 300, s=0.3)]]  # yangi xira detektsiya trek ochmaydi
    tr, ids = run(frames)
    assert len(ids[19]) == 1 and set(ids[19]) == set(ids[9])
    assert tr.next_id == 2


def test_long_absence_ends_track():
    tr = ByteTracker()
    for i in range(10):
        tr.update(np.array([_box(200, 300)]), i / FPS)
    ended = []
    for i in range(10, 10 + 3 * FPS):
        tr.update(np.zeros((0, 5)), i / FPS)
        ended += tr.ended
    assert [t.id for t in ended] == [1]
    tr.update(np.array([_box(200, 300)]), 5.0)
    tr.update(np.array([_box(200, 300)]), 5.05)
    assert [t.id for t in tr.started] == [2]


def test_nms_and_letterbox():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], np.float32)
    out = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5, 0.5)
    assert out[:, 4].tolist() == pytest.approx([0.9, 0.7])
    img = np.zeros((360, 640, 3), np.uint8)
    x, lb = letterbox(img, 640)
    assert x.shape == (640, 640, 3) and lb.scale == 1.0 and x[400, 10, 0] == 114


def test_pose_crop_maps_back():
    img = np.zeros((400, 600, 3), np.uint8)
    img[200, 300] = 255  # nuqta
    c, s = box_to_center_scale(np.array([250, 100, 350, 300]), 288 / 384)
    crop = crop_affine(img, c, s, (288, 384))
    y, x = np.unravel_index(crop[..., 0].argmax(), crop.shape[:2])
    # teskari: x / w * s + c - s / 2
    assert abs(x / 288 * s[0] + c[0] - s[0] / 2 - 300) < 2
    assert abs(y / 384 * s[1] + c[1] - s[1] / 2 - 200) < 2
