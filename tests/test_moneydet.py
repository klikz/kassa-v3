"""Pul detektori (T5.2): stol kesimi, letterbox, dekodlash, kameralarni birlashtirish."""

import numpy as np

from app.vision.moneydet import decode, desk_crop, fuse, letterbox


def test_desk_crop_and_letterbox():
    img = np.zeros((400, 800, 3), np.uint8)
    crop, (x0, y0) = desk_crop(img, np.array([[0.25, 0.5], [0.75, 0.5], [0.75, 0.75],
                                              [0.25, 0.75]]), expand=0.0)  # fmt: skip
    assert (x0, y0) == (200, 200) and crop.shape[:2] == (100, 400)
    lb, k = letterbox(crop, 640)
    assert lb.shape == (640, 640, 3) and k == 1.6
    assert (lb[200:, :] == 114).all()  # pastki qism to'ldirilgan


def test_decode_peaks():
    heat = np.zeros((4, 40, 40), np.float32)
    heat[0, 10, 20] = 0.9
    heat[0, 10, 21] = 0.5  # qo'shni: lokal maksimum emas
    heat[2, 30, 5] = 0.4
    wh = np.zeros((2, 40, 40), np.float32)
    wh[:, 10, 20] = (16, 8)
    off = np.full((2, 40, 40), 0.5, np.float32)
    d = decode(heat, wh, off, stride=4, thr=0.3)
    assert len(d) == 2 and d[0, 5] == 0 and d[1, 5] == 2
    np.testing.assert_allclose(d[0, :5], [82 - 8, 42 - 4, 82 + 8, 42 + 4, 0.9])
    assert fuse(
        {"a": d, "b": np.array([[0, 0, 1, 1, 0.95, 0]], np.float32)},
        ["pul", "hujjat", "telefon", "boshqa"],
    ) == {"pul": 0.95, "hujjat": 0.0, "telefon": 0.4, "boshqa": 0.0}
