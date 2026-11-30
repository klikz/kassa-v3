"""Qo'l harakati rasm namunalari: juftlik, kassir birinchi, kesmalar va konturli rasm."""

import numpy as np

from app.logic import handfeat as hf


def body(cx, wrist, conf=0.9):
    k = np.zeros((17, 3), np.float32)
    k[5], k[6] = (cx - 0.04, 0.3, conf), (cx + 0.04, 0.3, conf)
    k[7], k[8] = (cx - 0.05, 0.4, conf), (cx + 0.05, 0.4, conf)
    k[9], k[10] = (cx - 0.05, 0.5, conf), (*wrist, conf)
    k[11], k[12] = (cx - 0.03, 0.6, conf), (cx + 0.03, 0.6, conf)
    return k


def frames(n=12):
    out = []
    for i in range(n):
        img = np.full((360, 640, 3), 100 + i, np.uint8)
        t = i / (n - 1)
        a = body(0.3, (0.35 + 0.1 * t, 0.45))  # mijoz (chapda) qo'lini uzatadi
        b = body(0.6, (0.5, 0.45))
        c = body(0.9, (0.9, 0.5))  # uzoqdagi uchinchi odam
        out.append((float(i) / 10, img, [(7, "customer", a), (3, "cashier", b), (9, None, c)]))
    return out


def test_pair_and_order():
    p = hf.pick_pair(frames())
    assert (p.a, p.b) == (3, 7)  # kassir birinchi (rol bo'yicha), uchinchi odam tanlanmaydi
    assert abs(p.dist - 0.625) < 1e-3 and abs(p.center[0] - 0.475) < 0.03
    assert p.key == 11  # oxirgi kadrda eng yaqin


def test_sample_crops_image_and_input():
    fr = frames()
    s = hf.make_sample(fr)
    assert s["idx"] == [7, 11, 11]  # 0.4 s oldin, kontakt payti, keyin (oyna tugaydi)
    assert s["crops"].shape == (hf.N_FRAMES, hf.SIZE, hf.SIZE, 3)
    assert s["crops"][0].mean() != s["crops"][1].mean()  # turli kadrlar
    img = s["image"]
    assert img.shape == (720 + 360, 720, 3)
    # sariq kontur chizilgan (kesmada yo'q, rasmda bor)
    yellow = (img[..., 0] < 60) & (img[..., 1] > 180) & (img[..., 2] > 200)
    assert yellow.sum() > 100
    assert s["meta"]["roles"] == ["cashier", "customer"]
    x = hf.to_input(s["crops"][None])
    assert x.shape == (1, 3 * hf.N_FRAMES, hf.SIZE, hf.SIZE) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, 0], (s["crops"][0, ..., 2] / 255 - hf.MEAN[0]) / hf.STD[0],
                               rtol=1e-5)  # fmt: skip


def test_single_person_no_sample():
    one = [(f[0], f[1], f[2][:1]) for f in frames()]
    assert hf.pick_pair(one).b is None
    assert hf.make_sample(one) is None
    assert hf.make_sample([]) is None
