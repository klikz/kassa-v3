"""Kiyim bo'yicha tanish: rang, tana qismlari, profil, qaror va vision bosqichi."""

from types import SimpleNamespace

import numpy as np

from app.logic.appearance import (
    AppearanceObs,
    AppearanceSettings,
    Profile,
    color_similarity,
    compare,
    rank,
    upper_only_for,
)
from app.vision.appearancestage import AppearanceStage, infer_role
from app.vision.reid import (
    AppearanceExtractor,
    FeatureCenter,
    body_regions,
    body_view,
    color_hist,
    occlusion,
)

BGR = {"red": (30, 30, 200), "blue": (200, 60, 30), "black": (20, 20, 20), "white": (235, 235, 235)}


def person_img(upper="red", lower="blue", h=480, w=640, x=270, y=60):
    """Oddiy "odam": ustki va pastki kiyim to'rtburchaklari, ramka va 17 nuqta."""
    img = np.full((h, w, 3), 128, np.uint8)
    img[y : y + 40, x + 30 : x + 70] = (150, 170, 200)  # bosh
    img[y + 40 : y + 160, x : x + 100] = BGR[upper]
    img[y + 160 : y + 330, x + 10 : x + 90] = BGR[lower]
    box = np.array([x - 5, y - 5, x + 105, y + 335, 0.9], np.float32)
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[0] = (x + 50, y + 20, 0.9)
    k[5], k[6] = (x + 90, y + 45, 0.9), (x + 10, y + 45, 0.9)  # oldidan: chap yelka o'ngda
    k[11], k[12] = (x + 75, y + 160, 0.9), (x + 25, y + 160, 0.9)
    k[13], k[14] = (x + 75, y + 245, 0.9), (x + 25, y + 245, 0.9)
    k[15], k[16] = (x + 75, y + 325, 0.9), (x + 25, y + 325, 0.9)
    return img, box, k


def test_color_hist_separates_colors():
    red = color_hist(np.full((40, 40, 3), BGR["red"], np.uint8))
    red2 = color_hist(np.full((40, 40, 3), (30, 45, 185), np.uint8))
    blue = color_hist(np.full((40, 40, 3), BGR["blue"], np.uint8))
    black = color_hist(np.full((40, 40, 3), BGR["black"], np.uint8))
    white = color_hist(np.full((40, 40, 3), BGR["white"], np.uint8))
    assert abs(red.sum() - 1) < 1e-5
    assert color_similarity(red, red2) > 0.8
    assert color_similarity(red, blue) < 0.2
    assert color_similarity(black, white) < 0.2
    assert color_hist(np.zeros((2, 2, 3), np.uint8)) is None  # juda kichik


def test_body_regions_and_view():
    img, box, k = person_img()
    upper, lower, upper_reid, full = body_regions(box, k, img.shape)
    assert full
    ux1, uy1, ux2, uy2 = upper
    assert (img[uy1:uy2, ux1:ux2] == BGR["red"]).all()
    lx1, ly1, lx2, ly2 = lower
    assert (img[ly1:ly2, lx1:lx2] == BGR["blue"]).all()
    assert upper_reid[3] < box[3]
    assert body_view(k) == "old"
    kb = k.copy()
    kb[[5, 6]] = kb[[6, 5]]
    assert body_view(kb) == "orqa"
    # o'tirgan odam (to'piq songa yaqin): butun tana emas
    ks = k.copy()
    ks[15, 1] = ks[16, 1] = k[11, 1] + 40
    assert not body_regions(box, ks, img.shape)[3]
    # nuqtalarsiz ham ustki qism bor
    assert body_regions(box, None, img.shape)[0] is not None


def test_occlusion():
    b = np.array([0, 0, 100, 100], np.float32)
    assert occlusion(b, np.zeros((0, 4), np.float32)) == 0
    assert abs(occlusion(b, np.array([[50, 0, 200, 100]], np.float32)) - 0.5) < 1e-6


def vec(seed, dim=64, base=None, noise=0.0):
    r = np.random.default_rng(seed)
    v = r.normal(size=dim) if base is None else base + noise * r.normal(size=dim)
    return (v / np.linalg.norm(v)).astype(np.float32)


def obs(v_full, v_up, up="red", lo="blue", full=True, view="old", q=0.8):
    ch = lambda c: color_hist(np.full((20, 20, 3), BGR[c], np.uint8))  # noqa: E731
    return AppearanceObs(v_full, v_up, ch(up), ch(lo) if lo else None, full, view, q)


def test_compare_upper_only_ignores_lower():
    a, b = vec(1), vec(2)
    x = obs(a, b, "red", "blue")
    y = obs(vec(3), b, "red", "white")  # boshqa shim, ustki bir xil
    full = compare(x, y, upper_only=False)
    upper = compare(x, y, upper_only=True)
    assert upper.total > full.total
    assert upper.total > 0.95
    assert upper_only_for("general", "cashier") and not upper_only_for("general", "general")


def test_profile_dedup_and_cap():
    cfg = AppearanceSettings(max_samples=3)
    p = Profile()
    base = vec(10)
    assert p.add(obs(base, base, q=0.6), cfg)
    assert not p.add(obs(base, base, q=0.5), cfg)  # takror, past sifat
    assert p.add(obs(base, base, q=0.9), cfg) and len(p) == 1  # takror, almashtirildi
    assert p.samples[0].quality == 0.9
    assert not p.add(obs(vec(11), vec(11), q=0.2), cfg)  # sifat past
    for i, view in enumerate(["orqa", "yon", "old"]):
        p.add(obs(vec(20 + i), vec(20 + i), view=view, q=0.5 + i * 0.1), cfg)
    assert len(p) == 3


def test_rank_threshold_and_margin():
    cfg = AppearanceSettings()
    a, b = vec(1), vec(2)
    q = Profile()
    for s in range(3):
        q.add(obs(vec(100 + s, base=a, noise=0.05), vec(200 + s, base=b, noise=0.05)), cfg)
    same = Profile(samples=[obs(a, b)])
    other = Profile(samples=[obs(vec(5), vec(6), "white", "black")])
    d = rank(q, {"same": (same, False), "other": (other, False)}, cfg)
    assert d.accepted and d.key == "same" and d.score > 0.9
    # ikki bir xil nomzod: farq yo'q, qaror qilinmaydi
    d2 = rank(q, {"a": (same, False), "b": (Profile(samples=[obs(a, b)]), False)}, cfg)
    assert not d2.accepted
    # namuna kam
    d3 = rank(Profile(samples=[obs(a, b)]), {"same": (same, False)}, cfg)
    assert not d3.accepted


def test_feature_center():
    c = FeatureCenter(4, warmup=3)
    base = np.array([1, 1, 0, 0], np.float32)
    v = np.stack([base + [0, 0, 0.1, 0], base + [0, 0, 0, 0.1], base + [0, 0, -0.1, 0]])
    assert (c.apply(v) == v).all()  # yetarli namuna yo'q
    for _ in range(4):
        c.update(v)
    out = c.apply(v)
    assert float(out[0] @ out[2]) < -0.5  # farq kattalashdi (markazlashsiz 0.99)
    c2 = FeatureCenter(4)
    c2.load(c.state())
    assert np.allclose(c2.mean, c.mean)


class ColorReid:
    """Soxta re-ID: kesmaning o'rtacha rangidan vektor (rang = shaxs)."""

    name = "fake-reid"
    dim = 8

    def __call__(self, crops):
        out = []
        for c in crops:
            m = c.reshape(-1, 3).mean(0) / 255.0
            v = np.r_[m, 1 - m, 0.1, 0.1].astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.array(out, np.float32).reshape(-1, self.dim)


def trk(tid, box, det_index=0, person=None, first_ts=0.0):
    data = {"person": person} if person else {}
    return SimpleNamespace(id=tid, box=box, det_index=det_index, first_ts=first_ts, data=data)


def run_stage(stage, items_fn, t0=0.0, n=8, dt=0.6):
    for i in range(n):
        stage.process(items_fn(), t0 + i * dt)


def test_stage_labels_cashier_track_from_general_face():
    stage = AppearanceStage(AppearanceExtractor(ColorReid()))
    g_img, g_box, g_k = person_img("red", "blue")
    c_img, c_box, c_k = person_img("red", "black", x=100)  # kassada shim ko'rinmaydi/boshqa
    o_img, o_box, o_k = person_img("white", "blue", x=400)
    staff = {"person_id": 7, "name": "Ali", "role": "staff", "method": "YUZ", "conf": 0.8}
    tg = trk(1, g_box, person=staff)
    to = trk(2, o_box)
    tc = trk(1, c_box)
    g_both = np.zeros((480, 640, 3), np.uint8)
    g_both[:] = g_img
    g_both[:, 380:] = o_img[:, 380:]
    dets = np.stack([g_box, o_box])

    def items():
        tg.det_index, to.det_index = 0, 1
        return [
            ("cam-general", g_both, [tg, to], np.stack([g_k, o_k]), dets),
            ("cam-k1-cashier", c_img, [tc], c_k[None], c_box[None]),
        ]

    run_stage(stage, items)
    assert tc.data["person"]["person_id"] == 7
    assert tc.data["person"]["method"] == "KIYIM"
    assert tc.data["app_link"]["camera_id"] == "cam-general"
    assert tc.data["app"]["upper"].startswith("#")
    # yuz bo'yicha tanilgan trek KIYIM bilan qayta yozilmaydi
    assert tg.data["person"]["method"] == "YUZ"
    assert stage.stats["labels"] >= 1


def test_stage_no_label_for_different_clothes_and_same_camera_concurrent():
    stage = AppearanceStage(AppearanceExtractor(ColorReid()))
    g_img, g_box, g_k = person_img("red", "blue")
    c_img, c_box, c_k = person_img("white", "black", x=100)
    staff = {"person_id": 7, "name": "Ali", "role": "staff", "method": "YUZ", "conf": 0.8}
    tg, tc = trk(1, g_box, person=staff), trk(1, c_box)

    def items():
        return [
            ("cam-general", g_img, [tg], g_k[None], g_box[None]),
            ("cam-k1-cashier", c_img, [tc], c_k[None], c_box[None]),
        ]

    run_stage(stage, items)
    assert "person" not in tc.data
    # bir kamerada bir vaqtda ikki trek nomzod bo'lmaydi
    assert ("cam-general", 1) in stage.tracks
    stage.ended("cam-general", 1, 100.0)
    stage.ended("cam-general", 99, 100.0 + stage.cfg.memory_s + 1)  # eski profillar tozalanadi
    assert ("cam-general", 1) not in stage.tracks


def test_stage_label_follows_source():
    stage = AppearanceStage(AppearanceExtractor(ColorReid()))
    g_img, g_box, g_k = person_img("red", "blue")
    c_img, c_box, c_k = person_img("red", "black", x=100)
    staff = {"person_id": 7, "name": "Ali", "role": "staff", "method": "YUZ", "conf": 0.8}
    tg, tc, busy = trk(1, g_box, person=staff), trk(1, c_box), trk(2, c_box + 300)
    cashier = [tc]

    def items():
        return [
            ("cam-general", g_img, [tg], g_k[None], g_box[None]),
            ("cam-k1-cashier", c_img, cashier, c_k[None], c_box[None]),
        ]

    run_stage(stage, items)
    assert tc.data["person"]["method"] == "KIYIM"
    # shu kamerada o'sha shaxs yuz bo'yicha boshqa trekda: kiyim belgisi o'chadi
    busy.data["person"], busy.det_index = dict(staff), -1
    cashier.append(busy)
    run_stage(stage, items, t0=10, n=2)
    assert "person" not in tc.data
    cashier.remove(busy)
    run_stage(stage, items, t0=20, n=3)
    assert tc.data["person"]["method"] == "KIYIM"
    del tg.data["person"]  # manbaning yuz qarori bekor qilindi
    run_stage(stage, items, t0=30, n=2)
    assert "person" not in tc.data


def test_stage_no_name_from_ended_track():
    """s420: chiqib ketgan odamning (tugagan) trekiga kiyimi o'xshash yangi trek ulansa ham
    uning ismi yangi odamga o'tmaydi."""
    stage = AppearanceStage(AppearanceExtractor(ColorReid()))
    g_img, g_box, g_k = person_img("red", "blue")
    c_img, c_box, c_k = person_img("red", "black", x=100)
    guest = {"person_id": 4, "name": "Mehmon #4", "role": "mehmon", "method": "YUZ", "conf": 0.8}
    tg, tc = trk(1, g_box, person=guest), trk(1, c_box)
    run_stage(stage, lambda: [("cam-general", g_img, [tg], g_k[None], g_box[None])])
    stage.ended("cam-general", 1, 5.0)
    run_stage(stage, lambda: [("cam-k1-cashier", c_img, [tc], c_k[None], c_box[None])], t0=6)
    assert tc.data["app_link"]["camera_id"] == "cam-general"  # kiyim mosligi qoladi
    assert "person" not in tc.data


def test_stage_skips_occluded_samples():
    stage = AppearanceStage(AppearanceExtractor(ColorReid()))
    img, box, k = person_img()
    other = box.copy()
    other[0] += 30  # deyarli to'liq qoplaydi
    t = trk(1, box)
    run_stage(stage, lambda: [("cam-general", img, [t], k[None], np.stack([box, other]))], n=4)
    assert stage.stats["samples"] == 4
    assert len(stage.profile("cam-general", 1)) == 0


def test_infer_role():
    assert infer_role("cam-k1-customer") == "customer"
    assert infer_role("cam-k1-cashier") == "cashier"
    assert infer_role("cam-general") == "general"


# --- xodim kiyimi xotirasi ---------------------------------------------------------


def _prof(base, up, seeds, views=("old", "yon", "orqa")):
    p = Profile()
    for s, v in zip(seeds, views, strict=False):
        p.samples.append(obs(None, vec(s, base=base, noise=0.15), up=up, lo=None, full=False,
                             view=v))  # fmt: skip
    return p


def test_staffwear_matches_staff_by_clothes_with_margin():
    from app.logic.staffwear import StaffWear

    cfg = AppearanceSettings()
    a, b = vec(1), vec(2)
    w = StaffWear()
    w.remember(3, _prof(a, "red", [10, 11, 12]), cfg, 1000.0, "Kassa 1", "kassir")
    pid, sc, _ = w.match(_prof(a, "red", [20, 21, 22]), cfg)
    assert pid == 3 and sc >= cfg.threshold
    assert w.match(_prof(b, "white", [30, 31, 32]), cfg)[0] is None  # boshqa kiyim
    # ikkinchi xodim xuddi shunday kiyimda: farq yetmaydi, belgi qo'yilmaydi
    w.remember(23, _prof(a, "red", [40, 41, 42]), cfg, 1000.0, "Xodim 1", "kassa_xodimi")
    assert w.match(_prof(a, "red", [20, 21, 22]), cfg)[0] is None
    # kam namuna: qaror yo'q
    assert w.match(_prof(a, "red", [50], views=("old",)), cfg)[0] is None


def test_staffwear_persists_and_expires():
    from app.logic.staffwear import StaffWear

    cfg = AppearanceSettings()
    a = vec(1)
    w = StaffWear()
    w.remember(3, _prof(a, "red", [10, 11, 12]), cfg, 1000.0, "Kassa 1", "kassir")
    w.remember(3, _prof(a, "red", [13]), cfg, 1010.0)  # 30 s ichida takror: e'tiborsiz
    w2 = StaffWear()
    w2.loads(w.dumps())
    assert w2.people[3].name == "Kassa 1" and len(w2.people[3].profile) == 3
    assert w2.match(_prof(a, "red", [20, 21, 22]), cfg)[0] == 3
    w2.expire(1000.0 + 49 * 3600)
    assert not w2.people and w2.dirty
