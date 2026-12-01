import io

import numpy as np
import pytest

from app.logic.faces import FaceIdentifier, FaceSettings, Gallery, Sample, grade, normalize
from app.vision.face import (
    TEMPLATE,
    FaceObs,
    alignment_residual,
    face_geometry,
    pose_label,
    quality_score,
)

rng = np.random.default_rng(0)


def rand_vec():
    return normalize(rng.normal(size=128))


def near(v, sim):
    """v ga kosinus o'xshashligi ~sim bo'lgan vektor."""
    r = normalize(rng.normal(size=128))
    r = normalize(r - (r @ v) * v)
    return normalize(sim * v + np.sqrt(1 - sim**2) * r)


def gallery(people):
    g = Gallery()
    rows, persons, fid = [], {}, 1
    for pid, (name, vecs, thr) in people.items():
        persons[pid] = (name, "kassir", thr)
        for v in vecs:
            rows.append((fid, pid, v))
            fid += 1
    g.set(rows, persons)
    return g


def test_face_grade_rejects_junk_and_guards_gallery():
    cfg = FaceSettings()
    assert grade(cfg, 12.0, 11.0) == (False, False)  # ensa, quloq
    assert grade(cfg, 16.0, 11.0) == (True, False)  # solishtiriladi, bazaga kirmaydi
    assert grade(cfg, 21.0, 11.0) == (True, True)
    assert grade(cfg, 21.0, 11.0, residual=14.0) == (True, False)  # yon yuz
    assert grade(cfg, None, 7.0) == (False, False)  # AuraFace yo'q: SFace uzunligi
    assert grade(cfg, None, 9.5) == (True, True)
    row = np.zeros(15, np.float32)
    row[4:14] = (TEMPLATE * 2 + 10).ravel()
    assert alignment_residual(row) < 0.1
    row[8] += 40  # burun chetga: yon yuz
    assert alignment_residual(row) > 5


def S(v, t=0.0, q=0.8, gallery_ok=True, profile=False, add_ok=False):
    return Sample(v, q, "yon" if profile else "old", t, gallery_ok=gallery_ok and not profile,
                  profile=profile, add_ok=add_ok)  # fmt: skip


def feed(ident, vecs, key="t", t0=0.0, dt=1.0, exclude=frozenset(), **kw):
    out = []
    for i, v in enumerate(vecs):
        out += ident.observe(key, S(v, t0 + i * dt, **kw), exclude)
    return out


def kinds(ds):
    return [d.kind for d in ds]


def test_vote_threshold_per_person_and_few_vectors():
    a, b = rand_vec(), rand_vec()
    g = gallery(
        {1: ("Ali", [a] * 3, None), 2: ("Vali", [b] * 3, 0.7), 3: ("Gani", [rand_vec()], None)}
    )
    ident = FaceIdentifier(g, FaceSettings())
    assert ident.need(1) == pytest.approx(0.46)
    assert ident.need(2) == pytest.approx(0.7)  # shaxsga xos chegara
    assert ident.need(3) == pytest.approx(0.49)  # 3 tadan kam vektor: qattiqroq
    assert ident.need(1, profile=True) == pytest.approx(0.50)
    assert ident.score(S(near(a, 0.55))).vote == 1
    assert ident.score(S(near(b, 0.6))).vote is None


def test_needs_several_votes_and_skips_poor_frames():
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a] * 3, None)}), FaceSettings())
    assert ident.observe("t", S(near(a, 0.6), 0)) == []
    assert ident.observe("t", S(near(a, 0.6), 1, q=0.1)) == []  # sifatsiz hisobga olinmaydi
    assert ident.observe("t", S(near(a, 0.6), 2)) == []
    (d,) = ident.observe("t", S(near(a, 0.6), 3))
    assert d.kind == "match" and d.person_id == 1 and ident.state("t").person_id == 1


def test_lookalike_below_vote_is_never_accepted_and_becomes_guest():
    """s426: begona odamning kadrlari bir shaxsga 0.36-0.43 o'xshash edi; eski tizim yuzlar
    o'rtacha vektorini solishtirib (0.42) uni o'sha shaxs deb qo'ygan."""
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Abdulbosit", [a] * 3, None)}), FaceSettings())
    face = near(a, 0.38)
    frames = [near(face, 0.97) for _ in range(8)]
    out = feed(ident, frames)
    assert "match" not in kinds(out) and kinds(out) == ["new"]
    assert len(out[0].samples) == 3


def test_grey_zone_waits():
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a] * 3, None)}), FaceSettings())
    face = near(a, 0.43)  # ovozga yetmaydi, begona deyishga ham erta
    assert feed(ident, [near(face, 0.99) for _ in range(10)]) == []
    assert ident.state("t").person_id is None


def test_margin_rejects_lookalikes():
    a = rand_vec()
    twin = near(a, 0.9)
    ident = FaceIdentifier(gallery({1: ("A", [a] * 3, None), 2: ("B", [twin] * 3, None)}),
                           FaceSettings())  # fmt: skip
    f = ident.score(S(normalize(a + twin)))
    assert f.best > 0.9 and f.vote is None
    assert feed(ident, [normalize(a + twin)] * 6) == []  # na tanish, na yangi mehmon


def test_new_guest_needs_gallery_grade_frontal_frames():
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a] * 3, None)}), FaceSettings())
    stranger = rand_vec()
    assert feed(ident, [near(stranger, 0.9)] * 8, key="w", gallery_ok=False) == []
    assert feed(ident, [near(stranger, 0.9)] * 8, key="p", profile=True) == []  # yon yuz
    assert kinds(feed(ident, [near(stranger, 0.9)] * 5, key="k")) == ["new"]
    # so'ralgan mehmon ochilguncha qayta so'ralmaydi
    assert feed(ident, [near(stranger, 0.9)] * 3, key="k", t0=5) == []


def test_empty_gallery_opens_first_guest():
    ident = FaceIdentifier(Gallery(), FaceSettings())
    assert kinds(feed(ident, [rand_vec()] * 5)) == ["new"]


def test_track_swap_revokes_and_decides_from_fresh_frames_only():
    a, b = rand_vec(), rand_vec()
    g = gallery({1: ("Ali", [a] * 3, None), 2: ("Vali", [b] * 3, None)})
    ident = FaceIdentifier(g, FaceSettings())
    assert kinds(feed(ident, [near(a, 0.7)] * 3)) == ["match"]
    # trek boshqa odamga o'tdi: ikkita qarshi kadr yetmaydi, uchinchisi bekor qiladi
    out = feed(ident, [near(b, 0.7)] * 2, t0=10)
    assert out == [] and ident.state("t").person_id == 1
    out = feed(ident, [near(b, 0.7)], t0=12)
    assert kinds(out) == ["revoke"] and out[0].person_id == 1
    assert all(f.top == 2 for f in ident.state("t").frames)  # Ali kadrlari tozalandi
    out = feed(ident, [near(b, 0.7)], t0=13)
    assert kinds(out) == ["match"] and out[0].person_id == 2


def test_unknown_face_on_known_track_revokes():
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a] * 3, None)}), FaceSettings())
    feed(ident, [near(a, 0.7)] * 3)
    other = rand_vec()
    out = feed(ident, [near(other, 0.95)] * 3, t0=10)
    assert kinds(out) == ["revoke"] and ident.state("t").person_id is None
    out = feed(ident, [near(other, 0.95)] * 3, t0=13)
    assert kinds(out) == ["new"]  # bekor qilingandan keyingi kadrlar yangi mehmonga yetadi


def test_neutral_frames_keep_decision():
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a] * 3, None)}), FaceSettings())
    feed(ident, [near(a, 0.7)] * 3)
    assert feed(ident, [near(a, 0.38)] * 6, t0=10) == []  # xira, burilgan: qaror qoladi
    assert ident.state("t").person_id == 1
    assert feed(ident, [near(a, 0.42)], t0=20) == []  # chegara - slack: tasdiq
    assert ident.state("t").confirmed_ts == 20


def test_poor_frames_of_known_face_do_not_revoke():
    """Kassir pastga qaraydi: xira kadrlarda bali past, lekin boshqa odam emas."""
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a] * 3, None)}), FaceSettings())
    feed(ident, [near(a, 0.7)] * 3)
    assert feed(ident, [rand_vec() for _ in range(6)], t0=10, gallery_ok=False) == []
    assert ident.state("t").person_id == 1
    assert kinds(feed(ident, [rand_vec() for _ in range(3)], t0=20)) == ["revoke"]


def test_auto_add_only_from_stable_track_rate_limited():
    a = rand_vec()
    g = gallery({1: ("Ali", [a] * 3, None)})
    ident = FaceIdentifier(g, FaceSettings(add_after=5, add_every_s=20, add_per_track=2))
    good = [near(a, 0.68) for _ in range(30)]
    out = feed(ident, good[:4])  # 3 ovoz bilan tanildi, yana 1 tasdiq
    assert "add_sample" not in kinds(out)
    out = feed(ident, good[4:6], t0=4)
    assert kinds(out) == ["add_sample"]
    assert "add_sample" not in kinds(feed(ident, good[6:10], t0=6))  # 20 s o'tmagan
    assert kinds(feed(ident, [good[10]], t0=40)) == ["add_sample"]
    assert "add_sample" not in kinds(feed(ident, [good[11]], t0=80))  # trekdan 2 tadan ko'p emas
    # juda o'xshash (takror) va galereyaga yaroqsiz kadr qo'shilmaydi
    ident2 = FaceIdentifier(g, FaceSettings(add_after=1, add_every_s=0))
    assert "add_sample" not in kinds(feed(ident2, [near(a, 0.99)] * 6, key="d"))
    assert "add_sample" not in kinds(feed(ident2, good[:6], key="w", gallery_ok=False))


def test_person_held_elsewhere_gets_no_vote_and_blocks_new_guest():
    """Bir odam bir vaqtda bir kamerada ikki trekda emas; lekin o'sha odamning ikkinchi ramkasi
    yangi mehmon bo'lib ochilmasin."""
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a] * 3, None)}), FaceSettings())
    v = near(a, 0.7)
    out = [d for i in range(6) for d in ident.observe("y", S(v, i), frozenset({1}))]
    assert out == []
    assert kinds(feed(ident, [v] * 3, key="x")) == ["match"]
    assert set(ident.held(3.0)) == {1} and ident.held(100.0) == {}


def test_profile_faces_need_stricter_vote():
    a, b = rand_vec(), rand_vec()
    g = gallery({1: ("Kassir", [a] * 3, None), 2: ("B", [b] * 3, None)})
    ident = FaceIdentifier(g, FaceSettings())
    assert ident.score(S(near(a, 0.48))).vote == 1
    assert ident.score(S(near(a, 0.48), profile=True)).vote is None
    assert kinds(feed(ident, [near(a, 0.62)] * 3, key="p", profile=True)) == ["match"]


def test_profile_sample_added_only_when_allowed():
    a = rand_vec()
    g = gallery({1: ("Kassir", [a] * 3, None)})
    ident = FaceIdentifier(g, FaceSettings(add_after=3, add_every_s=0))
    v = [near(a, 0.7) for _ in range(10)]
    assert "add_sample" not in kinds(feed(ident, v[:6], profile=True, add_ok=False))
    assert "add_sample" in kinds(feed(ident, v[6:8], key="t", t0=6, profile=True, add_ok=True))


def test_sface_only_mode_shifts_thresholds():
    cfg = FaceSettings()
    s = cfg.for_mode(False)
    assert s.vote == pytest.approx(cfg.vote + cfg.sface_shift)
    assert s.unknown == pytest.approx(cfg.unknown + cfg.sface_shift)
    assert cfg.for_mode(True) is cfg


def test_gallery_remove_and_count():
    a = rand_vec()
    g = gallery({1: ("Ali", [a, a, a], None)})
    assert g.count(1) == 3
    g.remove([1, 2])
    assert g.count(1) == 1 and list(g.face_ids) == [3]


def test_stage_keeps_no_face_state_between_tracks():
    """s420: chiqib ketayotgan odam o'rnida paydo bo'lgan yangi trek uning ismini olmasin."""
    from types import SimpleNamespace

    from app.vision.facestage import FaceStage

    a = rand_vec()

    class Eng:
        vec = a

        def from_track(self, frame, box, kps):
            return fake_obs(near(self.vec, 0.9), q=0.8)

    eng = Eng()
    st = FaceStage(eng, None)
    st.cfg.interval_known_s = st.cfg.interval_unknown_s = 0
    st.gallery.set([(i, 7, a) for i in range(3)], {7: ("Mehmon #4", "mehmon", None)})
    frame = np.zeros((10, 10, 3), np.uint8)
    old = SimpleNamespace(id=1, det_index=0, box=np.array([100, 100, 200, 300.0]), data={})
    for i in range(4):
        st.process("c", frame, [old], None, float(i))
    assert old.data["person"]["person_id"] == 7
    st.forget("c", 1)
    eng.vec = rand_vec()  # boshqa odam o'sha joyda
    new = SimpleNamespace(id=2, det_index=0, box=np.array([105, 98, 205, 305.0]), data={})
    st.process("c", frame, [new], None, 5.0)
    assert "person" not in new.data and st.identifier.state(("c", 2)).person_id is None


def test_one_person_per_camera():
    from types import SimpleNamespace

    from app.logic.identity import resolve

    def trk(box, method, conf, fresh=True):
        p = {"person_id": 3, "method": method, "conf": conf, "fresh": fresh}
        return SimpleNamespace(box=np.array(box, np.float32), det_index=0, data={"person": p})

    real = trk([0, 0, 100, 200], "YUZ", 0.77)
    fake = trk([300, 0, 400, 200], "YUZ", 0.55)
    cloth = trk([600, 0, 700, 200], "KIYIM", 0.99)
    twin = trk([5, 0, 105, 200], "KIYIM", 0.9)  # o'sha odamning ikkinchi ramkasi
    assert resolve([cloth, fake, real, twin]) == [fake, cloth]
    assert "person" in real.data and "person" in twin.data
    stale = trk([0, 0, 100, 200], "YUZ", 0.9, fresh=False)
    new = trk([300, 0, 400, 200], "YUZ", 0.6)
    assert resolve([stale, new]) == [stale]


def test_nose_check_and_pose_filter():
    from app.vision.face import face_matches_nose, frontal_enough

    row = np.zeros(15, np.float32)
    row[2], row[8], row[9] = 100, 50, 60
    assert face_matches_nose(row, np.array([60, 70]))
    assert not face_matches_nose(row, np.array([150, 60]))
    assert frontal_enough(0.3, 0.6) and not frontal_enough(0.6, 0.5)
    assert not frontal_enough(0.0, 0.95)


def test_face_geometry_pose_and_quality():
    #           x  y   w   h  re_x re_y le_x le_y nose  mouth_r  mouth_l  score
    front = np.array([0, 0, 100, 120, 30, 40, 70, 40, 50, 65, 35, 90, 65, 90, 0.9], np.float32)
    yaw, pitch, eye_d, ok = face_geometry(front)
    assert ok and abs(yaw) < 0.01 and eye_d == 40 and pose_label(yaw, pitch) == "old"
    turned = front.copy()
    turned[8] = 72
    assert pose_label(*face_geometry(turned)[:2]) == "o'ng"
    flipped = front.copy()
    flipped[[4, 6]] = flipped[[6, 4]]  # ko'zlar teskari (orqadan ko'rinish)
    assert not face_geometry(flipped)[3]
    assert quality_score(0.9, 100, 200, 0.0, True) == pytest.approx(1.0)
    assert quality_score(0.9, 20, 200, 0.0, True) == 0.0
    assert quality_score(0.9, 100, 200, 0.0, True, kp_visible=0.0) == 0.0
    assert quality_score(0.9, 100, 200, 0.6, True) < 0.5


def fake_obs(v, q=0.8, pose="old"):
    return FaceObs(v, q, pose, 0.0, 0.5, 80, 0.9, 150, np.zeros((112, 112, 3), np.uint8))


@pytest.fixture
def jpeg():
    import cv2

    ok, buf = cv2.imencode(".jpg", np.full((200, 200, 3), 128, np.uint8))
    return io.BytesIO(buf.tobytes())


def test_face_obs_profile_tier():
    """Burchak filtridan o'tmagan yuz "yon" guruhiga tushadi va o'z sifat bahosini oladi."""
    from app.vision.face import PROFILE_POSE, quality_score

    assert quality_score(0.9, 60, 120, 1.3, False) == 0.0  # oddiy baho: yon yuz nol
    assert quality_score(0.9, 60, 120, 0.0, True) > 0.45  # yon yuz bahosi
    assert PROFILE_POSE == "yon"


def test_prune_keeps_working_pose_groups():
    from types import SimpleNamespace

    from app.storage.faces import prune_auto_faces

    rows = [SimpleNamespace(id=i, pose="old", camera_id="c", quality=0.9 - i * 0.001,
                            image_path=None) for i in range(10)]  # fmt: skip
    rows += [SimpleNamespace(id=100 + i, pose="yon", camera_id="c", quality=0.5,
                             image_path=None) for i in range(3)]  # fmt: skip
    deleted = []
    db = SimpleNamespace(scalars=lambda _q: SimpleNamespace(all=lambda: list(rows)),
                         delete=deleted.append)  # fmt: skip
    removed = prune_auto_faces(db, 1, keep=8)
    # eski usulda past sifatli 3 ta yon yuz birinchi o'chardi; endi eng katta guruhdan
    assert len(removed) == 5 and all(r < 100 for r in removed)
    assert removed == [9, 8, 7, 6, 5]
