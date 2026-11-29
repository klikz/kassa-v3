import io

import numpy as np
import pytest

from app.logic.faces import FaceIdentifier, FaceSettings, Gallery, Sample, normalize
from app.vision.face import FaceObs, face_geometry, pose_label, quality_score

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


def test_match_threshold_margin_and_per_person_threshold():
    a, b = rand_vec(), rand_vec()
    g = gallery({1: ("Ali", [a, near(a, 0.7)], None), 2: ("Vali", [b], 0.8)})
    cfg = FaceSettings(threshold=0.4, margin=0.05)
    m = g.match(near(a, 0.6), cfg)
    assert m.person_id == 1 and m.accepted
    assert not g.match(near(b, 0.6), cfg).accepted  # Vali uchun shaxsiy chegara 0.8
    assert not g.match(rand_vec(), cfg).accepted


def test_margin_rejects_lookalikes():
    a = rand_vec()
    twin = near(a, 0.9)
    g = gallery({1: ("A", [a], None), 2: ("B", [twin], None)})
    probe = normalize(a + twin)
    m = g.match(probe, FaceSettings(threshold=0.4, margin=0.05))
    assert m.similarity > 0.9 and not m.accepted


def S(v, q=0.8, t=0.0):
    return Sample(v, q, "old", t)


def test_identifier_needs_several_samples_then_matches():
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a], None)}), FaceSettings(samples_to_decide=3))
    assert ident.observe("t", S(near(a, 0.6))) == []
    assert ident.observe("t", S(near(a, 0.6), q=0.1)) == []  # sifatsiz hisobga olinmaydi
    assert ident.observe("t", S(near(a, 0.6))) == []
    d = ident.observe("t", S(near(a, 0.6)))
    assert d[0].kind == "match" and d[0].person_id == 1
    assert ident.state("t").person_id == 1


def test_unknown_opens_new_person_only_when_clear():
    a = rand_vec()
    ident = FaceIdentifier(gallery({1: ("Ali", [a], None)}), FaceSettings(samples_to_decide=3))
    stranger = rand_vec()
    out = []
    for _ in range(3):
        out += ident.observe("s", S(near(stranger, 0.8), q=0.7))
    assert [x.kind for x in out] == ["new"] and len(out[0].samples) == 3
    # oraliq zona: Ali ga 0.35 o'xshash (chegara 0.40, gap 0.08) -> kutiladi
    ident2 = FaceIdentifier(ident.gallery, FaceSettings(samples_to_decide=3))
    amb = near(a, 0.36)
    out = []
    for _ in range(5):
        out += ident2.observe("u", S(amb, q=0.7))
    assert out == []


def test_auto_add_only_novel_confident_samples():
    a = rand_vec()
    g = gallery({1: ("Ali", [a], None)})
    ident = FaceIdentifier(g, FaceSettings(samples_to_decide=1))
    d = ident.observe("t", S(near(a, 0.99), q=0.9))
    assert [x.kind for x in d] == ["match"]  # juda o'xshash: takror, qo'shilmaydi
    d = ident.observe("t", S(near(a, 0.62), q=0.9))
    assert [x.kind for x in d] == ["add_sample"]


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
