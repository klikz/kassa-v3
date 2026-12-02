"""Xodim kuzatuvi: yuzdan keyin tana bo'yicha ushlab turish, qayta topish, boshqa kamera."""

import numpy as np
import pytest

from app.logic.appearance import AppearanceObs, AppearanceSettings, Profile
from app.logic.stafftrack import StaffSettings, StaffTracker, View
from app.logic.staffwear import StaffWear
from app.vision.reid import color_hist

ACFG = AppearanceSettings()
BGR = {"brown": (40, 60, 110), "blue": (200, 60, 30), "white": (235, 235, 235)}
CASHIER = {"person_id": 3, "name": "Kassir 1", "role": "kassir", "method": "YUZ", "conf": 0.6}


def unit(seed, base=None, noise=0.1):
    r = np.random.default_rng(seed)
    v = r.normal(size=64) if base is None else base + noise * r.normal(size=64)
    return (v / np.linalg.norm(v)).astype(np.float32)


SWEATER, SHIRT = unit(1), unit(2)


def clothes(base, color, seeds, t0=0.0):
    p = Profile()
    hist = color_hist(np.full((20, 20, 3), BGR[color], np.uint8))
    for i, s in enumerate(seeds):
        p.samples.append(AppearanceObs(None, unit(s, base, 0.15), hist, None, False,
                                       ("old", "yon", "orqa")[i % 3], 0.8, ts=t0 + i))  # fmt: skip
    p.roles = {"cashier"}
    return p


def cashier_clothes(seed=10, t0=0.0):
    return clothes(SWEATER, "brown", [seed, seed + 1, seed + 2], t0)


def other_clothes(seed=50, t0=0.0):
    return clothes(SHIRT, "blue", [seed, seed + 1, seed + 2], t0)


def view(tid, x=0.5, cam="cam-k1-cashier", person=None, prof=None, visible=True, **kw):
    return View(cam, tid, np.array([x, 0.4]), visible, person, profile=prof, **kw)


def tracker(**kw):
    return StaffTracker(StaffWear(), StaffSettings(**kw))


def test_face_locks_staff_and_lock_survives_face_loss():
    st = tracker()
    v = view(1, person=CASHIER, prof=cashier_clothes())
    locks = st.step([v], 0.0, ACFG)
    assert locks[v.key].person_id == 3 and locks[v.key].how == "yuz"
    # yuz yorlig'i tushib qoldi (masalan, boshqa usulda): qulf trekda qoladi
    v2 = view(1, prof=cashier_clothes(t0=5))
    assert st.step([v2], 5.0, ACFG)[v2.key].person_id == 3
    guest = {**CASHIER, "person_id": 9, "role": "mehmon"}
    assert view(1).key not in st.step([view(1, person=guest)], 6.0, ACFG)  # yuz ustun


def test_reacquire_after_track_break_by_place_and_clothes():
    st = tracker()
    st.step([view(1, person=CASHIER, prof=cashier_clothes())], 0.0, ACFG)
    st.forget("cam-k1-cashier", 1, 1.0, np.array([0.5, 0.4]))
    far = view(2, x=0.9, prof=cashier_clothes(20, t0=2))
    other = view(3, x=0.52, prof=other_clothes(t0=2))
    near = view(4, x=0.53, prof=cashier_clothes(30, t0=2))
    locks = st.step([far, other, near], 2.0, ACFG)
    assert set(locks) == {near.key} and locks[near.key].how == "qayta"
    lbl = st.label(locks[near.key])
    assert lbl["method"] == "TANA" and lbl["name"] == "Kassir 1"


def test_no_reacquire_after_timeout_or_without_samples():
    st = tracker(reacquire_s=10)
    st.step([view(1, person=CASHIER, prof=cashier_clothes())], 0.0, ACFG)
    st.forget("cam-k1-cashier", 1, 1.0, np.array([0.5, 0.4]))
    assert st.step([view(2, prof=None)], 2.0, ACFG) == {}  # namuna yo'q: kutadi
    assert st.step([view(3, prof=cashier_clothes(t0=20))], 20.0, ACFG) == {}


def test_lock_moves_from_invisible_old_track():
    """Tracker o'sha odamga yangi ID berdi, eskisi hali bashorat qilinmoqda: qulf ko'chadi."""
    st = tracker()
    st.step([view(1, person=CASHIER, prof=cashier_clothes())], 0.0, ACFG)
    st.step([view(1, prof=cashier_clothes())], 0.5, ACFG)
    old = view(1, visible=False)
    new = view(2, x=0.51, prof=cashier_clothes(40, t0=2))
    locks = st.step([old, new], 0.9, ACFG)
    assert old.key in locks and new.key not in locks  # 0.5 s hali o'tmagan
    locks = st.step([old, new], 1.2, ACFG)
    assert new.key in locks and old.key not in locks and locks[new.key].how == "qayta"


def test_floor_propagates_to_other_camera():
    st = tracker()
    cashier_cam = view(1, person=CASHIER, prof=cashier_clothes(), gid=7)
    behind = view(5, cam="cam-k1-customer", prof=cashier_clothes(60), gid=7)
    stranger = view(6, cam="cam-k1-customer", x=0.2, prof=other_clothes(), gid=8)
    locks = st.step([cashier_cam, behind, stranger], 0.0, ACFG)
    assert locks[behind.key].how == "pol" and stranger.key not in locks
    assert behind.key in st.step([view(1, prof=cashier_clothes(), gid=7),
                                  view(5, cam="cam-k1-customer", prof=cashier_clothes(60), gid=7)],
                                 1.0, ACFG)  # fmt: skip


def test_floor_propagation_without_body_match_needs_stable_binding():
    st = tracker(bind_s=3)
    back = clothes(unit(3), "white", [70, 71, 72])  # orqadan: xotirada yo'q ko'rinish
    for t in (0.0, 1.0, 2.0):
        locks = st.step([view(1, person=CASHIER, prof=cashier_clothes(), gid=7),
                         view(5, cam="cam-k1-customer", prof=back, gid=7, crowded=True)],
                        t, ACFG)  # fmt: skip
        assert ("cam-k1-customer", 5) not in locks
    locks = st.step([view(1, person=CASHIER, prof=cashier_clothes(), gid=7),
                     view(5, cam="cam-k1-customer", prof=back, gid=7)], 4.0, ACFG)  # fmt: skip
    assert ("cam-k1-customer", 5) not in locks  # orqa ko'rinish 0.45 dan past: boshqa odam
    st2 = tracker(bind_s=3)
    for t in (0.0, 4.0):
        locks = st2.step([view(1, person=CASHIER, prof=cashier_clothes(), gid=7),
                          view(5, cam="cam-k1-customer", prof=None, gid=7)], t, ACFG)  # fmt: skip
    assert locks[("cam-k1-customer", 5)].how == "pol"


def test_swapped_track_is_dropped_by_clothes():
    st = tracker(bad_checks=3, check_every_s=1)
    st.step([view(1, person=CASHIER, prof=cashier_clothes())], 0.0, ACFG)
    st.step([view(1, prof=cashier_clothes())], 1.0, ACFG)
    assert ("cam-k1-cashier", 1) in st.locks
    mixed = cashier_clothes(t0=-5)
    for i, t in enumerate((2.0, 3.0, 4.0, 5.0)):  # birinchisida eski namuna hali aralash
        mixed.samples += other_clothes(80 + 3 * i, t0=t).samples[:1]
        st.step([view(1, prof=mixed)], t, ACFG)
    assert ("cam-k1-cashier", 1) not in st.locks


def test_face_elsewhere_on_same_camera_takes_the_lock():
    st = tracker()
    st.step([view(1, person=CASHIER, prof=cashier_clothes())], 0.0, ACFG)
    locks = st.step([view(1, prof=cashier_clothes()), view(2, x=0.1, person=CASHIER)], 1.0, ACFG)
    assert set(locks) == {("cam-k1-cashier", 2)}


def test_revoked_face_drops_lock():
    st = tracker()
    st.step([view(1, person=CASHIER, prof=cashier_clothes())], 0.0, ACFG)
    assert st.step([view(1, revoked=3)], 1.0, ACFG) == {}


def test_cold_start_from_clothes_memory_on_cashier_side():
    st = tracker(cold_dwell_s=2)
    st.wear.remember(3, cashier_clothes(), ACFG, 0.0, "Kassir 1", "kassir")
    v = lambda t: view(4, prof=cashier_clothes(90, t0=t), side="cashier")  # noqa: E731
    assert st.step([v(10.0)], 10.0, ACFG) == {}
    assert st.step([v(11.0)], 11.0, ACFG) == {}
    locks = st.step([v(12.5)], 12.5, ACFG)
    assert locks[("cam-k1-cashier", 4)].how == "kiyim"
    st2 = tracker(cold_dwell_s=2)
    st2.wear.remember(3, cashier_clothes(), ACFG, 0.0, "Kassir 1", "kassir")
    for t in (10.0, 13.0):  # mijoz tomonida: kiyim bo'yicha berilmaydi
        assert st2.step([view(4, prof=cashier_clothes(90), side="customer")], t, ACFG) == {}


def test_learns_back_view_only_when_face_confirms_on_same_floor_track():
    st = tracker()
    back = clothes(unit(3), "white", [70, 71, 72])
    st.step([view(1, person=CASHIER, prof=cashier_clothes(), gid=7),
             view(5, cam="cam-k1-customer", prof=None, gid=7)], 0.0, ACFG)  # fmt: skip
    st.step([view(1, person=CASHIER, prof=cashier_clothes(), gid=7),
             view(5, cam="cam-k1-customer", prof=back, gid=7)], 4.0, ACFG)  # fmt: skip
    mem = st.wear.people[3].profile
    assert any(s.upper_color is not None and np.allclose(s.upper_color, back.samples[0].upper_color)
               for s in mem.samples)  # fmt: skip


@pytest.mark.parametrize("crowded", [True])
def test_no_learning_when_crowded(crowded):
    st = tracker(bind_s=0)
    back = clothes(unit(3), "white", [70, 71, 72])
    st.step([view(1, person=CASHIER, prof=cashier_clothes(), gid=7),
             view(5, cam="cam-k1-customer", prof=back, gid=7, crowded=crowded)], 0.0,
            ACFG)  # fmt: skip
    mem = st.wear.people[3].profile
    assert not any(np.allclose(s.upper_color, back.samples[0].upper_color) for s in mem.samples)


def test_partial_batches_keep_floor_binding_and_propagation():
    """Paketda bir kamera bo'lmasa ham boshqa kameradagi qulf va bog'lanish vaqti saqlanadi."""
    st = tracker(bind_s=3)
    st.step([view(1, person=CASHIER, prof=cashier_clothes(), gid=7)], 0.0, ACFG)
    locks = {}
    for t in (0.3, 1.5, 2.5, 3.5):
        st.step([view(1, prof=cashier_clothes(), gid=7)], t - 0.1, ACFG)  # faqat kassir kamerasi
        locks = st.step([view(5, cam="cam-k1-customer", prof=None, gid=7)], t, ACFG)
    assert locks[("cam-k1-customer", 5)].how == "pol"


def test_reacquire_with_several_lost_entries():
    st = tracker()
    st.step([view(1, person=CASHIER, prof=cashier_clothes()),
             view(2, x=0.1, person={**CASHIER, "person_id": 41, "name": "Kassir 2"},
                  prof=other_clothes())], 0.0, ACFG)  # fmt: skip
    st.forget("cam-k1-cashier", 2, 0.5, np.array([0.1, 0.4]))
    st.forget("cam-k1-cashier", 1, 1.0, np.array([0.5, 0.4]))
    locks = st.step([view(4, x=0.52, prof=cashier_clothes(30, t0=2))], 2.0, ACFG)
    assert locks[("cam-k1-cashier", 4)].person_id == 3 and len(st.lost) == 1


def test_label_confirmed_only_when_other_camera_has_face_on_same_floor_track():
    st = tracker()
    cashier_cam = view(1, person=CASHIER, prof=cashier_clothes(), gid=7)
    behind = view(5, cam="cam-k1-customer", prof=cashier_clothes(60), gid=7)
    locks = st.step([cashier_cam, behind], 0.0, ACFG)
    assert st.label(locks[behind.key])["confirmed"] is True
    assert st.label(locks[cashier_cam.key])["confirmed"] is False  # o'z yuzi: kerak emas
    # yuz ko'rinmay qoldi: qulf bor, lekin boshqa kamera tasdig'i yo'q
    locks = st.step([view(1, prof=cashier_clothes(), gid=7),
                     view(5, cam="cam-k1-customer", prof=cashier_clothes(60), gid=7)],
                    5.0, ACFG)  # fmt: skip
    assert st.label(locks[("cam-k1-customer", 5)])["confirmed"] is False
