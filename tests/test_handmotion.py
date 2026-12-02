"""Qo'l harakatidan hukm: belgilar, o'qitish, 2-bosqichda saqlanishi."""

import numpy as np

from app.logic import handmotion as hm


def body(x_sh, wrist, right=True):
    k = np.zeros((17, 3))
    k[5], k[6] = (x_sh, 0.0, 0.9), (x_sh + 1.0, 0.0, 0.9)  # yelka eni 1
    k[10 if right else 9] = (*wrist, 0.9)
    return k


def meeting(shake: bool, gap: float = 0.1, n: int = 30):
    frames = []
    for i in range(n):
        dy = 0.3 * np.sin(i / 2) if shake else 0.0
        a = body(-2.0, (0.0, 1.0 + dy))
        b = body(2.0, (gap, 1.0 + dy))
        frames.append((i * 0.1, [(1, "cashier", a), (2, "customer", b)]))
    return frames


def test_features_count_shakes_and_closeness():
    still = hm.features(meeting(False), 1.0, 2.0)
    shaken = hm.features(meeting(True), 1.0, 2.0)
    assert still["shakes"] == 0 and shaken["shakes"] >= 2
    assert still["gap"] == 0.1 and still["touch"] == 1.0 and still["right_right"] == 1.0
    assert still["held"] > 1.5
    far = hm.features(meeting(False, gap=3.0), 1.0, 2.0)
    assert far["held"] == 0 and far["touch"] == 0


def test_no_pair_no_features():
    alone = [(i * 0.1, [(1, "customer", body(0, (0, 1)))]) for i in range(10)]
    assert hm.features(alone, 0.0, 1.0) is None


def test_fit_separates_and_verdict_is_cautious():
    rng = np.random.default_rng(0)
    money = np.column_stack(
        [
            rng.normal(0.3, 0.05, 60),
            rng.normal(0.8, 0.2, 60),
            rng.normal(0.4, 0.1, 60),
            rng.poisson(0.5, 60),
            rng.random(60) * 0.4,
        ]
    )
    shake = np.column_stack(
        [
            rng.normal(0.1, 0.05, 60),
            rng.normal(1.5, 0.2, 60),
            rng.normal(0.8, 0.1, 60),
            rng.poisson(3, 60),
            0.6 + rng.random(60) * 0.4,
        ]
    )
    w = hm.fit(np.vstack([money, shake]), np.array([1] * 60 + [0] * 60, float))
    assert w.ready
    as_dict = lambda r: dict(zip(hm.FEATURES, r, strict=True))  # noqa: E731
    assert w.verdict(as_dict(money.mean(0)))[0] == "money"
    assert w.verdict(as_dict(shake.mean(0)))[0] == "handshake"
    assert w.verdict(as_dict((money.mean(0) + shake.mean(0)) / 2))[0] == "uncertain"


def test_stage2_keeps_motion_and_uses_weights_when_trained():
    from app.logic.desk import DeskEvent
    from app.vision.deskstage import DeskStage, Job

    st = DeskStage(None, background=False)
    hist = {"k1": [(t, b"", {"people": p, "aspect": 1.0}) for t, p in meeting(False)]}
    ev = DeskEvent("hand_contact", 1.0, 2.0, [], 0.9)
    res = {"verdict": "confirmed"}
    st._motion(Job(0, ev, ["k1"], hist, True, clip_due=0), res)
    # og'irliksiz: silkitilmagan, kelish vaqti noma'lum - oddiy qo'l kontakti qoladi
    assert res["motion"]["held"] > 1.5 and "type" not in res
    st.motion = hm.MotionWeights(mean=[0] * 5, std=[1] * 5, coef=[0, 0, 0, 0, -5], bias=0)
    res = {"verdict": "confirmed"}
    st._motion(Job(0, ev, ["k1"], hist, True, clip_due=0), res)
    assert res["type"] == "handshake" and res["motion_p"] < 0.2


def test_greeting_rule_without_weights():
    f = hm.features(meeting(False), 1.0, 2.0)
    assert not hm.greeting(f)  # silkitilmagan, kelish vaqti noma'lum
    assert hm.greeting(f, since_arrival_s=4.0)  # kelgan zahoti qo'l berdi
    assert not hm.greeting(f, since_arrival_s=120.0)
    assert hm.greeting(hm.features(meeting(True), 1.0, 2.0))  # silkitib so'rashdi
    left = dict(f, right_right=0.0)
    assert not hm.greeting(left, since_arrival_s=4.0)  # chap qo'l: uzatish bo'lishi mumkin
    short = dict(f, held=0.2)
    assert not hm.greeting(short, since_arrival_s=4.0)  # qisqa tegish


def test_stage2_greeting_and_touch_overrides_low_frame_share():
    from app.logic.desk import DeskEvent
    from app.vision.deskstage import DeskStage, Job

    st = DeskStage(None, background=False)
    st.classify_hands = True
    st.verifier = type("V", (), {"name": "t", "verify": lambda *_: {"verdict": "rejected"}})()
    hist = {"k1": [(t, b"", {"people": p, "aspect": 1.0}) for t, p in meeting(False)]}
    ev = DeskEvent("hand_contact", 1.0, 2.0, [], 0.9, data={"since_arrival_s": 3.0})
    st.stats = __import__("collections").defaultdict(int)
    st._stage2(Job(0, ev, ["k1"], hist, True, clip_due=0))
    assert st.stats["confirmed"] == 1  # kadrlar ulushi kam, lekin bilaklar tegdi
