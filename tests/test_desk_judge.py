"""Money or a handshake, from the hands in the perception records: the measures, the verdict's bounds, the guess kept
with each meeting of hands, and how the guesses score against the user's labels."""

import json

import numpy as np
import pytest

from app.desk.judge import (
    FEATURES,
    Weights,
    active_weights,
    confidence_band,
    judge,
    judge_candidates,
    meet_features,
    side_features,
    verdict_scores,
)


def body(track, right, left=(0, 0), box=(0, 0, 100, 400)):
    """A person whose right hand is at `right`; both wrists sure, so each hand's side counts."""
    kp = np.zeros((65, 3))
    kp[23:44] = [left[0], left[1], 0.9]
    kp[44:65] = [right[0], right[1], 0.9]
    kp[9] = [left[0], left[1], 0.9]
    kp[10] = [right[0], right[1], 0.9]
    return {"id": track, "box": list(box), "kp": kp.tolist()}


def frames(path, fps=10.0, start=100.0):
    """Records of the cashier (1) and the customer (2): the cashier's right hand at (500, y), the customer's at
    `path` (x, y) per frame."""
    found = []
    for index, (x, y, mine_y) in enumerate(path):
        found.append(
            (
                start + index / fps,
                {
                    "people": [
                        body(1, (500, mine_y), left=(300, 300)),
                        body(2, (x, y), left=(900, 300)),
                    ]
                },
            )
        )
    return found


def shake():
    # Right in right, two seconds, pumped up and down by 20 px (of a 400 px person).
    return [
        (500, 200 + (20 if (index // 3) % 2 else 0), 200 + (20 if (index // 3) % 2 else 0))
        for index in range(20)
    ]


def hand_over():
    # The customer's hand comes to the cashier's, touches for a few frames and goes away; no pumping.
    xs = [700, 650, 600, 560, 530, 505, 502, 504, 530, 580, 640, 700]
    return [(x, 200, 200) for x in xs]


def test_a_handshake_is_held_and_pumped():
    measured = side_features(frames(shake()), giver=1, taker=2)
    assert measured["touch"] == 1.0
    assert measured["right_right"] == 1.0
    assert measured["held"] == pytest.approx(1.9)
    assert measured["shakes"] >= 3
    assert measured["gap"] == pytest.approx(0.0)


def test_money_handed_over_is_brief():
    measured = side_features(frames(hand_over()), giver=1, taker=2)
    assert measured["shakes"] == 0
    assert measured["held"] < 1.0
    assert measured["clasp"] <= 0.5


def test_hands_that_never_came_near_are_no_meeting():
    assert side_features(frames([(900, 200, 200)] * 10), giver=1, taker=2) is None
    assert side_features(frames(shake()), giver=7) is None


def test_without_the_taker_the_nearest_other_hand_counts():
    assert side_features(frames(shake()), giver=1)["right_right"] == 1.0


def weights(money_p=0.6, handshake_p=0.4):
    # More money the longer apart the hands stay; less the more they clasp, right to right, and pump.
    return Weights(
        {
            "version": "vt",
            "mean": [0.0] * len(FEATURES),
            "std": [1.0] * len(FEATURES),
            "weights": [8.0, -2.0, -1.0, 0.0, -1.0, 0.0],
            "bias": 1.5,
            "money_p": money_p,
            "handshake_p": handshake_p,
        }
    )


def test_the_verdict_needs_to_be_sure_either_way():
    sure_shake = {
        "gap": 0.0,
        "clasp": 1.5,
        "right_right": 1.0,
        "held": 2.0,
        "shakes": 3,
        "touch": 1.0,
    }
    sure_money = {
        "gap": 0.1,
        "clasp": 0.0,
        "right_right": 0.0,
        "held": 0.5,
        "shakes": 0,
        "touch": 0.0,
    }
    assert judge({"cashier": sure_shake}, weights())["verdict"] == "handshake"
    assert judge({"cashier": sure_money}, weights())["verdict"] == "money"
    assert judge({"cashier": sure_money}, weights(money_p=0.999))["verdict"] == "uncertain"


def test_the_cashier_camera_judges_first_and_none_is_uncertain():
    money = {"gap": 0.1, "clasp": 0.0, "right_right": 0.0, "held": 0.5, "shakes": 0, "touch": 0.0}
    shaking = {"gap": 0.0, "clasp": 1.5, "right_right": 1.0, "held": 2.0, "shakes": 3, "touch": 1.0}
    assert judge({"customer": money, "cashier": shaking}, weights())["side"] == "cashier"
    assert judge({"customer": money, "cashier": None}, weights())["side"] == "customer"
    assert judge({}, weights()) == {
        "verdict": "uncertain",
        "p_money": None,
        "side": None,
        "band": "low",
    }


def test_a_missing_measure_is_as_the_training_rows_had_it():
    value = weights().money(
        {
            "gap": None,
            "clasp": None,
            "right_right": None,
            "held": None,
            "shakes": None,
            "touch": None,
        }
    )
    assert value == pytest.approx(1 / (1 + np.exp(-(1.5 + 8.0))))


def test_each_meeting_of_hands_gets_a_guess():
    records = [(tc, "cashier", record) for tc, record in frames(shake())]
    candidates = [
        {
            "kind": "hands_meet",
            "start": 100.0,
            "end": 101.9,
            "features": {"cashier": {"giver": 1, "taker": 2}},
        },
        {"kind": "desk_put", "start": 100.0, "end": 101.0, "features": {"cashier": {"track": 1}}},
    ]
    judge_candidates(candidates, records, weights())
    guess = candidates[0]["features"]["judge"]
    assert guess["verdict"] == "handshake"
    assert guess["version"] == "vt"
    assert guess["measures"]["cashier"]["shakes"] >= 3
    assert "judge" not in candidates[1]["features"]
    # Guessed again, the old guess is no camera side.
    assert set(meet_features(records, candidates[0])) == {"cashier"}


def test_active_weights(tmp_path):
    assert active_weights(tmp_path) is None
    (tmp_path / "v1").mkdir()
    data = {
        "version": "v1",
        "mean": [0] * 6,
        "std": [1] * 6,
        "weights": [0] * 6,
        "bias": 0,
        "money_p": 0.6,
        "handshake_p": 0.3,
    }
    (tmp_path / "v1" / "weights.json").write_text(json.dumps(data), encoding="utf-8")
    assert active_weights(tmp_path) is None
    (tmp_path / "active.json").write_text(json.dumps({"version": "v1"}), encoding="utf-8")
    assert active_weights(tmp_path).version == "v1"


def test_verdict_scores():
    found = verdict_scores(
        [
            {"label": "handshake", "guess": "money"},
            {"label": "handshake", "guess": "handshake"},
            {"label": "money", "guess": "money"},
            {"label": "money", "guess": "uncertain"},
            {"label": "money", "guess": None},
            {"label": None, "guess": "money"},
        ]
    )
    assert found["labelled"] == 5 and found["unguessed"] == 1
    assert found["shake_as_money"] == 0.5
    assert found["money_missed"] == 0.5 and found["money_uncertain"] == 1


def test_confidence_bands_say_how_far_past_the_bound():
    bounds = weights(money_p=0.6, handshake_p=0.4)
    assert confidence_band("money", 0.75, bounds) == "high"
    assert confidence_band("money", 0.62, bounds) == "mid"
    assert confidence_band("handshake", 0.2, bounds) == "high"
    assert confidence_band("handshake", 0.35, bounds) == "mid"
    assert confidence_band("uncertain", 0.5, bounds) == "low"


def test_band_scores_count_the_labels_that_agreed():
    found = verdict_scores(
        [
            {"label": "money", "guess": "money", "band": "high"},
            {"label": "handshake", "guess": "money", "band": "mid"},
            {"label": "money", "guess": "uncertain", "band": "low"},
        ]
    )["bands"]
    assert found == {
        "high": {"n": 1, "right": 1},
        "mid": {"n": 1, "right": 0},
        "low": {"n": 1, "right": 0},
    }


def test_a_camera_that_missed_the_meeting_is_measured_by_the_nearest_hands():
    records = [(tc, "cashier", record) for tc, record in frames(shake())] + [
        (100.0, "customer", {"people": []})
    ]
    event = {
        "kind": "hands_meet",
        "start": 100.0,
        "end": 101.9,
        "features": {"customer": {"giver": 44}},
    }
    found = meet_features(records, event)
    assert found["cashier"]["nearest"] is True and found["cashier"]["shakes"] >= 3
    assert found["customer"] is None
    assert judge(found, weights())["side"] == "cashier"
    # A candidate no camera found is not measured.
    assert (
        meet_features(records, {"kind": "hands_meet", "start": 100.0, "end": 101.9, "features": {}})
        == {}
    )
