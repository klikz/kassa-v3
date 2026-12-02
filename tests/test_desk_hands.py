"""Hands of the people in a perception record: where each hand is, how big the person is, the nearest hands."""

import numpy as np
import pytest

from app.desk.hands import closest_hands, hand_points, person_scale


def person(
    left=None, right=None, wrists=None, shoulders=None, box=(0, 0, 100, 400), hand_score=0.9
):
    kp = np.zeros((65, 3))
    if left is not None:
        kp[23:44] = [left[0], left[1], hand_score]
    if right is not None:
        kp[44:65] = [right[0], right[1], hand_score]
    if wrists is not None:
        kp[9] = [wrists[0][0], wrists[0][1], 0.9]
        kp[10] = [wrists[1][0], wrists[1][1], 0.9]
    if shoulders is not None:
        kp[5] = [shoulders[0], 100, 0.9]
        kp[6] = [shoulders[1], 100, 0.9]
    return {"id": 1, "box": list(box), "kp": kp.tolist()}


def test_hand_points_are_the_middle_of_the_hand():
    found = hand_points(person(left=(10, 20), right=(50, 60)))
    assert found == [
        ("left", pytest.approx(10), pytest.approx(20)),
        ("right", pytest.approx(50), pytest.approx(60)),
    ]


def test_unsure_hands_fall_back_to_the_wrists():
    found = hand_points(
        person(left=(10, 20), right=(50, 60), wrists=((1, 2), (3, 4)), hand_score=0.1)
    )
    assert found == [("left", 1, 2), ("right", 3, 4)]
    assert hand_points(person()) == []


def test_scale_is_the_shoulders_or_a_quarter_of_the_box():
    assert person_scale(person(shoulders=(20, 80))) == pytest.approx(60)
    assert person_scale(person(box=(0, 0, 100, 400))) == pytest.approx(100)


def test_closest_hands_of_two_people():
    a = person(left=(0, 0), right=(100, 100))
    b = person(left=(110, 100), right=(500, 500))
    distance, mine, theirs, point = closest_hands(a, b)
    assert (
        distance == pytest.approx(10)
        and (mine, theirs) == ("right", "left")
        and point == (105, 100)
    )
    assert closest_hands(a, person()) is None
