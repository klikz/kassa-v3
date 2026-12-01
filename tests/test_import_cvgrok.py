"""cv_grok rasmlarini saralash: faqat qo'l hodisalari."""

import cv2
import numpy as np

from tools.import_cvgrok_hands import camera_of, choose_pair, mark_box


def person(x, wrist):
    k = np.zeros((17, 3), np.float32)
    k[5], k[6] = (x - 0.04, 0.3, 0.9), (x + 0.04, 0.3, 0.9)
    k[7], k[9] = ((x + wrist[0]) / 2, wrist[1], 0.9), (*wrist, 0.9)
    return k


def test_two_people_hands_must_be_close_without_mark():
    close = [person(0.3, (0.48, 0.5)), person(0.7, (0.52, 0.5))]
    assert choose_pair(close)[:2] == (0, 1)
    assert choose_pair([person(0.2, (0.25, 0.5)), person(0.8, (0.75, 0.5))]) is None
    assert choose_pair(close[:1]) is None  # yolg'iz odam


def test_mark_selects_the_pair_inside_it():
    box = (0.45, 0.45, 0.55, 0.55)
    far_pair = [person(0.1, (0.15, 0.8)), person(0.2, (0.16, 0.8))]  # o'zaro yaqin, belgidan uzoq
    meet = [person(0.3, (0.47, 0.5)), person(0.7, (0.53, 0.5))]
    assert choose_pair(far_pair + meet, box)[:2] == (2, 3)
    assert choose_pair(far_pair, box) is None
    big = (0.1, 0.1, 0.9, 0.9)  # stol maydoni belgisi: faqat juda yaqin qo'llar
    assert choose_pair([person(0.3, (0.40, 0.5)), person(0.7, (0.60, 0.5))], big) is None


def test_mark_box_and_camera():
    plain = np.full((1080, 1920, 3), 90, np.uint8)
    marked = plain.copy()
    cv2.rectangle(marked, (960, 540), (1160, 700), (0, 200, 255), 4)
    x1, y1, x2, y2 = mark_box(plain, marked)
    assert abs(x1 - 0.5) < 0.01 and abs(x2 - 1160 / 1920) < 0.01 and abs(y1 - 0.5) < 0.01
    assert mark_box(plain, plain) is None
    assert camera_of(1920, 1080) == "cam-k1-cashier"
    assert camera_of(1920, 1086) == "cam-k1-customer"
