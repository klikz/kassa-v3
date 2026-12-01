"""Hodisa rasmidagi kontur."""

import numpy as np

from app.logic.focus import draw, regions


def person(wrist, elbow):
    k = np.zeros((17, 3))
    k[9], k[7] = (*wrist, 0.9), (*elbow, 0.9)
    return k


def _contains(poly, pt):
    p = np.array(poly)
    return bool((p.min(0) <= pt).all() and (p.max(0) >= pt).all())


def test_contact_marks_both_hands_and_cross_only_deepest():
    a = person((0.48, 0.5), (0.40, 0.5))
    b = person((0.54, 0.5), (0.62, 0.5))
    (one,) = regions("hand_contact", [(1, a), (2, b)], (1280, 720))
    assert _contains(one, (0.48, 0.5)) and _contains(one, (0.54, 0.5))
    deep = person((0.8, 0.3), (0.7, 0.3))
    (c,) = regions("desk_cross", [(1, a), (3, deep)], (1280, 720), depth=lambda p: p[0])
    assert _contains(c, (0.8, 0.3)) and not _contains(c, (0.48, 0.5))


def test_surface_change_marks_spot_and_draw_keeps_original():
    polys = regions("desk_put", [], (1280, 720), at=(0.5, 0.5))
    assert len(polys) == 1 and _contains(polys[0], (0.5, 0.5))
    img = np.full((720, 1280, 3), 100, np.uint8)
    out = draw(img, polys)
    assert img.min() == 100 and out[360, 640, 0] == 100 and out[5, 5, 0] < 100
    assert draw(img, []) is img
