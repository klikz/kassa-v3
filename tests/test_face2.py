"""Ikki yuz modeli birga: umumiy vektor, galereya va bosqichdagi o'tish."""

import numpy as np

from app.logic.faces import Gallery, normalize
from app.vision.face2 import combine

rng = np.random.default_rng(1)


def unit(n):
    return normalize(rng.normal(size=n))


def test_combined_cosine_is_average():
    a1, b1, a2, b2 = unit(128), unit(128), unit(512), unit(512)
    got = float(combine(a1, a2) @ combine(b1, b2))
    assert abs(got - (a1 @ b1 + a2 @ b2) / 2) < 1e-5


def test_gallery_accepts_any_dimension():
    g = Gallery()
    v = combine(unit(128), unit(512))
    g.add(1, 7, v)
    g.add(2, 7, v)
    assert g.vectors.shape == (2, 640) and g.person_scores(v)[7] > 0.99
