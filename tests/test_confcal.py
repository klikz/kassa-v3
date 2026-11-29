"""Ishonch foizini kalibrlash."""

import numpy as np

from app.logic.confcal import Calibration, ece, fit_isotonic, reliability


def test_isotonic_calibration_reduces_error():
    r = np.random.default_rng(0)
    raw = r.random(2000)
    true_p = raw**2  # model o'ziga ortiqcha ishonadi: 0.8 deydi, aslida 0.64
    y = (r.random(2000) < true_p).astype(float)
    before = ece(reliability(raw, y))
    pts = fit_isotonic(raw, y)
    assert all(a[1] <= b[1] for a, b in zip(pts, pts[1:], strict=False))  # monoton
    cal = Calibration(curves={"desk_take": pts})
    after = ece(reliability(np.array([cal.apply("desk_take", v) for v in raw]), y))
    assert before > 0.1 and after < 0.05
    assert abs(cal.apply("desk_take", 0.8) - 0.64) < 0.08
    assert cal.apply("hand_contact", 0.8) == 0.8  # kalibrovka yo'q tur
