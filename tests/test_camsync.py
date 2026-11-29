"""Kameralar kechikishi: yorug'lik sakrashini topish va moslash."""

import numpy as np

from app.logic.camsync import find_steps, match_offsets


def signal(delay_s, fps=20.0, n=600, toggles=(5.0, 9.0, 14.0, 19.0), seed=0, base=60, lit=140):
    r = np.random.default_rng(seed)
    jitter = r.uniform(0, 0.01, n)
    ts = 1000 + np.arange(n) / fps + delay_s + jitter
    on = np.zeros(n, bool)
    for i, t in enumerate(toggles):
        on ^= ts - 1000 - delay_s >= t if i % 2 == 0 else ts - 1000 - delay_s >= t
    lum = np.where(on, lit, base) + r.normal(0, 1.5, n)
    # ekspozitsiya 1 kadrda moslashadi
    lum = 0.6 * lum + 0.4 * np.r_[lum[0], lum[:-1]]
    return ts, lum


def test_find_steps_detects_toggles_with_sign():
    ts, lum = signal(0.0)
    st = find_steps(ts, lum)
    assert [s for _, s in st] == [1, -1, 1, -1]
    assert all(abs(t - 1000 - e) < 0.12 for (t, _), e in zip(st, (5, 9, 14, 19), strict=True))


def test_match_offsets_recovers_delays():
    steps = {}
    for cam, d, seed in (("gen", 0.0, 1), ("cash", 0.12, 2), ("cust", -0.03, 3)):
        ts, lum = signal(d, seed=seed, fps=25 if cam == "cust" else 20)
        steps[cam] = find_steps(ts, lum)
    res = match_offsets(steps, "gen")
    assert res.events == 4
    assert abs(res.delays_ms["cash"] - 120) <= 60  # 1 kadr aniqlikda
    assert abs(res.delays_ms["cust"] + 30) <= 50
    assert res.delays_ms["gen"] == 0


def test_no_steps_in_noise():
    r = np.random.default_rng(0)
    ts = np.arange(400) / 20
    assert find_steps(ts, 80 + r.normal(0, 2, 400)) == []
