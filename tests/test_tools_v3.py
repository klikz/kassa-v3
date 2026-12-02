"""Vositalar: judge o'qitish, log ustida qayta ishlatish, model solishtirish jadvali."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.desk.judge import FEATURES, Weights, judge
from tools import compare_models, desk_replay, train_judge


def rows(n=60, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        money = i % 2 == 0
        m = {f: 0.0 for f in FEATURES}
        m["gap"] = float(rng.normal(0.08, 0.02))
        m["right_right"] = float(np.clip(rng.normal(0.1 if money else 0.9, 0.1), 0, 1))
        m["held"] = float(rng.normal(0.6 if money else 1.6, 0.2))
        m["shakes"] = float(rng.poisson(0.1 if money else 2))
        out.append(("money" if money else "handshake", m))
    return out


def test_judge_learns_and_rarely_calls_a_greeting_money(tmp_path):
    data = train_judge.train(rows())
    h = data["held_out"]
    assert h["money"]["money"] >= 25 and h["handshake"]["money"] <= 1
    (tmp_path / "v1").mkdir()
    (tmp_path / "v1" / "weights.json").write_text(json.dumps(data))
    train_judge.activate(tmp_path, "v1")
    w = Weights.load(tmp_path / "v1" / "weights.json")
    for label, m in rows(10, seed=5):
        assert judge({"cashier": m}, w)["verdict"] in (label, "uncertain")
    assert train_judge.next_version(tmp_path) == "v2"


def test_weights_are_taken_from_cv_grok(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "v1").mkdir(parents=True)
    (src / "active.json").write_text('{"version": "v1"}')
    (src / "v1" / "weights.json").write_text(json.dumps(train_judge.train(rows())))
    assert train_judge.import_from(src, dst) == "v1"
    from app.desk.judge import active_weights

    assert active_weights(dst) is not None
    (dst / "v2").mkdir()
    (dst / "v2" / "weights.json").write_text("{}")
    with pytest.raises(KeyError):  # buzuq fayl yoqilmaydi
        train_judge.activate(dst, "v2")


def test_replay_over_stored_logs_equals_the_live_engine(tmp_path):
    """Logga yozib qayta o'qilgani jonli bilan bir xil natija beradi."""
    from app.desk.desk import replay
    from app.desk.plog import PlogWriter
    from tests.test_desk_engine import CONFIG, cashier, frames, person

    def scene(t):
        touch = 20 <= t < 21
        out = [cashier((600, 600) if touch else None)]
        if 10 <= t < 40:
            out.append(person(1, (610, 600) if touch else None, pid=3, method="YUZ", gid=5))
        return out

    live = replay(frames(250, scene), CONFIG)
    t0 = 1_800_000_000.0
    writers = {s: PlogWriter(tmp_path / s) for s in ("cashier", "customer")}
    for tc, side, rec in frames(250, scene):
        writers[side].write({**rec, "t": t0 + tc, "tc": t0 + tc})
    for w in writers.values():
        w.close()
    folders = {s: tmp_path / s for s in writers}
    again = replay(desk_replay.merged(folders, t0 - 1, t0 + 260), CONFIG)
    a, b = desk_replay.to_records(live, 0.0), desk_replay.to_records(again, t0)
    assert len(a) == len(b) == 1
    assert (a[0]["kind"], a[0]["cams"]) == (b[0]["kind"], b[0]["cams"])
    assert a[0]["start"] == pytest.approx(b[0]["start"], abs=0.05)
    assert b[0]["verdict"] == "confirmed"


def test_comparison_table(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_models, "MODELS_DIR", tmp_path)
    (tmp_path / "det_rfdetr_l.onnx").write_bytes(b"x")
    todo = compare_models.variants()
    assert todo["det_rfdetr_l"] == ["--detector", "det_rfdetr_l.onnx"] and "rtmw_256" not in todo
    total = {"stage2": {"recall": 0.9, "precision": 0.8, "f1": 0.85, "false": 2,
                        "families": {"hand": {"recall": None}}}}  # fmt: skip
    r = compare_models.row("x", total, [{"cameras": {"a": {"track_ids": 3, "fps": 25}}}])
    md = compare_models.to_markdown([r], 4)
    assert "| x | 0.9 | 0.8 | 0.85 | — | 2 | 3 |" in md
