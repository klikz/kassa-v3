"""Yangi model nomzodlari (soxta modellar bilan): RF-DETR, BoT-SORT, McByte, RTMW, V-JEPA, HOI."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.vision import models, tracker
from app.vision.models import RFDETRDetector
from app.vision.tracker import BotSortTracker, ByteTracker, McByteAdapter, make_tracker


def rfdetr(boxes, logits):
    d = RFDETRDetector.__new__(RFDETRDetector)
    d.wh, d.max_batch, d.score_thr = (32, 32), 1, 0.15
    d.input, d.boxes, d.logits = "input", 0, 1
    d.sess = SimpleNamespace(run=lambda _o, feed: [boxes[None], logits[None]])
    return d


def test_rfdetr_keeps_people_in_pixels_and_drops_duplicates():
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.5, 0.5, 0.2, 0.41], [0.2, 0.2, 0.1, 0.1]])
    logits = np.full((3, 91), -9.0)
    logits[0, 1], logits[1, 1] = 3.0, 2.0  # bir odam ikki marta
    logits[2, 17] = 5.0  # boshqa sinf
    (got,) = rfdetr(boxes, logits)([np.zeros((100, 200, 3), np.uint8)])
    assert len(got) == 1
    assert got[0, :4] == pytest.approx([80, 30, 120, 70], abs=0.5) and got[0, 4] > 0.9


def test_rfdetr_input_is_rgb_normalized():
    d = rfdetr(np.zeros((1, 4)), np.full((1, 91), -9.0))
    img = np.zeros((10, 10, 3), np.uint8)
    img[..., 2] = 255  # qizil (BGR)
    x = d._blob(img)
    assert x.shape == (3, 32, 32)
    assert x[0].mean() > 2 and x[2].mean() < -1


def test_detector_file_decides_the_class(monkeypatch, tmp_path):
    made = []
    monkeypatch.setattr(models, "YoloxDetector", lambda p, use_trt: made.append("yolox"))
    monkeypatch.setattr(models, "RFDETRDetector", lambda p, use_trt: made.append("rfdetr"))
    models.load_detector(tmp_path / "det_rfdetr_l.onnx")
    models.load_detector(tmp_path / "det_yolox_x_humanart_dyn.onnx")
    assert made == ["rfdetr", "yolox"]


def cross(t, speed=10.0):
    """Ikki odam bir-biriga qarab yuradi, o'rtada to'liq ustma-ust tushadi va orqaga qaytadi."""
    a = 100 + speed * min(t, 20 - t)
    b = 300 - speed * min(t, 20 - t)
    return np.array([[a, 0, a + 60, 200, 0.9], [b, 0, b + 60, 200, 0.9]], np.float32)


def test_botsort_keeps_identity_when_people_meet_and_turn_back():
    """Yaqinlashib qaytganda faqat harakat bo'yicha kuzatuv almashtirib yuboradi."""
    va, vb = np.eye(2, 8, dtype=np.float32)

    def run(tr, embs):
        first = last = None
        for t in range(21):
            d = cross(t, speed=9.5)
            got = {x.det_index: x.id for x in tr.update(d, t * 0.1, embs)}
            if len(got) == 2:
                first, last = first or got, got
        return first == last

    assert run(BotSortTracker(), np.stack([va, vb]))


def test_botsort_without_vectors_is_bytetrack():
    a, b = ByteTracker(), BotSortTracker()
    for t in range(10):
        d = cross(t)
        ra = [(x.id, x.det_index) for x in a.update(d, t * 0.1)]
        rb = [(x.id, x.det_index) for x in b.update(d, t * 0.1)]
        assert ra == rb


def test_mcbyte_adapter_maps_tracks(monkeypatch):
    class Impl:
        def update(self, det, frame=None, timestamp=None):
            n = len(det.xyxy)
            ids = np.arange(n) if timestamp > 0 else np.full(n, -1)
            return SimpleNamespace(xyxy=det.xyxy, confidence=det.confidence, tracker_id=ids,
                                   data={"index": np.arange(n)})  # fmt: skip

    a = McByteAdapter(tracker=Impl())
    monkeypatch.setattr(a, "_detections", lambda d: SimpleNamespace(
        xyxy=d[:, :4], confidence=d[:, 4]))  # fmt: skip
    frame = np.zeros((50, 50, 3), np.uint8)
    assert a.update(cross(0), 0.0, frame=frame) == []  # tasdiqlanmagan
    got = a.update(cross(1), 0.1, frame=frame)
    assert [t.id for t in got] == [1, 2] and len(a.started) == 2
    a.update(np.zeros((0, 5)), 5.0, frame=frame)
    assert {t.id for t in a.ended} == {1, 2} and a.flush() == []


def test_unavailable_tracker_falls_back(monkeypatch):
    def boom():
        raise ImportError("trackers yo'q")

    monkeypatch.setattr(tracker, "McByteAdapter", boom)
    assert type(make_tracker("mcbyte")) is ByteTracker
    assert type(make_tracker("botsort")) is BotSortTracker


def test_pipeline_embeds_only_sure_people():
    from app.vision.main import CameraWorker, Pipeline

    calls = []

    def embed(crops):
        calls.append(len(crops))
        return np.ones((len(crops), 4), np.float32)

    p = Pipeline(None, None, [CameraWorker("a", None)], embedder=embed)
    d = np.array([[0, 0, 40, 80, 0.9], [0, 0, 40, 80, 0.2], [0, 0, 2, 2, 0.9]], np.float32)
    out = p._embed(np.zeros((100, 100, 3), np.uint8), d)
    assert calls == [1] and out[0].any() and not out[1].any() and not out[2].any()


def test_wholebody_decodes_65_points_and_empty_frames():
    from app.vision.wholebody import KEEP, Wholebody

    m = Wholebody.__new__(Wholebody)
    m.wh, m.max_batch, m.split, m.input = (288, 384), 16, 2.0, "input"
    sx, sy = np.zeros((1, 133, 576), np.float32), np.zeros((1, 133, 768), np.float32)
    sx[0, :, 288], sy[0, :, 384] = 0.8, 0.4  # kesma o'rtasi
    m.sess = SimpleNamespace(run=lambda _o, f: (sx, sy))
    img = np.zeros((1000, 1000, 3), np.uint8)
    a, b = m([img, img], [np.array([[400, 300, 600, 700]], np.float32), np.zeros((0, 4))])
    assert a.shape == (1, len(KEEP), 3) == (1, 65, 3) and b.shape == (0, 65, 3)
    assert a[0, 0] == pytest.approx([500, 500, 0.6], abs=1.5)


# --- V-JEPA (qo'l uchrashuvi videosi)


def pair_frames(n=16, kp_ok=True):
    out = []
    for i in range(n):
        people = []
        for tid, x, role in ((1, 0.4, "cashier"), (2, 0.6, "customer")):
            k = np.zeros((17, 3))
            k[5], k[6] = [x - 0.05, 0.4, 0.9], [x + 0.05, 0.4, 0.9]
            k[9] = [0.5, 0.5, 0.9 if kp_ok else 0.0]
            people.append((tid, role, k))
        out.append((i * 0.125, np.full((360, 640, 3), i, np.uint8), people))
    return out


def test_clip_is_cut_around_the_hands_in_time_order():
    from app.logic import handclip as hc

    clip = hc.build_clip(pair_frames()[::-1])
    assert clip.shape == (16, 256, 256, 3)
    assert [int(f[128, 128, 0]) for f in clip] == list(range(16))
    assert hc.to_input(clip).shape == (1, 3, 16, 256, 256)
    assert hc.build_clip(pair_frames(4)) is None  # kadr yetarli emas
    few = hc.build_clip(pair_frames(8))
    assert few.shape[0] == 16  # kamera sekin bo'lsa kadr takrorlanadi
    t = hc.clip_times(10.0, 11.0)
    assert len(t) == 16 and t[0] == pytest.approx(9.5) and t[-1] == pytest.approx(11.5)


def test_verdict_needs_both_cameras_and_is_strict_about_money():
    from app.logic import handclip as hc

    money, shake = np.array([0.8, 0.1, 0.05, 0.05]), np.array([0.1, 0.8, 0.05, 0.05])
    assert hc.decide([money, money]).label == "pul_berish"
    assert hc.decide([money, shake]).label is None  # kameralar kelishmadi
    assert hc.decide([np.array([0.7, 0.2, 0.05, 0.05])]).label is None  # pulga 0.75 kerak
    assert hc.decide([np.array([0.2, 0.7, 0.05, 0.05])]).label == "qol_berish"
    assert hc.decide([]).label is None
    assert hc.combine("pul_berish", "handshake") is None  # o'lchovlarga zid
    assert hc.combine("pul_berish", "uncertain") == "money_transfer"
    assert hc.combine("hodisa_emas", None) is None  # model hodisani o'chirmaydi


def test_model_is_enabled_only_when_greetings_are_not_called_money():
    from app.logic import handclip as hc

    truth = ["qol_berish"] * 40 + ["pul_berish"] * 40
    assert hc.gate(truth, ["qol_berish"] * 40 + ["pul_berish"] * 40) == (True, 0.0)
    ok, rate = hc.gate(truth, ["pul_berish"] * 2 + ["qol_berish"] * 38 + ["pul_berish"] * 40)
    assert not ok and rate == pytest.approx(0.05)
    assert hc.gate(["pul_berish"], ["pul_berish"]) == (False, 1.0)  # salomlashish namunasi yo'q


def test_handclip_is_off_without_files(monkeypatch, tmp_path):
    from app.vision import handclip, registry

    monkeypatch.setattr(registry, "load", lambda: {})
    assert handclip.load_active() is None
    monkeypatch.setattr(registry, "load", lambda: {"handclip": {"active": "yoq.onnx"}})
    assert handclip.load_active() is None


# --- HOI-DETR (qo'ldagi buyum)


def test_hoi_spool_round_trip_and_owner(tmp_path):
    from app.desk.hoi import HoiSpool, summarize
    from app.hoi import worker

    spool = HoiSpool(tmp_path)
    assert not spool.submit(5, [{"x": 1}])  # ishchi hech qachon ishlamagan: kutilmaydi
    for d in (spool.inbox, spool.outbox):
        d.mkdir(parents=True)
    img = tmp_path / "f.jpg"
    img.write_bytes(b"x")
    k = np.zeros((17, 3))
    k[5], k[6], k[9] = [0.4, 0.3, 0.9], [0.5, 0.3, 0.9], [0.5, 0.5, 0.9]
    frames = [
        {"camera": "c", "t": 1.0, "path": str(img), "people": [[1, "customer", k.tolist()]]},
        {"camera": "c", "t": 2.0, "path": str(tmp_path / "yoq.jpg"), "people": []},
    ]
    assert spool.submit(5, frames)

    def model(path):
        return [{"box": [480, 480, 520, 520], "score": 0.9, "object": 0.8},
                {"box": [10, 10, 30, 30], "score": 0.5, "object": 0.0}]  # fmt: skip

    model.name = "soxta"
    size = lambda p: [1000, 1000]  # noqa: E731
    assert worker.run_once(str(tmp_path / "hoi"), model, size)
    assert not worker.run_once(str(tmp_path / "hoi"), model, size)
    ((event, result),) = spool.results()
    got = summarize(result)
    assert event == 5 and len(got["frames"]) == 1  # o'qilmagan kadr tashlandi
    assert got["object"] == {"cashier": 0.0, "customer": 0.8}
    assert [h["role"] for h in got["frames"][0]["hands"]] == ["customer", None]
    assert spool.results() == []


def test_broken_hoi_request_does_not_stop_the_queue(tmp_path):
    from app.hoi import worker

    for d in ("in", "out"):
        (tmp_path / d).mkdir()
    (tmp_path / "in" / "1.json").write_text("{buzuq")
    assert worker.run_once(str(tmp_path), None)
    assert not list((tmp_path / "in").iterdir()) and not list((tmp_path / "out").iterdir())
