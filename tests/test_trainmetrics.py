"""O'qitilgan modellar ko'rsatkichlari (T5.2-T5.4)."""

import numpy as np

from app.logic.trainmetrics import (
    best_link_threshold,
    classification_report,
    detection_ap,
    reid_metrics,
)


def test_classification_report():
    r = classification_report([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], ["a", "b", "c"])
    assert r["confusion"] == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    assert r["per_class"]["a"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2}
    assert r["per_class"]["b"]["precision"] == 0.6667
    assert r["accuracy"] == 0.8 and 0.8 < r["macro_f1"] < 0.85


def test_detection_ap_and_small():
    gts = [
        np.array([[0, 0, 100, 100, 0], [200, 200, 220, 220, 1]], np.float32),
        np.array([[10, 10, 60, 60, 0]], np.float32),
    ]
    preds = [
        np.array(
            [[2, 2, 98, 98, 0.9, 0], [201, 199, 221, 219, 0.8, 1], [300, 300, 340, 340, 0.3, 1]],
            np.float32,
        ),
        np.array([[100, 100, 150, 150, 0.95, 0]], np.float32),
    ]  # noto'g'ri joy
    r = detection_ap(preds, gts, 3)
    assert r["ap50"][2] is None  # bu sinf haqiqiy ramkasi yo'q
    assert r["ap50"][1] == 1.0  # kichik obyekt topildi, soxta pastroq ballda
    assert r["ap50"][0] == 0.25  # eng yuqori ballli bashorat soxta: AP = 0.5 * 0.5
    assert r["map50_small"] == 1.0
    assert detection_ap([np.zeros((0, 6))], [gts[0]], 2)["map50"] == 0.0


def test_reid_metrics_with_distractors():
    g = np.eye(4, dtype=np.float32)
    q = np.array([[1, 0.1, 0, 0], [0, 0, 0.9, 0.5], [0.5, 0.5, 0.5, 0.5]], np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    r = reid_metrics(q, [1, 3, 9], g, [1, 2, 3, 4], link_thr=None)
    assert r["queries"] == 2 and r["distractors"] == 1 and r["rank1"] == 1.0
    assert r["link_acc"] == round(2 / 3, 4)  # chegara yo'q: begona ham bog'lanib qoladi
    thr, acc = best_link_threshold(q, [1, 3, 9], g, [1, 2, 3, 4])
    assert acc == 1.0 and 0.5 < thr <= 0.88
