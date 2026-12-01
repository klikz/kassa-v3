"""Stol kataklari: yorug'likka chidamlilik, qo'yish/olish, kassirdan mijozga uzatish."""

import cv2
import numpy as np

from app.logic.deskwatch import DeskCells, DeskWatch

DESK = np.array([[0.3, 0.4], [0.7, 0.4], [0.7, 0.6], [0.3, 0.6]])


def frame(obj: bool, gain: float = 1.0, x: int = 280):
    img = np.full((400, 600, 3), 90, np.uint8)
    cv2.rectangle(img, (180, 160), (420, 240), (110, 110, 110), -1)
    cv2.line(img, (180, 200), (420, 200), (60, 60, 60), 2)  # stol chizig'i (tuzilma)
    if obj:
        for i in range(6):
            cv2.rectangle(img, (x + i * 8, 185), (x + 4 + i * 8, 215), (200, 200, 200), -1)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def test_light_change_is_not_a_change():
    w = DeskWatch(DESK)
    w.update(0.0, frame(False), [])
    for gain in (0.6, 1.4):
        changed, _cov, _reset = w.update(1.0, frame(False, gain), [])
        assert not changed.any()
    changed, *_ = w.update(2.0, frame(True), [])
    assert changed.sum() >= 2  # narsa esa ko'rinadi


def _run(cells, steps, t=0.0):
    out = []
    for img, hands, roles in steps:
        cells.see_hands(t, hands)
        out += cells.step(t, img, [], roles)
        t += 0.1
    return out, t


def test_cashier_puts_customer_takes_is_a_pass():
    cells = DeskCells(DeskWatch(DESK), settle_s=0.3)
    roles = {1: "cashier", 2: "customer"}
    spot = np.array([0.52, 0.5])
    steps = [(frame(False), [], roles)] * 5
    steps += [(frame(False), [(1, spot)], roles)] * 3  # kassir qo'li
    steps += [(frame(True), [], roles)] * 6  # narsa qoldi
    steps += [(frame(True), [(2, spot)], roles)] * 3  # mijoz qo'li
    steps += [(frame(False), [], roles)] * 6  # narsa ketdi
    out, _ = _run(cells, steps)
    assert [(c.kind, c.role) for c in out] == [("desk_put", "cashier"), ("desk_take", "customer")]
    assert out[1].passed_from == "cashier"
    center, box = cells.where(out[1].cells)
    assert 0.4 < center[0] < 0.6 and box[0] < center[0] < box[2]


def test_taking_what_was_on_the_desk_is_a_take():
    cells = DeskCells(DeskWatch(DESK), settle_s=0.3)
    roles = {2: "customer"}
    steps = [(frame(True), [], roles)] * 5  # narsa boshidan stolda (fonda)
    steps += [(frame(True), [(2, np.array([0.52, 0.5]))], roles)] * 3
    steps += [(frame(False), [], roles)] * 6
    out, _ = _run(cells, steps)
    assert [(c.kind, c.role) for c in out] == [("desk_take", "customer")]
    assert out[0].passed_from is None


def test_change_without_hand_is_nobodys():
    cells = DeskCells(DeskWatch(DESK), settle_s=0.3)
    steps = [(frame(False), [], {})] * 5 + [(frame(True), [], {})] * 8
    out, _ = _run(cells, steps)
    assert out == []


def test_direction_score_sign():
    from app.logic.deskwatch import direction_score

    desk = np.full((40, 40), 80, np.float32)
    item = desk.copy()
    item[10:30, 10:30] = 200  # yorqin narsa: qirralar va yoyilish
    assert direction_score(item, desk) > 0.5  # paydo bo'ldi
    assert direction_score(desk, item) < -0.5  # ketdi
    assert abs(direction_score(desk + 20, desk)) < 0.05  # yorug'lik o'zgardi: noaniq
