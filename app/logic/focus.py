"""Hodisa rasmida e'tibor beriladigan joy: kontur ko'pburchaklari va ularni chizish.

Koordinatalar kadrga nisbiy (0..1). Hodisa turiga qarab:
- qo'l kontakti: ikki odamning bir-biriga eng yaqin qo'llari (bitta kontur);
- kassir tomoniga o'tish: mijozning kassir tomonga eng chuqur kirgan qo'li;
- stoldan olish / stolga qo'yish: stolda o'zgargan joy va unga yaqin mijoz qo'li.
Kontur chizilgan nusxa faqat xabar uchun, asl rasm o'zgarmaydi.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cv2
import numpy as np

ARMS = ((7, 9), (8, 10))  # (tirsak, bilak)
KP_THR = 0.3
HAND_EXT = 0.35  # bilakdan barmoq tomonga (bilak uzunligiga nisbatan)
CONTOUR = (0, 230, 255)  # sariq (BGR)
MIN_SIDE = 0.06  # to'rtburchakning eng kichik tomoni (kadr eni ulushi)
DIM = 0.65  # kontur tashqarisi shuncha qorong'ilashtiriladi


def _arms(kps: np.ndarray, wh: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Ko'rinayotgan qo'llar: (tirsak, qo'l uchi) pikselda."""
    out = []
    for e, w in ARMS:
        if kps[w, 2] < KP_THR:
            continue
        wrist = kps[w, :2] * wh
        elbow = kps[e, :2] * wh if kps[e, 2] >= KP_THR else wrist
        out.append((elbow, wrist + HAND_EXT * (wrist - elbow)))
    return out


def _hull(points: Sequence[tuple[np.ndarray, float]], wh: np.ndarray) -> list[list[float]]:
    """(nuqta, radius) doiralarini qamrovchi to'g'ri to'rtburchak: 4 burchak (nisbiy).
    Juda tor bo'lmasin deb eng kichik tomoni kadr enining `MIN_SIDE` ulushidan kam bo'lmaydi."""
    lo = np.min([p - r for p, r in points], axis=0)
    hi = np.max([p + r for p, r in points], axis=0)
    c, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, MIN_SIDE * wh[0] / 2)
    x1, y1 = np.clip((c - half) / wh, 0, 1)
    x2, y2 = np.clip((c + half) / wh, 0, 1)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _arm_circles(arm, wh: np.ndarray) -> list[tuple[np.ndarray, float]]:
    elbow, tip = arm
    base = 0.022 * wh[0]
    length = float(np.linalg.norm(tip - elbow))
    r = float(np.clip(0.22 * length, base, 2.2 * base))
    mid = elbow + 0.5 * (tip - elbow)  # tirsakni emas, bilak va kaftni qamraydi
    return [(mid, r * 0.8), (tip, r * 1.25)]


def regions(
    kind: str,
    people: Sequence[tuple[int, np.ndarray]],
    frame_wh: tuple[int, int],
    at: Sequence[float] | None = None,
    area: float | None = None,
    desk: np.ndarray | None = None,
    depth: Callable[[np.ndarray], float] | None = None,
) -> list[list[list[float]]]:
    """`people`: (trek, nuqtalar (17,3) nisbiy) - faqat hodisaga aloqadorlar.
    `depth`: nisbiy nuqta stol o'rtasidan kassir tomonga qancha o'tgan."""
    wh = np.asarray(frame_wh, float)
    arms = [(tid, a) for tid, k in people for a in _arms(np.asarray(k, float), wh)]
    if at is not None and kind in ("desk_take", "desk_put"):
        spot = np.asarray(at, float) * wh
        r = 0.045 * wh[0]
        if desk is not None and area:
            desk_px = cv2.contourArea((np.asarray(desk) * wh).astype(np.float32))
            r = float(np.clip(np.sqrt(area * desk_px / np.pi), 0.03 * wh[0], 0.09 * wh[0]))
        out = [_hull([(spot, r)], wh)]
        near = [a for _t, a in arms if np.linalg.norm(a[1] - spot) < 3 * r]
        if near:
            best = min(near, key=lambda a: np.linalg.norm(a[1] - spot))
            out.append(_hull(_arm_circles(best, wh), wh))
        return out
    if kind == "desk_cross" and arms:
        key = (lambda a: depth(a[1][1] / wh)) if depth else (lambda a: a[1][1][1])
        _t, arm = max(arms, key=key)
        return [_hull(_arm_circles(arm, wh), wh)]
    pairs = [(np.linalg.norm(a[1] - b[1]), a, b)
             for i, (ta, a) in enumerate(arms) for tb, b in arms[i + 1 :] if ta != tb]  # fmt: skip
    if pairs:
        _d, a, b = min(pairs, key=lambda x: x[0])
        return [_hull(_arm_circles(a, wh) + _arm_circles(b, wh), wh)]
    return [_hull(_arm_circles(a, wh), wh) for _t, a in arms]


def _boxes(polygons: Sequence, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Har ko'pburchakning o'rab turuvchi to'rtburchagi (piksel): eski, dumaloq konturlar
    bazada qolgan hodisalar ham shu ko'rinishda chiziladi."""
    out = []
    for p in polygons:
        a = np.asarray(p, float) * [w, h]
        if len(a) < 2:
            continue
        x1, y1 = np.floor(a.min(0)).astype(int)
        x2, y2 = np.ceil(a.max(0)).astype(int)
        out.append((int(x1), int(y1), int(max(x2, x1 + 2)), int(max(y2, y1 + 2))))
    return out


def draw(image: np.ndarray, polygons: Sequence) -> np.ndarray:
    """Konturlar: to'rtburchak, ingichka sariq chiziq va qalin burchak belgilari (qora hoshiya
    bilan, har fonda ko'rinadi); to'rtburchak tashqarisi biroz xiralashtiriladi."""
    h, w = image.shape[:2]
    boxes = _boxes(polygons or [], w, h)
    if not boxes:
        return image
    mask = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    out = np.where(mask[..., None] > 0, image, (image * DIM).astype(np.uint8))
    th = max(2, w // 640)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), CONTOUR, th, cv2.LINE_AA)
        ln = max(8, int(min(x2 - x1, y2 - y1) * 0.22))
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x2, y2, -1, -1),
                                 (x1, y2, 1, -1)):  # fmt: skip
            for width, col in ((th * 2 + 3, (0, 0, 0)), (th * 2, CONTOUR)):
                cv2.line(out, (cx, cy), (cx + dx * ln, cy), col, width, cv2.LINE_AA)
                cv2.line(out, (cx, cy), (cx, cy + dy * ln), col, width, cv2.LINE_AA)
    return out
