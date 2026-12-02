"""Hands of the people in a kassa perception record (65 kept RTMW points: body 0..22, left hand 23..43, right hand
44..64): where each hand is, how big the person looks, and the nearest hands of two people. Pure."""

from __future__ import annotations

import math

LEFT = range(23, 44)
RIGHT = range(44, 65)
WRISTS = {"left": 9, "right": 10}
SHOULDERS = (5, 6)
POINT_SCORE = 0.3
# A hand needs this many sure points of its 21 to be placed by them; else its wrist stands for it.
MIN_POINTS = 5


def hand_points(person: dict) -> list[tuple[str, float, float]]:
    """Each hand seen: (`left` | `right`, x, y) at the middle of its sure points, or at its wrist."""
    points = person.get("kp")
    if points is None:
        points = []
    found = []
    for name, indexes in (("left", LEFT), ("right", RIGHT)):
        sure = [
            points[index]
            for index in indexes
            if index < len(points) and points[index][2] >= POINT_SCORE
        ]
        if len(sure) >= MIN_POINTS:
            found.append(
                (name, sum(p[0] for p in sure) / len(sure), sum(p[1] for p in sure) / len(sure))
            )
            continue
        wrist = WRISTS[name]
        if wrist < len(points) and points[wrist][2] >= POINT_SCORE:
            found.append((name, points[wrist][0], points[wrist][1]))
    return found


def person_scale(person: dict) -> float:
    """How big the person looks (px): their shoulder width when both shoulders are seen, else a quarter of their
    box's height."""
    points = person.get("kp")
    if points is None:
        points = []
    if all(index < len(points) and points[index][2] >= POINT_SCORE for index in SHOULDERS):
        width = math.dist(points[SHOULDERS[0]][:2], points[SHOULDERS[1]][:2])
        if width > 1.0:
            return width
    x1, y1, x2, y2 = person["box"]
    return max(1.0, (y2 - y1) * 0.25)


def closest_hands(a: dict, b: dict) -> tuple[float, str, str, tuple[float, float]] | None:
    """The nearest pair of a hand of `a` and a hand of `b`: distance (px), which hands, and the point between them."""
    best = None
    for mine, ax, ay in hand_points(a):
        for theirs, bx, by in hand_points(b):
            distance = math.hypot(ax - bx, ay - by)
            if best is None or distance < best[0]:
                best = (distance, mine, theirs, ((ax + bx) / 2, (ay + by) / 2))
    return best
