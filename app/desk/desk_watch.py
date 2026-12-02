"""The desk of a kassa camera, cell by cell: which cells look different from the desk as learnt (something put on it,
something taken off it) and which are under someone's arm, hand or body now (they say nothing then).

The desk polygon's box is cut out and compared with its background by the structure inside each cell
(`scene_change.changed_cells`: brightness, auto-exposure and the infrared switch keep edges where they were, so the
light changes nothing). The background keeps learning in cells that are neither changed nor covered; a thing left
untouched for ABSORB_S becomes part of the desk, and most of it changing at once is learnt anew. No model: who put or took is found by the desk process from the
hands over the cells."""

from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from app.logic.deskwatch import CELL, changed_cells, direction_score

LEARN_RATE = 0.1
# More than this share of the open desk changing in one frame is the camera's light (the infrared switch, a lamp), not
# a thing put down: the desk is learnt anew. At least RESET_MIN_CELLS, so a small desk is not reset by one thing.
RESET_SHARE = 0.3
RESET_MIN_CELLS = 20
ABSORB_S = 300.0
POINT_SCORE = 0.3
ARMS = ((7, 9), (8, 10))  # elbow to wrist
TORSO = (5, 6, 12, 11)  # shoulders and hips, round the body
UPPER = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
)  # head and shoulders: what leans over a desk when the hips are hidden by it
HANDS = (range(23, 44), range(44, 65))
WRISTS = (9, 10)


class DeskWatch:
    def __init__(self, polygon_px, rows: int = 18, cols: int = 32) -> None:
        points = [(float(x), float(y)) for x, y in polygon_px]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        self.box = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
        self.rows, self.cols = rows, cols
        x1, y1, x2, y2 = self.box
        shape = Polygon(points)
        self.cell_w = max(1e-6, (x2 - x1) / cols)
        self.cell_h = max(1e-6, (y2 - y1) / rows)
        self.inside = np.array(
            [
                [
                    shape.contains(
                        Point(x1 + (c + 0.5) * self.cell_w, y1 + (r + 0.5) * self.cell_h)
                    )
                    for c in range(cols)
                ]
                for r in range(rows)
            ]
        )
        self.background: np.ndarray | None = None
        self.changed_since = np.full((rows, cols), np.nan)
        # A reset stays in the results until the camera has written one down (it writes every few frames).
        self.unreported_reset = False

    def _grey(self, frame) -> tuple[np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = self.box
        crop = frame[max(0, y1) : max(y1 + 1, y2), max(0, x1) : max(x1 + 1, x2)]
        small = cv2.resize(crop, (self.cols * CELL, self.rows * CELL), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            clipped = (small.max(axis=2) >= 250) | (small.max(axis=2) <= 8)
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            clipped = (small >= 250) | (small <= 8)
        return cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32), clipped.astype(np.float32)

    def _patch(self, image: np.ndarray, index: int) -> np.ndarray:
        row, col = divmod(int(index), self.cols)
        return image[row * CELL : (row + 1) * CELL, col * CELL : (col + 1) * CELL]

    def _cell(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.box[0]) / self.cell_w, (y - self.box[1]) / self.cell_h

    def covered(self, people: list[dict]) -> np.ndarray:
        """Cells under someone's forearms, hands or body."""
        mask = np.zeros((self.rows, self.cols), np.uint8)
        for person in people:
            points = person.get("kp")
            if points is None:
                points = []

            def sure(index: int):
                if index < len(points) and points[index][2] >= POINT_SCORE:
                    return self._cell(points[index][0], points[index][1])
                return None

            torso = [sure(index) for index in TORSO]
            if all(point is not None for point in torso):
                cv2.fillPoly(
                    mask, [np.array([[round(x), round(y)] for x, y in torso], np.int32)], 1
                )
            upper = [point for point in (sure(index) for index in UPPER) if point is not None]
            if sure(5) is not None and sure(6) is not None and len(upper) >= 3:
                # Head and shoulders, two cells wider all round: the hair and back reach past the points.
                hull = cv2.convexHull(np.array([[round(x), round(y)] for x, y in upper], np.int32))
                body = np.zeros_like(mask)
                cv2.fillPoly(body, [hull], 1)
                mask |= cv2.dilate(body, np.ones((5, 5), np.uint8))
            for elbow, wrist in ARMS:
                a, b = sure(elbow), sure(wrist)
                if a is not None and b is not None:
                    cv2.line(mask, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])), 1, 3)
            for wrist, hand in zip(WRISTS, HANDS):
                seen = [sure(index) for index in hand]
                seen = [point for point in seen if point is not None]
                centre = (
                    (sum(p[0] for p in seen) / len(seen), sum(p[1] for p in seen) / len(seen))
                    if len(seen) >= 5
                    else sure(wrist)
                )
                if centre is None:
                    continue
                cv2.circle(mask, (round(centre[0]), round(centre[1])), 2, 1, -1)
                base = sure(wrist)
                if base is not None:
                    cv2.line(
                        mask,
                        (round(base[0]), round(base[1])),
                        (round(centre[0]), round(centre[1])),
                        1,
                        3,
                    )
        return mask.astype(bool)

    def update(self, t: float, frame, people: list[dict]) -> dict:
        grey, clipped = self._grey(frame)
        covered = self.covered(people) & self.inside
        if self.background is None:
            self.background = grey.copy()
        changed = changed_cells(grey, self.background, clipped) & self.inside & ~covered
        open_cells = int((self.inside & ~covered).sum())
        reset = int(changed.sum()) >= max(RESET_MIN_CELLS, RESET_SHARE * open_cells)
        if reset:
            keep = np.kron(covered, np.ones((CELL, CELL), bool))
            self.background = np.where(keep, self.background, grey)
            self.changed_since[:] = np.nan
            changed = np.zeros_like(changed)
            self.unreported_reset = True
        # Which way each changed cell went: a thing more (above 0) or a thing less (below 0) than the desk as learnt.
        directions = [
            round(direction_score(self._patch(grey, index), self._patch(self.background, index)), 2)
            for index in np.flatnonzero(changed)
        ]
        quiet = ~changed & ~covered
        # Learn the desk where nothing stands and nobody reaches; a thing left long enough becomes part of it.
        self.changed_since = np.where(
            changed, np.where(np.isnan(self.changed_since), t, self.changed_since), np.nan
        )
        absorb = changed & (t - np.nan_to_num(self.changed_since, nan=t) >= ABSORB_S)
        learn = np.kron(quiet, np.ones((CELL, CELL), bool))
        take = np.kron(absorb, np.ones((CELL, CELL), bool))
        self.background = np.where(
            learn, self.background * (1 - LEARN_RATE) + grey * LEARN_RATE, self.background
        )
        self.background = np.where(take, grey, self.background)
        self.changed_since[absorb] = np.nan
        return {
            "box": list(self.box),
            "grid": [self.rows, self.cols],
            "changed": [int(index) for index in np.flatnonzero(changed)],
            "dir": directions,
            "covered": [int(index) for index in np.flatnonzero(covered)],
            **({"reset": True} if self.unreported_reset else {}),
        }

    def reported(self) -> None:
        """The camera wrote the last result down."""
        self.unreported_reset = False
