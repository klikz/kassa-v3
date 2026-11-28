"""Chizma + kalibrovkadan kamera kadridagi zonalarni avtomatik hosil qilish.

Homografiya kadrning nisbiy koordinatalari (0..1) va chizma (metr) orasida saqlanadi.
Pol tekisligi: eshik zonasi, kirish/chiqish chizig'i, kassir va mijoz tomonlari (odam turgan joy).
Stol tekisligi (bo'lmasa pol): stol yuzasi va stol o'rta chizig'i.
Zona kadrdan tashqariga chiqsa kadr chegarasi bo'yicha kesiladi; kamera ortida qolsa tashlanadi.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.logic.floorplan import (
    FloorplanData,
    desk_corners,
    desk_divider,
    desk_sides,
    door_line,
    door_zone,
)

FRAME = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)


def _project(H_img2plan: np.ndarray, plan_pts: np.ndarray) -> np.ndarray | None:
    Hinv = np.linalg.inv(np.asarray(H_img2plan, dtype=np.float64))
    p = np.hstack([plan_pts, np.ones((len(plan_pts), 1))]) @ Hinv.T
    if (p[:, 2] <= 1e-9).any():  # kamera ortida
        return None
    return p[:, :2] / p[:, 2:3]


def _clip_polygon(pts: np.ndarray) -> list[list[float]] | None:
    area, inter = cv2.intersectConvexConvex(pts.astype(np.float32), FRAME)
    if area <= 1e-4 or inter is None or len(inter) < 3:
        return None
    return [[round(float(x), 5), round(float(y), 5)] for x, y in inter.reshape(-1, 2)]


def _clip_line(pts: np.ndarray) -> list[list[float]] | None:
    s = 100000.0  # cv2.clipLine butun sonli piksel bilan ishlaydi
    ok, p1, p2 = cv2.clipLine(
        (0, 0, int(s) + 1, int(s) + 1),
        (int(pts[0, 0] * s), int(pts[0, 1] * s)),
        (int(pts[1, 0] * s), int(pts[1, 1] * s)),
    )
    if not ok or p1 == p2:
        return None
    return [
        [min(1.0, p1[0] / s), min(1.0, p1[1] / s)],
        [min(1.0, p2[0] / s), min(1.0, p2[1] / s)],
    ]


def build(fp: FloorplanData, homographies: dict[str, np.ndarray], till: int | None) -> list[dict]:
    """`homographies`: {"floor": H, "desk": H}. `till`: kamera kassasi (umumiy kamera uchun None,
    unda barcha stollar)."""
    out: list[dict] = []
    floor = homographies.get("floor")
    desk_h = homographies.get("desk", floor)

    def add(name: str, purpose: str, kind: str, H: np.ndarray | None, plan: np.ndarray) -> None:
        if H is None:
            return
        img = _project(H, plan)
        if img is None:
            return
        pts = _clip_line(img) if kind == "line" else _clip_polygon(img)
        if pts:
            out.append({"name": name, "purpose": purpose, "kind": kind, "points": pts})

    for door in fp.doors:
        label = "Mijoz eshigi" if door.kind == "customer" else "Xodim eshigi"
        add(f"{label} ({door.id})", "door", "polygon", floor, door_zone(door, fp.room))
        add(f"Kirish chizig'i ({door.id})", "entry_line", "line", floor, door_line(door, fp.room))
    for d in fp.desks:
        if till is not None and d.till != till:
            continue
        sides = desk_sides(d)
        add(f"{d.till}-kassa stoli", "desk", "polygon", desk_h, desk_corners(d))
        add(f"{d.till}-kassa stol o'rtasi", "desk_divider", "line", desk_h, desk_divider(d))
        add(
            f"{d.till}-kassa: kassir tomoni",
            "cashier_side",
            "polygon",
            floor,
            sides["cashier_side"],
        )
        add(
            f"{d.till}-kassa: mijoz tomoni",
            "customer_side",
            "polygon",
            floor,
            sides["customer_side"],
        )
    return out
