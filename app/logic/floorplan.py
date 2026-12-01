"""Xona chizmasi: ma'lumot modeli, kamera qamrovi va bo'sh joylar.

Koordinatalar metrda, (0, 0) xonaning chap yuqori burchagi, x o'ngga, y pastga.
Kamera yo'nalishi (yaw) gradusda: 0 = +x (o'ngga), 90 = +y (pastga), soat mili bo'yicha.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator


class Room(BaseModel):
    width: float = Field(gt=0, le=100)
    height: float = Field(gt=0, le=100)


class Column(BaseModel):
    x: float
    y: float
    w: float = Field(gt=0)
    h: float = Field(gt=0)


class Wall(BaseModel):
    """Ichki devor yoki to'siq (kesma)."""

    x1: float
    y1: float
    x2: float
    y2: float


class Door(BaseModel):
    id: str
    kind: Literal["customer", "staff"] = "customer"
    x1: float
    y1: float
    x2: float
    y2: float
    depth: float = Field(default=1.0, gt=0, le=5)  # eshik zonasining xona ichiga chuqurligi


class Desk(BaseModel):
    id: str
    till: int = Field(ge=1)
    x: float  # markaz
    y: float
    w: float = Field(gt=0)  # uzunligi (kassir va mijoz tomonlari bo'ylab)
    h: float = Field(gt=0)  # eni (kassir tomonidan mijoz tomonigacha)
    rotation: float = 0.0  # gradus
    height: float = Field(default=0.75, gt=0, le=2)  # stol yuzasi balandligi
    cashier_side: Literal["top", "bottom"] = "top"  # aylantirilmagan holatda kassir qaysi tomonda
    side_depth: float = Field(default=0.8, gt=0, le=3)  # kassir/mijoz tomoni zonasi chuqurligi


class CameraPlacement(BaseModel):
    camera_id: str
    x: float
    y: float
    height: float = Field(default=2.7, gt=0, le=10)
    yaw: float = 0.0
    fov: float = Field(default=90.0, gt=5, le=180)  # gorizontal ko'rish burchagi
    range: float = Field(default=8.0, gt=0.5, le=50)  # odamni ishonchli ko'radigan masofa
    # kalibrovkadan chiqqan to'liq kamera modeli (`camerapose.Pose`: x, y, height, yaw, pitch,
    # roll, hfov, k1, aspect). Yuqoridagi maydonlar chizma va qamrov uchun (tahrirlanadi), bu esa
    # kadr -> chizma hisobi uchun: linza egriligini tuzatadi va istalgan balandlikdagi tekislikka
    # o'tkazadi (o'tirgan odamning yelkasi, stol yuzasi). `tools/calibrate_room` yozadi.
    model: dict[str, float] | None = None


class FloorplanData(BaseModel):
    room: Room
    walls: list[Wall] = []
    columns: list[Column] = []
    doors: list[Door] = []
    desks: list[Desk] = []
    cameras: list[CameraPlacement] = []

    @model_validator(mode="after")
    def _unique_ids(self) -> FloorplanData:
        for name, items in (("eshik", self.doors), ("stol", self.desks)):
            ids = [i.id for i in items]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{name} ID'lari takrorlanmasin")
        cams = [c.camera_id for c in self.cameras]
        if len(cams) != len(set(cams)):
            raise ValueError("Bitta kamera chizmada bir marta joylashtiriladi")
        return self


# --- Geometriya --------------------------------------------------------------


def desk_corners(d: Desk) -> np.ndarray:
    """Stol to'rtburchagi (4x2), tartib: chap-yuqori, o'ng-yuqori, o'ng-past, chap-past."""
    hw, hh = d.w / 2, d.h / 2
    local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    return _transform(local, d)


def _transform(local: np.ndarray, d: Desk) -> np.ndarray:
    a = math.radians(d.rotation)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return local @ rot.T + np.array([d.x, d.y])


def desk_sides(d: Desk) -> dict[str, np.ndarray]:
    """Kassir va mijoz tomoni zonalari (stol chetidan `side_depth` metr)."""
    hw, hh, s = d.w / 2, d.h / 2, d.side_depth
    top = np.array([[-hw, -hh - s], [hw, -hh - s], [hw, -hh], [-hw, -hh]])
    bottom = np.array([[-hw, hh], [hw, hh], [hw, hh + s], [-hw, hh + s]])
    cashier, customer = (top, bottom) if d.cashier_side == "top" else (bottom, top)
    return {"cashier_side": _transform(cashier, d), "customer_side": _transform(customer, d)}


def desk_side(xy: np.ndarray, desks: list[Desk], margin_m: float = 0.6,
              middle: float = 0.25) -> dict | None:  # fmt: skip
    """Pol nuqtasi qaysi stolning qaysi tomonida: {"till", "side", "edge_m"} yoki None.

    Stol o'qlari bo'yicha: uzunasiga stol chetidan `margin_m` gacha, eniga tomon zonasi
    (`side_depth`) va yana `margin_m` gacha. Stol o'rtasiga juda yaqin (`middle` x eni)
    nuqta noaniq. `edge_m`: stol chetidan masofa (manfiy: stol ustida)."""
    best = None
    for d in desks:
        a = math.radians(d.rotation)
        v = np.asarray(xy, float) - (d.x, d.y)
        lx = v[0] * math.cos(a) + v[1] * math.sin(a)  # stol o'qlarida
        ly = -v[0] * math.sin(a) + v[1] * math.cos(a)
        hw, hh = d.w / 2, d.h / 2
        if abs(lx) > hw + margin_m or abs(ly) < d.h * middle:
            continue
        edge = abs(ly) - hh
        if edge > d.side_depth + margin_m:
            continue
        top = ly < 0
        side = "cashier" if top == (d.cashier_side == "top") else "customer"
        if best is None or edge < best["edge_m"]:
            best = {"till": d.till, "side": side, "edge_m": round(float(edge), 2)}
    return best


def desk_divider(d: Desk) -> np.ndarray:
    """Stolning o'rta chizig'i (kassir va mijoz tomonlarini ajratadi), 2x2."""
    hw = d.w / 2
    return _transform(np.array([[-hw, 0.0], [hw, 0.0]]), d)


def door_zone(door: Door, room: Room) -> np.ndarray:
    """Eshik kesmasidan xona ichiga `depth` metr chuqurlikdagi to'rtburchak."""
    p1, p2 = np.array([door.x1, door.y1]), np.array([door.x2, door.y2])
    v = p2 - p1
    n = np.array([-v[1], v[0]]) / (np.linalg.norm(v) or 1.0)
    mid = (p1 + p2) / 2
    center = np.array([room.width / 2, room.height / 2])
    if np.dot(center - mid, n) < 0:  # normal xona ichiga qarasin
        n = -n
    return np.array([p1, p2, p2 + n * door.depth, p1 + n * door.depth])


def door_line(door: Door, room: Room, offset: float = 0.5) -> np.ndarray:
    """Kirish/chiqish chizig'i: eshikdan `offset` metr ichkarida, eshikka parallel."""
    z = door_zone(door, room)
    k = min(offset, door.depth) / door.depth
    return np.array([z[0] + (z[3] - z[0]) * k, z[1] + (z[2] - z[1]) * k])


def _segments(fp: FloorplanData) -> list[tuple[np.ndarray, np.ndarray]]:
    """Ko'rishni to'sadigan kesmalar: ichki devorlar va ustunlar."""
    segs = [(np.array([w.x1, w.y1]), np.array([w.x2, w.y2])) for w in fp.walls]
    for c in fp.columns:
        pts = [
            np.array(p)
            for p in [(c.x, c.y), (c.x + c.w, c.y), (c.x + c.w, c.y + c.h), (c.x, c.y + c.h)]
        ]
        segs += [(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    return segs


def _blocked(
    a: np.ndarray, pts: np.ndarray, segs: list[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """a nuqtadan pts nuqtalarga ko'rish chizig'i kesmalardan biri bilan kesishadimi (vektorli)."""
    blocked = np.zeros(len(pts), dtype=bool)
    d = pts - a
    for p, q in segs:
        e = q - p
        denom = d[:, 0] * e[1] - d[:, 1] * e[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((p[0] - a[0]) * e[1] - (p[1] - a[1]) * e[0]) / denom
            u = ((p[0] - a[0]) * d[:, 1] - (p[1] - a[1]) * d[:, 0]) / denom
        blocked |= (np.abs(denom) > 1e-12) & (t > 1e-6) & (t < 1 - 1e-6) & (u >= 0) & (u <= 1)
    return blocked


def coverage(fp: FloorplanData, cell: float = 0.25) -> dict:
    """Xona katakchalar bo'yicha: har katakni nechta kamera ko'radi.

    Qaytaradi: katak o'lchami, to'r (qatorlar ro'yxati), ko'rinmaydigan va faqat bitta kamera
    ko'radigan ulush, hamda bo'sh joylar (bog'langan bo'sh katakchalar to'plamlari).
    """
    nx = max(1, math.ceil(fp.room.width / cell))
    ny = max(1, math.ceil(fp.room.height / cell))
    xs = (np.arange(nx) + 0.5) * fp.room.width / nx
    ys = (np.arange(ny) + 0.5) * fp.room.height / ny
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    count = np.zeros(len(pts), dtype=int)
    segs = _segments(fp)
    inside_col = np.zeros(len(pts), dtype=bool)
    for c in fp.columns:
        inside_col |= (
            (pts[:, 0] >= c.x)
            & (pts[:, 0] <= c.x + c.w)
            & (pts[:, 1] >= c.y)
            & (pts[:, 1] <= c.y + c.h)
        )
    per_camera: dict[str, float] = {}
    for cam in fp.cameras:
        a = np.array([cam.x, cam.y])
        d = pts - a
        dist = np.hypot(d[:, 0], d[:, 1])
        ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        diff = (ang - cam.yaw + 180) % 360 - 180
        seen = (dist <= cam.range) & (np.abs(diff) <= cam.fov / 2) & ~inside_col
        if segs:
            seen &= ~_blocked(a, pts, segs)
        count += seen
        per_camera[cam.camera_id] = float(seen.sum() / max(1, (~inside_col).sum()))
    grid = count.reshape(ny, nx)
    floor = ~inside_col.reshape(ny, nx)
    total = int(floor.sum())
    gaps = _gap_regions(grid, floor, fp.room.width / nx, fp.room.height / ny)
    return {
        "cell_w": fp.room.width / nx,
        "cell_h": fp.room.height / ny,
        "grid": grid.tolist(),
        "uncovered_ratio": float(((grid == 0) & floor).sum() / max(1, total)),
        "single_ratio": float(((grid == 1) & floor).sum() / max(1, total)),
        "per_camera": per_camera,
        "gaps": gaps,
    }


def _gap_regions(grid: np.ndarray, floor: np.ndarray, cw: float, ch: float) -> list[dict]:
    """Ko'rinmaydigan katakchalarni bog'langan hududlarga ajratadi (kattasidan boshlab)."""
    ny, nx = grid.shape
    seen = np.zeros_like(grid, dtype=bool)
    regions = []
    for y0 in range(ny):
        for x0 in range(nx):
            if seen[y0, x0] or grid[y0, x0] or not floor[y0, x0]:
                continue
            stack, cells = [(y0, x0)], []
            seen[y0, x0] = True
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if not (0 <= yy < ny and 0 <= xx < nx) or seen[yy, xx]:
                        continue
                    if grid[yy, xx] == 0 and floor[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
            arr = np.array(cells)
            regions.append(
                {
                    "area_m2": round(len(cells) * cw * ch, 2),
                    "x": float(arr[:, 1].min() * cw),
                    "y": float(arr[:, 0].min() * ch),
                    "w": float((arr[:, 1].max() - arr[:, 1].min() + 1) * cw),
                    "h": float((arr[:, 0].max() - arr[:, 0].min() + 1) * ch),
                }
            )
    regions.sort(key=lambda r: -r["area_m2"])
    return [r for r in regions if r["area_m2"] >= 0.25]


def default_plan() -> FloorplanData:
    """Bo'sh boshlang'ich chizma: 1-kassa va uchala kamera (joylari keyin tuzatiladi)."""
    return FloorplanData(
        room=Room(width=8, height=6),
        doors=[Door(id="door-1", x1=3.5, y1=0, x2=4.5, y2=0)],
        desks=[Desk(id="desk-1", till=1, x=2.5, y=3.5, w=1.6, h=0.8)],
        cameras=[
            CameraPlacement(camera_id="cam-general", x=7.8, y=5.8, yaw=-140, fov=110, range=12),
            CameraPlacement(camera_id="cam-k1-customer", x=1.8, y=2.4, yaw=70, fov=90, range=6),
            CameraPlacement(camera_id="cam-k1-cashier", x=3.2, y=4.8, yaw=-110, fov=90, range=6),
        ],
    )
