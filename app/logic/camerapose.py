"""Kamera modeli bo'yicha kalibrovka: joy, balandlik, burchaklar, ko'rish burchagi, linza egriligi.

Nuqtalarni juftlab bosish o'rniga: kamera chizmadagi joyida turadi, foydalanuvchi burchaklarni
surib kadr ustidagi chizma (pol to'ri, xona, eshik, stol) haqiqiy chiziqlarga mos tushguncha
moslaydi. Bir nechta nuqta juftligi berilsa burchaklar avtomatik aniqlashtiriladi (`fit`).
Bitta modeldan har qanday balandlikdagi tekislik (pol, stol) homografiyasi chiqadi.

Koordinatalar: chizma x o'ngga, y pastga (metr), z yuqoriga. `yaw` chizmadagi kabi (0 = +x,
90 = +y). `pitch` pastga egilish (0 = gorizontal, 90 = tik pastga). `roll` qiyshayish.
Kadr koordinatalari nisbiy (0..1), linza egriligi `k1` (radial, kadr balandligiga nisbatan).
Frontend (`frontend/src/lib/camerapose.ts`) xuddi shu formulalarni ishlatadi.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field


class Pose(BaseModel):
    x: float
    y: float
    height: float = Field(default=2.7, gt=0.2, le=10)
    yaw: float = 0.0
    pitch: float = Field(default=35.0, ge=-10, le=90)
    roll: float = Field(default=0.0, ge=-45, le=45)
    hfov: float = Field(default=100.0, ge=20, le=170)
    k1: float = Field(default=0.0, ge=-0.8, le=0.8)
    aspect: float = Field(default=16 / 9, gt=0.3, le=4)  # kadr eni / bo'yi


def axes(p: Pose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(o'ng, past, old) birlik vektorlari dunyo koordinatalarida."""
    ya, pi, ro = map(math.radians, (p.yaw, p.pitch, p.roll))
    f = np.array([math.cos(pi) * math.cos(ya), math.cos(pi) * math.sin(ya), -math.sin(pi)])
    up = np.array([0.0, 0.0, 1.0])
    r = np.cross(up, f)  # chizmada y pastga: kameraning o'ng tomoni up x old
    n = np.linalg.norm(r)
    r = r / n if n > 1e-9 else np.array([-math.sin(ya), math.cos(ya), 0.0])
    d = np.cross(r, f)
    c, s = math.cos(ro), math.sin(ro)
    r, d = c * r + s * d, -s * r + c * d
    return r, d, f


def intrinsics(p: Pose) -> tuple[float, float]:
    fx = 0.5 / math.tan(math.radians(p.hfov) / 2)
    return fx, fx * p.aspect


def distort(p: Pose, uv: np.ndarray) -> np.ndarray:
    """Ideal (pinhole) -> haqiqiy kadr (radial egrilik)."""
    if not p.k1:
        return uv
    d = (uv - 0.5) * [p.aspect, 1.0]
    r2 = (d**2).sum(axis=-1, keepdims=True)
    return 0.5 + d * (1 + p.k1 * r2) / [p.aspect, 1.0]


def undistort(p: Pose, uv: np.ndarray, iters: int = 8) -> np.ndarray:
    """Haqiqiy kadr -> ideal (teskari, iteratsiya bilan)."""
    uv = np.asarray(uv, np.float64)
    if not p.k1:
        return uv
    target = (uv - 0.5) * [p.aspect, 1.0]
    x = target.copy()
    for _ in range(iters):
        r2 = (x**2).sum(axis=-1, keepdims=True)
        x = target / (1 + p.k1 * r2)
    return 0.5 + x / [p.aspect, 1.0]


def project(p: Pose, pts: np.ndarray) -> np.ndarray:
    """Dunyo nuqtalari (N, 3) -> kadr (N, 2), kamera ortidagilar NaN."""
    r, d, f = axes(p)
    v = np.asarray(pts, np.float64) - [p.x, p.y, p.height]
    zc = v @ f
    fx, fy = intrinsics(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([0.5 + fx * (v @ r) / zc, 0.5 + fy * (v @ d) / zc], axis=-1)
    uv[zc <= 1e-6] = np.nan
    return distort(p, uv)


def plane_to_image(p: Pose, z: float = 0.0) -> np.ndarray:
    """Tekislik (balandligi z) -> ideal kadr homografiyasi (3x3)."""
    r, d, f = axes(p)
    fx, fy = intrinsics(p)
    K = np.array([[fx, 0, 0.5], [0, fy, 0.5], [0, 0, 1.0]])
    t = np.array([0.0, 0.0, z]) - [p.x, p.y, p.height]
    R = np.stack([r, d, f])
    M = R @ np.column_stack([[1.0, 0, 0], [0, 1.0, 0], t])
    return K @ M


def homography(p: Pose, z: float = 0.0) -> np.ndarray:
    """Ideal (egrilik tuzatilgan) kadr -> tekislik (metr): saqlanadigan homografiya."""
    H = np.linalg.inv(plane_to_image(p, z))
    return H / H[2, 2]


def image_to_plane(p: Pose, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
    u = undistort(p, np.atleast_2d(uv))
    H = homography(p, z)
    q = np.hstack([u, np.ones((len(u), 1))]) @ H.T
    return q[:, :2] / q[:, 2:3]


FREE_DEFAULT = ("yaw", "pitch", "roll", "hfov")


def fit(p: Pose, image_pts: np.ndarray, plan_pts: np.ndarray, z: float = 0.0,
        free: tuple[str, ...] = FREE_DEFAULT) -> tuple[Pose, dict]:  # fmt: skip
    """Nuqta juftliklari bo'yicha erkin parametrlarni aniqlashtirish (kadrdagi xato kichraysin).
    Parametrlar soni nuqtalar (2 x n) dan oshmasligi kerak."""
    from scipy.optimize import least_squares

    image_pts = np.asarray(image_pts, np.float64)
    plan_pts = np.asarray(plan_pts, np.float64)
    if plan_pts.shape[1] == 3:  # har nuqtaning o'z balandligi (masalan stol yuzasi)
        world = plan_pts
    else:
        world = np.column_stack([plan_pts, np.full(len(plan_pts), z)])
    free = tuple(f for f in free if f in Pose.model_fields)
    if 2 * len(image_pts) < len(free):
        raise ValueError(
            f"{len(free)} ta parametr uchun kamida {math.ceil(len(free) / 2)} nuqta kerak"
        )
    base = p.model_dump()
    lo = {"pitch": -10, "roll": -45, "hfov": 20, "k1": -0.8, "height": 0.5, "yaw": -720}
    hi = {"pitch": 90, "roll": 45, "hfov": 170, "k1": 0.8, "height": 10, "yaw": 720}

    def make(x):
        return Pose(**{**base, **dict(zip(free, x, strict=True))})

    def resid(x):
        e = project(make(x), world) - image_pts
        e = np.where(np.isfinite(e), e, 1.0)  # kamera ortida: katta xato
        return (e * [p.aspect, 1.0]).ravel()

    x0 = [base[f] for f in free]
    bounds = ([lo.get(f, -1e3) for f in free], [hi.get(f, 1e3) for f in free])
    x0 = [min(max(v, a), b) for v, a, b in zip(x0, *bounds, strict=True)]
    res = least_squares(resid, x0, bounds=bounds, loss="soft_l1", f_scale=0.02)
    best = make(res.x)
    err_m = np.array(
        [
            np.linalg.norm(
                image_to_plane(best, image_pts[i : i + 1], world[i, 2])[0] - world[i, :2]
            )
            for i in range(len(world))
        ]
    )
    px = np.abs(resid(res.x)).reshape(-1, 2)
    return best, {
        "error_m": round(float(np.mean(err_m)), 4),
        "max_error_m": round(float(np.max(err_m)), 4),
        "per_point_m": [round(float(e), 4) for e in err_m],
        "image_error": round(float(np.linalg.norm(px, axis=1).mean()), 4),  # kadr bo'yiga nisbatan
        "free": list(free),
    }
