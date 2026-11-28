"""Kamera kadri va chizma orasidagi homografiya (pol yoki stol tekisligi).

Kadrdagi nuqtalar pikselda, chizmadagi nuqtalar metrda. Kamida 4 juft nuqta kerak.
Xato metrda: 5 va undan ko'p nuqtada "bittasini chiqarib" (leave-one-out) baholanadi, chunki
4 nuqtada homografiya har doim aniq mos tushadi va xatoni ko'rsatmaydi.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HomographyResult:
    H: np.ndarray  # 3x3, kadr (px) -> chizma (m)
    error_m: float  # o'rtacha xato, metr
    max_error_m: float
    per_point_m: list[float]
    method: str  # "check", "loo" yoki "fit"


def _fit(img: np.ndarray, plan: np.ndarray) -> np.ndarray:
    if len(img) == 4:
        H = cv2.getPerspectiveTransform(img.astype(np.float32), plan.astype(np.float32))
    else:
        H, _ = cv2.findHomography(img, plan, 0)
    if H is None or not np.isfinite(H).all():
        raise ValueError("Homografiya hisoblanmadi: nuqtalar bir chiziqda yoki takrorlangan")
    return H


def apply(H: np.ndarray, pts: np.ndarray | list) -> np.ndarray:
    """Nuqtalarni (Nx2) homografiya bilan o'tkazadi."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def compute(
    image_points: list | np.ndarray,
    plan_points: list | np.ndarray,
    check_image: list | np.ndarray | None = None,
    check_plan: list | np.ndarray | None = None,
) -> HomographyResult:
    """Tekshiruv nuqtalari (homografiyaga kirmaydigan, chizmada joyi ma'lum) berilsa xato
    shular bo'yicha, aks holda 5+ nuqtada leave-one-out bo'yicha hisoblanadi."""
    img = np.asarray(image_points, dtype=np.float64)
    plan = np.asarray(plan_points, dtype=np.float64)
    if img.shape != plan.shape or img.ndim != 2 or img.shape[1] != 2:
        raise ValueError("Kadr va chizma nuqtalari soni bir xil bo'lishi kerak")
    n = len(img)
    if n < 4:
        raise ValueError("Kamida 4 juft nuqta kerak")
    _check_not_collinear(img)
    _check_not_collinear(plan)
    H = _fit(img, plan)
    if check_image is not None and check_plan is not None and len(check_plan):
        ci = np.asarray(check_image, dtype=np.float64)
        cp = np.asarray(check_plan, dtype=np.float64)
        errs = list(np.linalg.norm(apply(H, ci) - cp, axis=1).astype(float))
        method = "check"
    elif n >= 5:
        errs = []
        for i in range(n):
            mask = np.arange(n) != i
            Hi = _fit(img[mask], plan[mask])
            errs.append(float(np.linalg.norm(apply(Hi, img[i : i + 1])[0] - plan[i])))
        method = "loo"
    else:
        errs = list(np.linalg.norm(apply(H, img) - plan, axis=1).astype(float))
        method = "fit"
    return HomographyResult(H, float(np.mean(errs)), float(np.max(errs)), errs, method)


def _check_not_collinear(pts: np.ndarray) -> None:
    c = pts - pts.mean(axis=0)
    s = np.linalg.svd(c, compute_uv=False)
    if s[0] == 0 or s[1] / s[0] < 1e-3:
        raise ValueError("Nuqtalar bir chiziqda yotmasligi kerak")


def plan_to_image(H: np.ndarray, plan_pts: np.ndarray | list) -> np.ndarray:
    """Chizma (m) -> kadr (px)."""
    return apply(np.linalg.inv(np.asarray(H, dtype=np.float64)), plan_pts)
