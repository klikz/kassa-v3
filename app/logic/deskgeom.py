"""Stol geometriyasi (kadrga nisbiy): o'rta chiziq va kassir yarmi.

Zonalar kalibrovkadan (`desk`, `desk_divider`, `cashier_side`, `customer_side`); stol qo'lda
chizilgan bo'lsa o'rta chiziq shundan hisoblanadi."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.logic.sessions import point_in_poly

DESK_EXPAND = 0.08  # qo'l stol chetidan shuncha chiqsa ham stol ustida


def side_of(p: np.ndarray, line: np.ndarray) -> float:
    """Chiziqqa nisbatan ishora bilan masofa (kadr ulushi)."""
    a, b = line[0], line[1]
    d = b - a
    n = np.linalg.norm(d) + 1e-9
    return float((d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / n)


def expand(poly: np.ndarray, k: float) -> np.ndarray:
    c = poly.mean(axis=0)
    return c + (poly - c) * (1 + k)


def derive_divider(desk: np.ndarray, cashier_ref: np.ndarray | None) -> np.ndarray | None:
    """To'rtburchak stolning o'rta chizig'i: kassirga qaragan qirra va qarama-qarshi qirra
    o'rtasidan, ularga parallel. Kassir tomoni noma'lum bo'lsa uzun qirralarga parallel."""
    if len(desk) != 4:
        return None
    edges = [(desk[i], desk[(i + 1) % 4]) for i in range(4)]
    mids = [(a + b) / 2 for a, b in edges]
    if cashier_ref is not None:
        k = int(np.argmin([np.linalg.norm(m - cashier_ref) for m in mids]))
    else:
        k = int(np.argmax([np.linalg.norm(b - a) for a, b in edges]))
    # kassir qirrasi k, qarama-qarshisi k+2; o'rta chiziq qolgan ikki qirra o'rtalari orqali
    return np.array([mids[(k + 1) % 4], mids[(k + 3) % 4]])


@dataclass
class DeskGeometry:
    desk: np.ndarray  # (N, 2) stol yuzasi
    divider: np.ndarray | None  # (2, 2) stol o'rtasi
    cashier_side: np.ndarray | None  # pol: kassir turadigan joy
    customer_side: np.ndarray | None
    cashier_sign: float = 1.0  # divider'ning qaysi tomoni kassirniki

    @classmethod
    def from_zones(cls, zones: list[dict[str, Any]]) -> DeskGeometry | None:
        get = {z["purpose"]: np.asarray(z["points"], np.float64) for z in zones}
        auto = {z["purpose"]: z.get("auto", True) for z in zones}
        if "desk" not in get:
            return None
        if not auto.get("desk", True) and auto.get("desk_divider", True):
            # stol qo'lda chizilgan, o'rta chiziq avtomatik (pol balandligida) bo'lsa mos
            # kelmaydi: o'rta chiziq qo'lda chizilgan to'rtburchakdan hisoblanadi
            ref = get.get("cashier_side")
            div = derive_divider(get["desk"], ref.mean(0) if ref is not None else None)
            if div is not None:
                get["desk_divider"] = div
        g = cls(get["desk"], get.get("desk_divider"), get.get("cashier_side"),
                get.get("customer_side"))  # fmt: skip
        if g.divider is not None:
            ref = g.cashier_side.mean(0) if g.cashier_side is not None else None
            if ref is None and g.customer_side is not None:
                g.cashier_sign = -np.sign(side_of(g.customer_side.mean(0), g.divider)) or 1.0
            elif ref is not None:
                g.cashier_sign = np.sign(side_of(ref, g.divider)) or 1.0
        return g

    def on_desk(self, p) -> bool:
        return point_in_poly(np.asarray(p, float), expand(self.desk, DESK_EXPAND))

    def cashier_depth(self, p: np.ndarray) -> float:
        """Nuqta stol o'rtasidan kassir tomoniga qancha o'tgan (manfiy: mijoz tomonida)."""
        if self.divider is None:
            return 0.0
        return float(self.cashier_sign * side_of(np.asarray(p, float), self.divider))

    def cashier_share(self, p: np.ndarray) -> float:
        """Nuqta stolning kassir yarmida qayerda: 0 o'rtada, 1 kassir chetida (perspektiva
        hisobga olinadi: chet shu nuqtadan o'rta chiziqqa tik yo'nalishda qidiriladi)."""
        if self.divider is None:
            return 0.0
        p = np.asarray(p, float)
        depth = self.cashier_depth(p)
        if depth <= 0:
            return 0.0
        d = self.divider[1] - self.divider[0]
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        if self.cashier_depth(p + n * 1e-3) < depth:
            n = -n  # kassir tomoniga qaragan normal
        edge = _ray_exit(p, n, self.desk)
        if edge is None:
            return 1.0  # stoldan tashqarida (kengaytirilgan zonada)
        return float(depth / (depth + edge))


def _ray_exit(p: np.ndarray, n: np.ndarray, poly: np.ndarray) -> float | None:
    """`p` dan `n` yo'nalishidagi nur ko'pburchak chegarasini qancha masofada kesadi."""
    best = None
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        den = n[0] * (-e[1]) - n[1] * (-e[0])
        if abs(den) < 1e-12:
            continue
        r = a - p
        t = (r[0] * (-e[1]) - r[1] * (-e[0])) / den
        u = (n[0] * r[1] - n[1] * r[0]) / den
        if t > 1e-9 and -1e-9 <= u <= 1 + 1e-9 and (best is None or t < best):
            best = float(t)
    return best
