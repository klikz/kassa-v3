"""Kassa dvigateli sozlamalari va kamera zonalari.

Bitta kassa = stol va unga qaragan ikki kamera ("tomon"): `cashier` (kassirga qaragan) va
`customer` (mijozga qaragan). Kassalar `cameras.till` va rolidan o'zi hosil bo'ladi, zonalar
kalibrovkadan (`zones`: `desk`, `customer_side`, `cashier_side`; qo'lda chizilgani ustun).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field
from shapely.geometry import Polygon

SETTINGS_KEY = "desk_engine"
PINS_KEY = "kassa3:recorder_pins"  # recorder o'chirmaydigan oraliqlar (desk yozadi)
SIDES = ("cashier", "customer")
# chizmadagi zona -> dvigateldagi nomi
ZONE_NAMES = {"desk": "desk", "customer_side": "customer", "cashier_side": "cashier"}


class DeskSettings(BaseModel):
    fps: float = Field(default=10.0, ge=2, le=25)  # perception log tezligi
    general_fps: float = Field(default=2.0, ge=0.2, le=10)  # umumiy kamera (kirish va chiqish)
    log_keep_days: int = Field(default=14, ge=1, le=90)
    # mijoz kassa oldida shuncha tursa sessiya ochiladi (qo'l uchrashuvi bo'lsa darhol)
    customer_min_s: float = Field(default=3.0, ge=0.5, le=60)
    leave_s: float = Field(default=20.0, ge=1, le=600)  # shuncha ko'rinmasa yopiladi
    return_s: float = Field(default=120.0, ge=1, le=3600)  # shu ichida qaytsa davom etadi
    min_session_s: float = Field(default=8.0, ge=0, le=600)  # hodisasiz qisqa turish tashlanadi
    customer_min_height: float = Field(default=0.35, ge=0, le=1)  # pol joyi noma'lum bo'lsa
    customer_near_m: float = Field(default=1.2, ge=0.1, le=5)  # stol chetidan shuncha yaqin: mijoz
    # mijoz kamerasida mijoz stol chetidan shundan uzoq bo'lsa stoldagi narsaga qo'li yetmaydi
    customer_reach_m: float = Field(default=0.8, ge=0.2, le=3)
    contact_ratio: float = Field(default=0.35, gt=0, le=2)  # qo'llar masofasi / yelka eni
    meet_min_s: float = Field(default=0.15, ge=0, le=5)
    meet_gap_s: float = Field(default=0.5, ge=0.05, le=5)
    preroll_s: float = Field(default=10.0, ge=0, le=60)  # sessiya ochilishidan oldingi yozuvlar
    cross_margin: float = Field(default=0.04, ge=0, le=0.5)
    cross_ratio: float = Field(default=0.5, ge=0, le=1)
    cross_min_s: float = Field(default=0.4, ge=0, le=5)
    stranger_s: float = Field(default=30.0, ge=1, le=3600)  # xodim bo'lmagan odam kassir joyida


def zone_polygons(config: dict[str, Any], side: str, width: int, height: int) -> dict[str, Polygon]:
    """Kamera zonalari, `width` x `height` kadr pikselida."""
    zones = (config.get("zones") or {}).get(side) or {}
    return {
        key: Polygon([(x * width, y * height) for x, y in points])
        for key, points in zones.items()
        if points is not None and len(points) >= 3
    }
