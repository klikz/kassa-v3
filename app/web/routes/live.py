"""Jonli kuzatuv: kamera kadri (belgilar `vision` da chizilgan) va joriy holat.

Kuzatuvchi roli ham ko'radi. Kadr so'rovi `kassa3:live_watch:<kamera>` ni yangilab turadi,
shunda `vision` faqat ko'rilayotgan kameralar uchun kadr tayyorlaydi.

MJPEG oqimi ishlatilmaydi: u brauzerning bitta saytga ochadigan 6 ta ulanishidan birini doim
band qiladi, yopilmay qolgan oqimlar esa qolgan so'rovlarni (sozlamalar, holat) to'xtatib qo'yardi.
"""

from __future__ import annotations

import json
import time
import zlib
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from sqlalchemy import select

from app.storage.models import Camera
from app.vision.live import FRAME, WATCH
from app.web.deps import CurrentUser, Db
from app.web.security import get_redis, get_redis_bytes

router = APIRouter(prefix="/api/live", tags=["live"])


def _json(raw) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


@router.get("/cameras")
def live_cameras(_: CurrentUser, db: Db) -> list[dict[str, Any]]:
    """Kuzatuvchi uchun ham: faqat nom va rol (manzil va login yo'q)."""
    cams = db.scalars(select(Camera).where(Camera.enabled.is_(True))
                      .order_by(Camera.till.nulls_first(), Camera.id))  # fmt: skip
    return [{"id": c.id, "name": c.name, "role": c.role.value, "till": c.till} for c in cams]


@router.get("/state")
def live_state(_: CurrentUser, db: Db) -> dict[str, Any]:
    """Har kamera: holat va treklar (ism, sessiya, usul); chizmadagi umumiy treklar."""
    r = get_redis()
    cams = [c.id for c in db.scalars(select(Camera).where(Camera.enabled.is_(True))
                                     .order_by(Camera.id))]  # fmt: skip
    keys = ([f"kassa3:vision:{c}" for c in cams] + [f"kassa3:vision_status:{c}" for c in cams]
            + [f"kassa3:cam_health:{c}" for c in cams] + ["kassa3:floor"])  # fmt: skip
    vals = r.mget(keys)
    out = {}
    for i, c in enumerate(cams):
        v = _json(vals[i]) or {}
        fields = ("id", "box", "person", "session", "floor", "app", "seen", "waiting")
        tracks = [{k: t.get(k) for k in fields} for t in v.get("tracks", [])]
        health = _json(vals[2 * len(cams) + i]) or {}
        out[c] = {
            "status": _json(vals[len(cams) + i]), "size": v.get("size"), "ts": v.get("ts"),
            "tracks": tracks, "problems": health.get("active", []),
        }  # fmt: skip
    return {"now": time.time(), "cameras": out, "floor": _json(vals[-1])}


@router.get("/{camera_id}/frame")
def frame(camera_id: str, _: CurrentUser, db: Db, after: str = "") -> Response:
    """Kameraning oxirgi kadri (JPEG). Brauzer navbatma-navbat so'raydi: ulanish band turmaydi.
    `after`: oldingi kadr belgisi (ETag); kadr yangilanmagan bo'lsa 204."""
    if db.get(Camera, camera_id) is None:
        raise HTTPException(404, "Kamera topilmadi")
    r = get_redis_bytes()
    r.set(WATCH + camera_id, "1", ex=5)  # `vision` shu kamera kadrini tayyorlab tursin
    jpg = r.get(FRAME + camera_id)
    tag = f"{zlib.crc32(jpg):08x}" if jpg else ""
    headers = {"Cache-Control": "no-store", "ETag": tag}
    if not jpg or tag == after:
        return Response(status_code=204, headers=headers)
    return Response(jpg, media_type="image/jpeg", headers=headers)
