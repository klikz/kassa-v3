"""Jonli kuzatuv: kamera MJPEG oqimi (belgilar `vision` da chizilgan) va joriy holat.

Kuzatuvchi roli ham ko'radi. MJPEG oqimi `kassa3:live_watch:<kamera>` ni yangilab turadi,
shunda `vision` faqat ko'rilayotgan kameralar uchun kadr tayyorlaydi.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from app.storage.models import Camera
from app.vision.live import FRAME, WATCH
from app.web.deps import CurrentUser, Db
from app.web.security import get_redis, get_redis_bytes

router = APIRouter(prefix="/api/live", tags=["live"])

BOUNDARY = "kassaframe"
MAX_STREAM_S = 3600  # bitta oqim eng ko'pi 1 soat (brauzer qayta ulanadi)
IDLE_PING_S = 2.0  # kadr kelmasa ham yozib turiladi: uzilgan brauzer shunda aniqlanadi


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


def _frames(camera_id: str) -> Iterator[bytes]:
    r = get_redis_bytes()
    last = None
    last_watch = 0.0
    start = time.monotonic()
    sent = start
    while time.monotonic() - start < MAX_STREAM_S:
        now = time.monotonic()
        if now - last_watch > 1.0:
            r.set(WATCH + camera_id, "1", ex=5)
            last_watch = now
        jpg = r.get(FRAME + camera_id)
        if jpg and jpg != last:
            last, sent = jpg, now
            yield (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                   f"Content-Length: {len(jpg)}\r\n\r\n").encode() + jpg + b"\r\n"  # fmt: skip
        elif now - sent > IDLE_PING_S:
            sent = now
            yield b"\r\n"  # qismlar orasidagi bo'sh qator: multipart uchun zararsiz
        time.sleep(0.04)


@router.get("/{camera_id}/mjpeg")
def mjpeg(camera_id: str, _: CurrentUser, db: Db) -> StreamingResponse:
    if db.get(Camera, camera_id) is None:
        raise HTTPException(404, "Kamera topilmadi")
    db.close()  # oqim soatlab davom etadi: baza ulanishi band turmasin
    return StreamingResponse(
        _frames(camera_id),
        media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
