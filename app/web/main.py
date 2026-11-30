"""`web` jarayoni: FastAPI API va yig'ilgan React panelini berish.

Ishga tushirish:  uv run uvicorn app.web.main:app --host 0.0.0.0 --port 8800
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.config import get_settings
from app.storage.bootstrap import ensure_default_admin, seed_cameras
from app.storage.db import SessionLocal
from app.web.deps import api_guard
from app.web.routes import (
    accuracy,
    auth,
    cameras,
    dashboard,
    floorplan,
    labeling,
    live,
    persons,
    schedule,
    sessions,
    settings,
    staged,
    users,
)

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        with SessionLocal() as db:
            ensure_default_admin(db)
            seed_cameras(db, get_settings())
    except Exception as e:  # noqa: BLE001 - baza yo'q bo'lsa ham panel ochilsin
        logger.error("Boshlang'ich yozuvlarni yaratib bo'lmadi: {}", e)
    yield


def protected_router() -> APIRouter:
    """Barcha himoyalangan endpointlar shu routerga ulanadi (T1.7)."""
    r = APIRouter(dependencies=[Depends(api_guard)])
    r.include_router(auth.router)
    r.include_router(users.router)
    r.include_router(cameras.router)
    r.include_router(floorplan.router)
    r.include_router(schedule.router)
    r.include_router(settings.router)
    r.include_router(persons.router)
    r.include_router(live.router)
    r.include_router(sessions.router)
    r.include_router(dashboard.router)
    r.include_router(staged.router)
    r.include_router(accuracy.router)
    r.include_router(labeling.router)
    return r


def create_app(serve_frontend: bool = True) -> FastAPI:
    app = FastAPI(title="Kassa nazorati", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)
    app.include_router(auth.public)
    app.include_router(protected_router())

    @app.get("/api/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    if serve_frontend:
        _mount_frontend(app)
    return app


def _mount_frontend(app: FastAPI) -> None:
    assets = FRONTEND_DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        # Har qanday sahifa URL'i to'g'ridan-to'g'ri ochilishi uchun index.html qaytariladi
        if path.startswith("api/"):
            raise HTTPException(404)
        f = (FRONTEND_DIST / path).resolve()
        if path and f.is_file() and FRONTEND_DIST in f.parents:
            return FileResponse(f)
        index = FRONTEND_DIST / "index.html"
        if not index.is_file():
            raise HTTPException(503, "Frontend yig'ilmagan: cd frontend && npm run build")
        return FileResponse(index)


app = create_app()
