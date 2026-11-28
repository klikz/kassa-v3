"""Sozlamalar (admin): Telegram."""

from __future__ import annotations

import httpx
from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.notify.telegram import (
    SETTINGS_KEY,
    TelegramSettings,
    enqueue,
    load_settings,
    process_queue,
)
from app.storage.audit import audit
from app.storage.models import TelegramMessage
from app.storage.settings import put_setting
from app.web.deps import AdminUser, Db

router = APIRouter(prefix="/api/settings", tags=["settings"])


class TelegramOut(BaseModel):
    enabled: bool
    chat_id: str
    send_images: bool
    silent_mode: bool
    event_types: list[str]
    has_token: bool
    token_source: str  # "panel", ".env" yoki ""


class TelegramIn(BaseModel):
    enabled: bool
    chat_id: str = Field(default="", max_length=64)
    send_images: bool = True
    silent_mode: bool = True
    event_types: list[str] = []
    bot_token: str | None = Field(default=None, max_length=128)  # None = o'zgartirmaslik


def _out(cfg: TelegramSettings) -> TelegramOut:
    src = "panel" if cfg.bot_token else (".env" if cfg.token() else "")
    return TelegramOut(
        enabled=cfg.enabled,
        chat_id=cfg.chat_id,
        send_images=cfg.send_images,
        silent_mode=cfg.silent_mode,
        event_types=cfg.event_types,
        has_token=bool(cfg.token()),
        token_source=src,
    )


@router.get("/telegram", response_model=TelegramOut)
def get_telegram(_: AdminUser, db: Db) -> TelegramOut:
    return _out(load_settings(db))


@router.put("/telegram", response_model=TelegramOut)
def put_telegram(body: TelegramIn, p: AdminUser, db: Db) -> TelegramOut:
    cfg = load_settings(db)
    data = body.model_dump(exclude={"bot_token"})
    new = cfg.model_copy(update=data)
    if body.bot_token is not None:
        new.bot_token = body.bot_token.strip()
    put_setting(db, SETTINGS_KEY, new)
    details = {**data, "bot_token_changed": body.bot_token is not None}
    audit(db, p.user, "settings_telegram", "settings", SETTINGS_KEY, details)
    db.commit()
    return _out(new)


class TestResult(BaseModel):
    status: str
    error: str | None


@router.post("/telegram/test", response_model=TestResult)
def test_telegram(p: AdminUser, db: Db) -> TestResult:
    msg = enqueue(db, f"✅ Kassa nazorati: sinov xabari ({p.user.username})", force=True)
    assert msg is not None
    db.commit()
    with httpx.Client(timeout=15) as client:
        process_queue(db, client)
    m = db.get(TelegramMessage, msg.id)
    db.refresh(m)
    return TestResult(status=m.status.value, error=m.last_error)
