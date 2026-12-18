"""Sozlamalar (admin): Telegram bot va chatlar, yuz va kiyim bo'yicha tanish chegaralari."""

from __future__ import annotations

from datetime import datetime

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.desk.config import SETTINGS_KEY as DESK_KEY
from app.desk.config import DeskSettings
from app.logic.appearance import SETTINGS_KEY as APPEARANCE_KEY
from app.logic.appearance import AppearanceSettings
from app.logic.faces import SETTINGS_KEY as FACE_KEY
from app.logic.faces import FaceSettings
from app.logic.sessions import SETTINGS_KEY as SESSIONS_KEY
from app.logic.sessions import SessionSettings
from app.logic.stafftrack import SETTINGS_KEY as STAFF_KEY
from app.logic.stafftrack import StaffSettings
from app.notify.telegram import (
    POLL_KEY,
    SETTINGS_KEY,
    PermanentError,
    PollState,
    TelegramSettings,
    enqueue,
    get_me,
    load_settings,
    poll_updates,
    process_queue,
)
from app.storage.audit import audit
from app.storage.capture import SETTINGS_KEY as CAPTURE_KEY
from app.storage.capture import CaptureSettings
from app.storage.faces import bump_version, load_face_settings
from app.storage.models import TelegramChat, TelegramChatStatus, TelegramMessage
from app.storage.retention import SETTINGS_KEY as RETENTION_KEY
from app.storage.retention import RetentionSettings
from app.storage.settings import get_setting, put_setting
from app.web.deps import AdminUser, CurrentUser, Db
from app.web.security import get_redis

router = APIRouter(prefix="/api/settings", tags=["settings"])


class TelegramOut(BaseModel):
    panel_url: str
    session_feed: bool
    send_video: bool
    event_gap_s: float
    has_token: bool
    bot_username: str
    bot_name: str
    last_poll_at: datetime | None
    poll_error: str | None


class TelegramIn(BaseModel):
    panel_url: str = Field(default="", max_length=200, pattern=r"^(https?://\S+)?$")
    session_feed: bool = True
    send_video: bool = True
    event_gap_s: float = Field(default=120, ge=0, le=3600)


class TokenIn(BaseModel):
    bot_token: str = Field(max_length=128)  # bo'sh = o'chirish


def _client() -> httpx.Client:
    return httpx.Client(timeout=15)


def _out(db: Db, cfg: TelegramSettings) -> TelegramOut:
    st = get_setting(db, POLL_KEY, PollState)
    return TelegramOut(
        panel_url=cfg.panel_url,
        session_feed=cfg.session_feed,
        send_video=cfg.send_video,
        event_gap_s=cfg.event_gap_s,
        has_token=bool(cfg.bot_token),
        bot_username=cfg.bot_username,
        bot_name=cfg.bot_name,
        last_poll_at=st.last_poll_at,
        poll_error=st.last_error,
    )


@router.get("/telegram", response_model=TelegramOut)
def get_telegram(_: CurrentUser, db: Db) -> TelegramOut:
    return _out(db, load_settings(db))


@router.put("/telegram", response_model=TelegramOut)
def put_telegram(body: TelegramIn, p: AdminUser, db: Db) -> TelegramOut:
    cfg = load_settings(db)
    data = body.model_dump(exclude_unset=True)
    new = cfg.model_copy(update=data)
    put_setting(db, SETTINGS_KEY, new)
    audit(db, p.user, "settings_telegram", "settings", SETTINGS_KEY, data)
    db.commit()
    return _out(db, new)


@router.put("/telegram/token", response_model=TelegramOut)
def put_token(body: TokenIn, p: AdminUser, db: Db) -> TelegramOut:
    """Tokenni Telegram'da tekshirib saqlaydi (getMe). Token javobda hech qachon qaytmaydi."""
    cfg = load_settings(db)
    token = body.bot_token.strip()
    if token:
        try:
            with _client() as c:
                me = get_me(c, token)
        except PermanentError as e:
            raise HTTPException(422, f"Token noto'g'ri: {e}") from e
        except ConnectionError as e:
            raise HTTPException(502, f"Telegram bilan bog'lanib bo'lmadi: {e}") from e
        cfg.bot_token = token
        cfg.bot_id = int(me["id"])
        cfg.bot_username = str(me.get("username", ""))
        cfg.bot_name = str(me.get("first_name", ""))
    else:
        cfg.bot_token, cfg.bot_id, cfg.bot_username, cfg.bot_name = "", None, "", ""
    put_setting(db, SETTINGS_KEY, cfg)
    audit(
        db, p.user, "settings_telegram_token", "settings", SETTINGS_KEY,
        {"bot_username": cfg.bot_username, "removed": not token},
    )  # fmt: skip
    db.commit()
    return _out(db, cfg)


# --- Chatlar ------------------------------------------------------------------


class ChatOut(BaseModel):
    id: int
    chat_id: int
    title: str
    kind: str
    username: str | None
    status: TelegramChatStatus
    member_status: str
    active: bool  # bot hali chatda
    added_by: str
    created_at: datetime | None
    last_seen_at: datetime | None
    last_error: str | None


class ChatIn(BaseModel):
    status: TelegramChatStatus | None = None


def _chat_out(c: TelegramChat) -> ChatOut:
    return ChatOut(
        id=c.id,
        chat_id=c.chat_id,
        title=c.title,
        kind=c.kind,
        username=c.username,
        status=c.status,
        member_status=c.member_status,
        active=c.member_status not in ("left", "kicked"),
        added_by=c.added_by,
        created_at=c.created_at,
        last_seen_at=c.last_seen_at,
        last_error=c.last_error,
    )


def _get_chat(db: Db, chat_id: int) -> TelegramChat:
    c = db.get(TelegramChat, chat_id)
    if c is None:
        raise HTTPException(404, "Chat topilmadi")
    return c


@router.get("/telegram/chats", response_model=list[ChatOut])
def list_chats(_: CurrentUser, db: Db) -> list[ChatOut]:
    rows = db.scalars(select(TelegramChat).order_by(TelegramChat.created_at.desc()))
    return [_chat_out(c) for c in rows]


@router.post("/telegram/chats/refresh", response_model=list[ChatOut])
def refresh_chats(_: AdminUser, db: Db) -> list[ChatOut]:
    """Botga kelgan yangilanishlarni hozir o'qiydi (notifier ishlamasa ham chat ko'rinadi)."""
    if not load_settings(db).bot_token:
        raise HTTPException(409, "Avval bot tokenini kiriting")
    try:
        with _client() as c:
            poll_updates(db, c)
    except PermanentError as e:
        raise HTTPException(422, str(e)) from e
    except ConnectionError as e:
        raise HTTPException(502, f"Telegram bilan bog'lanib bo'lmadi: {e}") from e
    return list_chats(_, db)


@router.patch("/telegram/chats/{chat_pk}", response_model=ChatOut)
def update_chat(chat_pk: int, body: ChatIn, p: AdminUser, db: Db) -> ChatOut:
    c = _get_chat(db, chat_pk)
    changes = body.model_dump(exclude_none=True, mode="json")
    if body.status is not None:
        c.status = body.status
        if body.status == TelegramChatStatus.approved:
            c.approved_by_user_id = p.user.id
    audit(db, p.user, "telegram_chat_update", "telegram_chat", c.chat_id,
          {"title": c.title, **changes})  # fmt: skip
    db.commit()
    return _chat_out(c)


@router.delete("/telegram/chats/{chat_pk}", status_code=204)
def delete_chat(chat_pk: int, p: AdminUser, db: Db) -> None:
    """Ro'yxatdan o'chiradi. Bot chatda qolsa, keyingi xabarda yana `pending` bo'lib chiqadi."""
    c = _get_chat(db, chat_pk)
    audit(db, p.user, "telegram_chat_delete", "telegram_chat", c.chat_id, {"title": c.title})
    db.delete(c)
    db.commit()


class TestResult(BaseModel):
    status: str
    error: str | None


@router.post("/telegram/chats/{chat_pk}/test", response_model=TestResult)
def test_chat(chat_pk: int, p: AdminUser, db: Db) -> TestResult:
    c = _get_chat(db, chat_pk)
    if not load_settings(db).bot_token:
        raise HTTPException(409, "Avval bot tokenini kiriting")
    (msg,) = enqueue(
        db, f"✅ Kassa nazorati: sinov xabari ({p.user.username})", chats=[c], force=True
    )
    db.commit()
    with _client() as client:
        process_queue(db, client)
    m = db.get(TelegramMessage, msg.id)
    db.refresh(m)
    return TestResult(status=m.status.value, error=m.last_error)


# --- Yuz bo'yicha tanish ------------------------------------------------------


@router.get("/face", response_model=FaceSettings)
def get_face(_: CurrentUser, db: Db) -> FaceSettings:
    return load_face_settings(db)


@router.put("/face", response_model=FaceSettings)
def put_face(body: FaceSettings, p: AdminUser, db: Db) -> FaceSettings:
    put_setting(db, FACE_KEY, body)
    audit(db, p.user, "settings_face", "settings", FACE_KEY, body.model_dump())
    db.commit()
    bump_version(get_redis())
    return body


# --- Kiyim bo'yicha tanish ----------------------------------------------------


@router.get("/appearance", response_model=AppearanceSettings)
def get_appearance(_: CurrentUser, db: Db) -> AppearanceSettings:
    return get_setting(db, APPEARANCE_KEY, AppearanceSettings)


@router.put("/appearance", response_model=AppearanceSettings)
def put_appearance(body: AppearanceSettings, p: AdminUser, db: Db) -> AppearanceSettings:
    put_setting(db, APPEARANCE_KEY, body)
    audit(db, p.user, "settings_appearance", "settings", APPEARANCE_KEY, body.model_dump())
    db.commit()
    return body


# --- Kassir kuzatuvi (yuzsiz, tana bo'yicha) -----------------------------------


@router.get("/staff", response_model=StaffSettings)
def get_staff(_: CurrentUser, db: Db) -> StaffSettings:
    return get_setting(db, STAFF_KEY, StaffSettings)


@router.put("/staff", response_model=StaffSettings)
def put_staff(body: StaffSettings, p: AdminUser, db: Db) -> StaffSettings:
    put_setting(db, STAFF_KEY, body)
    audit(db, p.user, "settings_staff", "settings", STAFF_KEY, body.model_dump())
    db.commit()
    return body


# --- Kassa dvigateli (sessiya va hodisalar) ---------------------------------------


@router.get("/desk", response_model=DeskSettings)
def get_desk(_: CurrentUser, db: Db) -> DeskSettings:
    return get_setting(db, DESK_KEY, DeskSettings)


@router.put("/desk", response_model=DeskSettings)
def put_desk(body: DeskSettings, p: AdminUser, db: Db) -> DeskSettings:
    """Ochiq sessiyasi bo'lmagan kassada ~20 s ichida kuchga kiradi."""
    put_setting(db, DESK_KEY, body)
    audit(db, p.user, "settings_desk", "settings", DESK_KEY, body.model_dump())
    db.commit()
    return body


# --- Saqlash muddati ----------------------------------------------------------


@router.get("/retention", response_model=RetentionSettings)
def get_retention(_: CurrentUser, db: Db) -> RetentionSettings:
    return get_setting(db, RETENTION_KEY, RetentionSettings)


@router.put("/retention", response_model=RetentionSettings)
def put_retention(body: RetentionSettings, p: AdminUser, db: Db) -> RetentionSettings:
    put_setting(db, RETENTION_KEY, body)
    audit(db, p.user, "settings_retention", "settings", RETENTION_KEY, body.model_dump())
    db.commit()
    return body


# --- Ma'lumot yig'ish va video saqlash ------------------------------------------


@router.get("/capture", response_model=CaptureSettings)
def get_capture(_: CurrentUser, db: Db) -> CaptureSettings:
    return get_setting(db, CAPTURE_KEY, CaptureSettings)


@router.put("/capture", response_model=CaptureSettings)
def put_capture(body: CaptureSettings, p: AdminUser, db: Db) -> CaptureSettings:
    put_setting(db, CAPTURE_KEY, body)
    audit(db, p.user, "settings_capture", "settings", CAPTURE_KEY, body.model_dump())
    db.commit()
    return body


# --- Sessiyalar va kamera salomatligi -------------------------------------------


@router.get("/sessions", response_model=SessionSettings)
def get_sessions_cfg(_: CurrentUser, db: Db) -> SessionSettings:
    return get_setting(db, SESSIONS_KEY, SessionSettings)


@router.put("/sessions", response_model=SessionSettings)
def put_sessions_cfg(body: SessionSettings, p: AdminUser, db: Db) -> SessionSettings:
    put_setting(db, SESSIONS_KEY, body)
    audit(db, p.user, "settings_sessions", "settings", SESSIONS_KEY, body.model_dump())
    db.commit()
    return body


# --- Tahlil kadri o'lchami ------------------------------------------------------


@router.get("/vision")
def get_vision(_: CurrentUser, db: Db) -> dict:
    from app.vision.main import VISION_KEY, VisionSettings

    return get_setting(db, VISION_KEY, VisionSettings).model_dump()


@router.put("/vision")
def put_vision(body: dict, p: AdminUser, db: Db) -> dict:
    """Kameraga xos tahlil kadri eni va kuzatuvchi; `vision` qayta ishga tushganda kuchga kiradi."""
    from app.vision.main import VISION_KEY, VisionSettings
    from app.vision.tracker import TRACKERS

    vs = VisionSettings.model_validate(body)
    bad = {c: w for c, w in vs.widths.items() if w not in (1280, 1920, 2560, 3840)}
    if vs.tracker not in TRACKERS:
        raise HTTPException(422, f"Kuzatuvchi: {', '.join(TRACKERS)}")
    if bad:
        raise HTTPException(422, f"Ruxsat etilgan eni: 1280, 1920, 2560, 3840 ({bad})")
    put_setting(db, VISION_KEY, vs)
    audit(db, p.user, "settings_vision", "settings", VISION_KEY, vs.model_dump())
    db.commit()
    return vs.model_dump()
