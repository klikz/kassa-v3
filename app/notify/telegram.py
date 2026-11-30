"""Telegram: bot token panelda kiritiladi, chatlar bot qo'shilganda o'zi paydo bo'ladi.

- Bot biror guruh/kanal/shaxsiy chatga qo'shilsa, `notifier` `getUpdates` orqali buni ko'radi va
  chatni nomi bilan `telegram_chats` ga `pending` holatda yozadi. Admin panelda ruxsat beradi va
  qaysi hodisalar kelishini tanlaydi. Xabar faqat ruxsat berilgan chatlarga ketadi.
- Navbat PostgreSQL'da (`telegram_queue`). Internet yoki Telegram uzilsa xabar navbatda qoladi va
  keyinroq qayta yuboriladi (15 s dan 10 daqiqagacha). Doimiy xatolar `failed` bo'ladi.

Ishga tushirish:  uv run python -m app.notify.telegram
"""

from __future__ import annotations

import signal
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.storage.models import (
    EventType,
    TelegramChat,
    TelegramChatStatus,
    TelegramMessage,
    TelegramStatus,
)
from app.storage.settings import get_setting, put_setting

SETTINGS_KEY = "telegram"
POLL_KEY = "telegram_poll"
API = "https://api.telegram.org"
MAX_BACKOFF_S = 600
POLL_LOCK = 0x4B415353  # pg advisory lock: bir vaqtda faqat bitta getUpdates
ACTIVE_MEMBER = {"member", "administrator", "creator"}

DEFAULT_EVENT_TYPES = [
    EventType.after_hours.value,
    EventType.desk_take.value,
    EventType.desk_put.value,
    EventType.desk_cross.value,
    EventType.money_transfer.value,
    EventType.camera_offline.value,
    EventType.camera_blocked.value,
    EventType.camera_moved.value,
]


class TelegramSettings(BaseModel):
    enabled: bool = False
    bot_token: str = ""
    bot_id: int | None = None
    bot_username: str = ""
    bot_name: str = ""
    silent_mode: bool = True  # ovozsiz rejim: hodisalar yoziladi, xabar yuborilmaydi
    default_event_types: list[str] = DEFAULT_EVENT_TYPES  # yangi chat uchun boshlang'ich
    panel_url: str = (
        ""  # xabardagi "Panelda ochish" havolasi uchun (masalan http://192.168.0.10:8800)
    )


class PollState(BaseModel):
    offset: int = 0
    bot_id: int | None = None
    last_poll_at: datetime | None = None
    last_error: str | None = None


def load_settings(db: Session) -> TelegramSettings:
    return get_setting(db, SETTINGS_KEY, TelegramSettings)


class PermanentError(Exception):
    pass


class MigratedError(Exception):
    """Guruh supergroup'ga aylandi, chat ID o'zgardi."""

    def __init__(self, new_chat_id: int):
        super().__init__(f"chat {new_chat_id} ga ko'chdi")
        self.new_chat_id = new_chat_id


def _call(
    client: httpx.Client, token: str, method: str, data: dict[str, Any], files: Any = None
) -> Any:
    if not token:
        raise PermanentError("Bot token berilmagan")
    try:
        r = client.post(f"{API}/bot{token}/{method}", data=data, files=files)
    except httpx.HTTPError as e:
        raise ConnectionError(f"Tarmoq xatosi: {type(e).__name__}") from e
    body = r.json() if "json" in r.headers.get("content-type", "") else {}
    if r.status_code == 200 and body.get("ok", True):
        return body.get("result")
    detail = body.get("description", "")
    migrate = (body.get("parameters") or {}).get("migrate_to_chat_id")
    if migrate:
        raise MigratedError(int(migrate))
    if r.status_code in (400, 401, 403, 404):
        raise PermanentError(f"{r.status_code} {detail}".strip())
    raise ConnectionError(f"{r.status_code} {detail}".strip())


def get_me(client: httpx.Client, token: str) -> dict[str, Any]:
    return _call(client, token, "getMe", {})


def send(client: httpx.Client, token: str, chat_id: str, text: str, image: str | None) -> None:
    if not chat_id:
        raise PermanentError("Chat berilmagan")
    if image and Path(image).is_file():
        with open(image, "rb") as f:
            data = {"chat_id": chat_id, "caption": text[:1024], "parse_mode": "HTML"}
            _call(client, token, "sendPhoto", data, files={"photo": f})
    else:
        _call(
            client, token, "sendMessage", {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
        )


# --- Chatlarni aniqlash (getUpdates) ----------------------------------------


def _chat_title(chat: dict[str, Any]) -> str:
    if chat.get("title"):
        return str(chat["title"])
    name = " ".join(x for x in (chat.get("first_name"), chat.get("last_name")) if x)
    return name or (f"@{chat['username']}" if chat.get("username") else str(chat["id"]))


def _who(user: dict[str, Any] | None) -> str:
    if not user:
        return ""
    name = " ".join(x for x in (user.get("first_name"), user.get("last_name")) if x)
    return f"{name} (@{user['username']})" if user.get("username") else name


def _upsert_chat(
    db: Session, cfg: TelegramSettings, chat: dict[str, Any], now: datetime
) -> TelegramChat:
    row = db.scalar(select(TelegramChat).where(TelegramChat.chat_id == int(chat["id"])))
    if row is None:
        row = TelegramChat(
            chat_id=int(chat["id"]),
            bot_id=cfg.bot_id,
            status=TelegramChatStatus.pending,
            event_types=list(cfg.default_event_types),
            send_images=True,
            member_status="member",
            added_by="",
        )
        db.add(row)
        logger.info("Telegram: yangi chat {} ({})", _chat_title(chat), chat["id"])
    row.title = _chat_title(chat)[:256]
    row.kind = str(chat.get("type", ""))
    row.username = chat.get("username")
    row.last_seen_at = now
    return row


def handle_update(db: Session, cfg: TelegramSettings, upd: dict[str, Any]) -> None:
    now = datetime.now(UTC)
    if m := upd.get("my_chat_member"):
        row = _upsert_chat(db, cfg, m["chat"], now)
        status = m.get("new_chat_member", {}).get("status", "member")
        was_out = row.id is None or row.member_status in ("left", "kicked")
        if status in ACTIVE_MEMBER and was_out:
            row.added_by = _who(m.get("from"))[:128]
        row.member_status = status
        return
    msg = upd.get("message") or upd.get("channel_post") or upd.get("edited_message")
    if not msg or "chat" not in msg:
        return
    if new_id := msg.get("migrate_to_chat_id"):
        old = db.scalar(select(TelegramChat).where(TelegramChat.chat_id == int(msg["chat"]["id"])))
        if old and not db.scalar(select(TelegramChat).where(TelegramChat.chat_id == int(new_id))):
            old.chat_id = int(new_id)
            old.kind = "supergroup"
        return
    row = _upsert_chat(db, cfg, msg["chat"], now)
    if msg["chat"].get("type") == "private" and not row.added_by:
        row.added_by = _who(msg.get("from"))[:128]
    if row.member_status in ("left", "kicked"):
        row.member_status = "member"  # xabar kelyapti: bot chatda


def poll_updates(db: Session, client: httpx.Client, timeout: int = 0) -> int:
    """Botga kelgan yangilanishlarni o'qib, chatlar ro'yxatini yangilaydi.

    Bir vaqtda faqat bitta jarayon o'qiydi (pg advisory lock); band bo'lsa -1 qaytaradi.
    """
    cfg = load_settings(db)
    if not cfg.bot_token:
        return 0
    if not db.scalar(text("select pg_try_advisory_xact_lock(:k)"), {"k": POLL_LOCK}):
        return -1
    st = get_setting(db, POLL_KEY, PollState)
    if st.bot_id != cfg.bot_id:  # bot almashdi: offset boshidan
        st = PollState(bot_id=cfg.bot_id)
    data = {
        "offset": st.offset,
        "timeout": timeout,
        "allowed_updates": '["my_chat_member","message","channel_post"]',
    }
    try:
        updates = _call(client, cfg.bot_token, "getUpdates", data) or []
    except (PermanentError, ConnectionError) as e:
        st.last_error = str(e)
        put_setting(db, POLL_KEY, st)
        db.commit()
        raise
    for upd in updates:
        try:
            with db.begin_nested():
                handle_update(db, cfg, upd)
        except Exception as e:  # noqa: BLE001 - bitta buzuq yangilanish navbatni to'xtatmasin
            logger.warning("Telegram yangilanishini o'qib bo'lmadi: {}", e)
        st.offset = max(st.offset, int(upd["update_id"]) + 1)
    st.last_poll_at = datetime.now(UTC)
    st.last_error = None
    put_setting(db, POLL_KEY, st)
    db.commit()
    return len(updates)


# --- Navbat -------------------------------------------------------------------


def target_chats(db: Session, event_type: str | None = None) -> list[TelegramChat]:
    rows = db.scalars(
        select(TelegramChat).where(TelegramChat.status == TelegramChatStatus.approved)
    ).all()
    return [
        c
        for c in rows
        if c.member_status in ACTIVE_MEMBER | {"restricted"}
        and (event_type is None or event_type in (c.event_types or []))
    ]


def enqueue(
    db: Session,
    text: str,
    *,
    image_path: str | None = None,
    event_id: int | None = None,
    event_type: str | None = None,
    chats: list[TelegramChat] | None = None,
    force: bool = False,
) -> list[TelegramMessage]:
    """Xabarni ruxsat berilgan, shu hodisa turini oladigan har bir chat uchun navbatga qo'yadi
    (commit chaqiruvchida). Ovozsiz rejimda yoki o'chiq bo'lsa hech narsa qo'ymaydi."""
    cfg = load_settings(db)
    if not force and (not cfg.enabled or cfg.silent_mode):
        return []
    out = []
    for chat in chats if chats is not None else target_chats(db, event_type):
        msg = TelegramMessage(
            event_id=event_id,
            chat_id=str(chat.chat_id),
            text=text[:4000],
            image_path=image_path if chat.send_images else None,
        )
        db.add(msg)
        out.append(msg)
    return out


def process_queue(db: Session, client: httpx.Client, limit: int = 20) -> dict[str, int]:
    """Navbatdagi vaqti kelgan xabarlarni yuboradi."""
    cfg = load_settings(db)
    now = datetime.now(UTC)
    rows = db.scalars(
        select(TelegramMessage)
        .where(TelegramMessage.status == TelegramStatus.queued, TelegramMessage.next_try_at <= now)
        .order_by(TelegramMessage.id)
        .limit(limit)
        .with_for_update(skip_locked=True)
    ).all()
    stats = {"sent": 0, "retry": 0, "failed": 0}
    for m in rows:
        m.attempts += 1
        chat = (
            db.scalar(select(TelegramChat).where(TelegramChat.chat_id == int(m.chat_id)))
            if m.chat_id and m.chat_id.lstrip("-").isdigit()
            else None
        )
        try:
            send(client, cfg.bot_token, m.chat_id or "", m.text, m.image_path)
            m.status = TelegramStatus.sent
            m.sent_at = datetime.now(UTC)
            m.last_error = None
            if chat:
                chat.last_error = None
            stats["sent"] += 1
        except MigratedError as e:
            m.chat_id = str(e.new_chat_id)
            if chat and not db.scalar(
                select(TelegramChat).where(TelegramChat.chat_id == e.new_chat_id)
            ):
                chat.chat_id = e.new_chat_id
                chat.kind = "supergroup"
            m.last_error = str(e)
            stats["retry"] += 1
        except PermanentError as e:
            m.status = TelegramStatus.failed
            m.last_error = str(e)
            if chat:
                chat.last_error = str(e)[:500]
                if "kicked" in str(e) or "not a member" in str(e):
                    chat.member_status = "kicked"
            stats["failed"] += 1
        except ConnectionError as e:
            delay = min(15 * 2 ** (m.attempts - 1), MAX_BACKOFF_S)
            m.next_try_at = datetime.now(UTC) + timedelta(seconds=delay)
            m.last_error = str(e)
            stats["retry"] += 1
            db.commit()
            break  # tarmoq yo'q: qolganlarini keyingi siklda
        db.commit()
    db.commit()
    return stats


DISK_KEY = "disk_alert"


def check_disk(db: Session, min_ratio: float = 0.10) -> int:
    """Diskda joy kam bo'lsa kuniga bir marta xabar (T7.3)."""
    from datetime import date

    from pydantic import BaseModel

    from app.config import get_settings
    from app.logic.sysmon import disk_stats

    class _St(BaseModel):
        day: str = ""

    d = disk_stats(get_settings().data_dir)
    st = get_setting(db, DISK_KEY, _St)
    today = date.today().isoformat()
    if d["free_ratio"] >= min_ratio or st.day == today:
        return 0
    enqueue(db, f"💾 <b>Diskda joy kam</b>\n{d['free_gb']} GB bo'sh ({d['free_ratio']:.0%}). "
                "Eski yozuvlar avtomatik o'chiriladi, lekin diskni tekshiring.")  # fmt: skip
    put_setting(db, DISK_KEY, _St(day=today))
    return 1


def main() -> None:  # pragma: no cover - systemd orqali ishlaydi
    from app.log import setup_logging
    from app.storage.db import SessionLocal

    setup_logging("notifier")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    last_check = 0.0
    with httpx.Client(timeout=40) as client:
        while not stop.is_set():
            try:
                if time.time() - last_check > 3600:  # aniqlik pasayishi (T6.4), soatda bir
                    from app.logic.accuracy import check_drops

                    last_check = time.time()
                    with SessionLocal() as db:
                        if check_drops(db) + check_disk(db):
                            db.commit()
                with SessionLocal() as db:
                    st = process_queue(db, client)
                if any(st.values()):
                    logger.info("Telegram: {}", st)
                with SessionLocal() as db:
                    poll_updates(db, client, timeout=0)
            except (PermanentError, ConnectionError) as e:
                logger.warning("Telegram: {}", e)
                stop.wait(10)
            except Exception as e:  # noqa: BLE001
                logger.error("notifier xatosi: {}", e)
            stop.wait(3)


if __name__ == "__main__":
    main()
