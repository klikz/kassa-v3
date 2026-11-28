"""Telegram xabarlari: navbat PostgreSQL'da (`telegram_queue`), `notifier` jarayoni yuboradi.

Internet yoki Telegram uzilsa xabar navbatda qoladi va keyinroq qayta yuboriladi
(kutish 15 s dan 10 daqiqagacha oshadi). Doimiy xatolar (masalan noto'g'ri chat) `failed`
holatiga o'tadi.

Ishga tushirish:  uv run python -m app.notify.telegram
"""

from __future__ import annotations

import signal
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.storage.models import EventType, TelegramMessage, TelegramStatus
from app.storage.settings import get_setting

SETTINGS_KEY = "telegram"
API = "https://api.telegram.org"
MAX_BACKOFF_S = 600


class TelegramSettings(BaseModel):
    enabled: bool = False
    bot_token: str = ""  # bo'sh bo'lsa .env dagi TELEGRAM_BOT_TOKEN
    chat_id: str = ""  # bo'sh bo'lsa .env dagi TELEGRAM_CHAT_ID
    send_images: bool = True
    silent_mode: bool = True  # ovozsiz rejim: hodisalar yoziladi, xabar yuborilmaydi
    event_types: list[str] = [
        EventType.after_hours.value,
        EventType.desk_take.value,
        EventType.desk_cross.value,
        EventType.money_transfer.value,
        EventType.camera_offline.value,
        EventType.camera_blocked.value,
        EventType.camera_moved.value,
    ]

    def token(self) -> str:
        return self.bot_token or get_settings().telegram_bot_token.get_secret_value()

    def chat(self) -> str:
        return self.chat_id or get_settings().telegram_chat_id


def load_settings(db: Session) -> TelegramSettings:
    return get_setting(db, SETTINGS_KEY, TelegramSettings)


def enqueue(
    db: Session,
    text: str,
    *,
    image_path: str | None = None,
    event_id: int | None = None,
    event_type: str | None = None,
    force: bool = False,
) -> TelegramMessage | None:
    """Xabarni navbatga qo'yadi (commit chaqiruvchida). Sozlamaga ko'ra yuborilmasa None."""
    cfg = load_settings(db)
    if not force:
        if not cfg.enabled or cfg.silent_mode:
            return None
        if event_type and event_type not in cfg.event_types:
            return None
    msg = TelegramMessage(
        event_id=event_id,
        chat_id=cfg.chat() or None,
        text=text[:4000],
        image_path=image_path if cfg.send_images else None,
    )
    db.add(msg)
    return msg


class PermanentError(Exception):
    pass


def send(client: httpx.Client, token: str, chat_id: str, text: str, image: str | None) -> None:
    if not token or not chat_id:
        raise PermanentError("Bot token yoki chat ID berilmagan")
    try:
        if image and Path(image).is_file():
            with open(image, "rb") as f:
                r = client.post(
                    f"{API}/bot{token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": text[:1024], "parse_mode": "HTML"},
                    files={"photo": f},
                )
        else:
            r = client.post(
                f"{API}/bot{token}/sendMessage",
                data={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            )
    except httpx.HTTPError as e:
        raise ConnectionError(f"Tarmoq xatosi: {type(e).__name__}") from e
    if r.status_code == 200:
        return
    detail = r.json().get("description", "") if "json" in r.headers.get("content-type", "") else ""
    if r.status_code in (400, 401, 403, 404):
        raise PermanentError(f"{r.status_code} {detail}".strip())
    raise ConnectionError(f"{r.status_code} {detail}".strip())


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
        try:
            send(client, cfg.token(), m.chat_id or cfg.chat(), m.text, m.image_path)
            m.status = TelegramStatus.sent
            m.sent_at = datetime.now(UTC)
            m.last_error = None
            stats["sent"] += 1
        except PermanentError as e:
            m.status = TelegramStatus.failed
            m.last_error = str(e)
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


def main() -> None:  # pragma: no cover - systemd orqali ishlaydi
    from app.log import setup_logging
    from app.storage.db import SessionLocal

    setup_logging("notifier")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    with httpx.Client(timeout=20) as client:
        while not stop.is_set():
            try:
                with SessionLocal() as db:
                    st = process_queue(db, client)
                if any(st.values()):
                    logger.info("Telegram: {}", st)
            except Exception as e:  # noqa: BLE001
                logger.error("notifier xatosi: {}", e)
            stop.wait(3)


if __name__ == "__main__":
    main()
