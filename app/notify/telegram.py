"""Telegram: bot token panelda kiritiladi, chatlar bot qo'shilganda o'zi paydo bo'ladi.

- Bot biror guruh/kanal/shaxsiy chatga qo'shilsa, `notifier` `getUpdates` orqali buni ko'radi va
  chatni nomi bilan `telegram_chats` ga `pending` holatda yozadi. Admin panelda ruxsat beradi va
  qaysi hodisalar kelishini tanlaydi. Xabar faqat ruxsat berilgan chatlarga ketadi.
- Sessiya zanjiri (`app/notify/sessionfeed.py`): har chatda bir vaqtda bitta zanjir, xabarlari
  reply'siz, qat'iy tartibda, videolari bitta albomda; video alohida oqimda tayyorlanadi; har
  chatga daqiqasiga ko'pi bilan `PER_MINUTE` xabar.
- Navbat PostgreSQL'da (`telegram_queue`). Internet yoki Telegram uzilsa xabar navbatda qoladi va
  keyinroq qayta yuboriladi (15 s dan 10 daqiqagacha). Doimiy xatolar `failed` bo'ladi.

Ishga tushirish:  uv run python -m app.notify.telegram
"""

from __future__ import annotations

import json
import signal
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.storage.models import (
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
PER_MINUTE = 20  # Telegram guruh chegarasi
UPLOAD_TIMEOUT_S = 180
ALBUM_MAX = 10  # Telegram albomi chegarasi
ALBUM_BYTES = 49 * 1024 * 1024  # bitta so'rovdagi videolar hajmi
VIDEO_ATTEMPTS = 4  # shuncha urinishdan keyin video o'rniga matn ketadi
POLL_LOCK = 0x4B415353  # pg advisory lock: bir vaqtda faqat bitta getUpdates
ACTIVE_MEMBER = {"member", "administrator", "creator"}


class TelegramSettings(BaseModel):
    bot_token: str = ""
    bot_id: int | None = None
    bot_username: str = ""
    bot_name: str = ""
    panel_url: str = (
        ""  # xabardagi "Panelda ochish" havolasi uchun (masalan http://192.168.0.10:8800)
    )
    session_feed: bool = True  # mijoz sessiyasi zanjiri (session_open oladigan chatlarga)
    send_video: bool = True
    event_gap_s: float = 120  # ketma-ket bir xil hodisalar shu tanaffusgacha birlashtiriladi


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
    extra: dict[str, Any] = {"timeout": UPLOAD_TIMEOUT_S} if files else {}
    try:
        r = client.post(f"{API}/bot{token}/{method}", data=data, files=files, **extra)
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


CAPTION_MAX = 1024


def _album(client: httpx.Client, token: str, base: dict[str, Any], text: str,
           paths: list[str], kind: str = "photo") -> list[int | None]:  # fmt: skip
    """Rasm yoki video albomi, matn birinchisining izohida; izohga sig'masa albomdan keyin
    alohida. Qaytaradi: albomdagi xabarlar raqamlari."""
    caption = text if len(text) <= CAPTION_MAX else ""
    extra = {"supports_streaming": True} if kind == "video" else {}
    media = [{"type": kind, "media": f"attach://p{i}", **extra} for i in range(len(paths))]
    if caption:
        media[0] |= {"caption": caption, "parse_mode": "HTML"}
    handles = [open(p, "rb") for p in paths]  # noqa: SIM115 - quyida yopiladi
    try:
        data = {k: v for k, v in base.items() if k != "parse_mode"} | {"media": json.dumps(media)}
        files = {f"p{i}": h for i, h in enumerate(handles)}
        res = _call(client, token, "sendMediaGroup", data, files=files)
    finally:
        for h in handles:
            h.close()
    if text and not caption:
        _call(client, token, "sendMessage", base | {"text": text[:4096]})
    ids = [r.get("message_id") for r in res] if isinstance(res, list) else []
    return [*ids, *[None] * len(paths)][: len(paths)]


def send(client: httpx.Client, token: str, chat_id: str, text: str, image: str | None,
         video: str | None = None, album: list[str] | None = None) -> int | None:  # fmt: skip
    """Matn, rasm, albom yoki video yuboradi; Telegram xabar raqamini qaytaradi."""
    if not chat_id:
        raise PermanentError("Chat berilmagan")
    base: dict[str, Any] = {"chat_id": chat_id, "parse_mode": "HTML"}
    photos = [p for p in album or [] if Path(p).is_file()]
    if len(photos) > 1:
        return _album(client, token, base, text, photos)[0]
    if photos and len(text) > CAPTION_MAX:  # bitta rasm, matn izohga sig'maydi
        first = send(client, token, chat_id, "", photos[0])
        _call(client, token, "sendMessage", base | {"text": text[:4096]})
        return first
    if photos:
        image = photos[0]
    if video:
        if not Path(video).is_file():
            raise PermanentError("Video fayli topilmadi")
        with open(video, "rb") as f:
            data = base | {"caption": text[:1024], "supports_streaming": True}
            res = _call(client, token, "sendVideo", data, files={"video": f})
    elif image and Path(image).is_file() and len(text) > CAPTION_MAX:
        # matn rasm izohiga sig'maydi: kesilmasin deb alohida xabar
        first = send(client, token, chat_id, "", image)
        _call(client, token, "sendMessage", base | {"text": text[:4096]})
        return first
    elif image and Path(image).is_file():
        with open(image, "rb") as f:
            data = base | ({"caption": text[:1024]} if text else {})
            res = _call(client, token, "sendPhoto", data, files={"photo": f})
    elif not text:
        raise PermanentError("Rasm fayli topilmadi")
    else:
        res = _call(client, token, "sendMessage", base | {"text": text})
    return res.get("message_id") if isinstance(res, dict) else None


def send_videos(client: httpx.Client, token: str, chat_id: str,
                rows: list[TelegramMessage]) -> list[int | None]:  # fmt: skip
    """Bir sessiyaning videolari bitta albomda, izohda har videoga bir qator."""
    tag = f"#s{rows[0].session_id}"
    lines = [m.text.replace(f" · {tag}", "") for m in rows]
    base = {"chat_id": chat_id, "parse_mode": "HTML"}
    return _album(client, token, base, "\n".join([*lines, tag]), [m.media_path for m in rows],
                  kind="video")  # fmt: skip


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


def target_chats(db: Session) -> list[TelegramChat]:
    """Ruxsat berilgan va bot turgan chatlar. Ruxsat bitta: chat hamma xabarni oladi."""
    rows = db.scalars(
        select(TelegramChat).where(TelegramChat.status == TelegramChatStatus.approved)
    ).all()
    return [c for c in rows if c.member_status in ACTIVE_MEMBER | {"restricted"}]


def enqueue(
    db: Session,
    text: str,
    *,
    image_path: str | None = None,
    event_id: int | None = None,
    chats: list[TelegramChat] | None = None,
    force: bool = False,
    delay_s: float = 0,
) -> list[TelegramMessage]:
    """Xabarni ruxsat berilgan har bir chat uchun navbatga qo'yadi
    (commit chaqiruvchida). Xabar yuborish doim yoqilgan (ovozsiz rejim yo'q).
    `delay_s`: rasm kutilayotganda xabar shuncha vaqt kutadi (`backfill_images`)."""
    out = []
    for chat in chats if chats is not None else target_chats(db):
        msg = TelegramMessage(
            event_id=event_id,
            chat_id=str(chat.chat_id),
            text=text[:4000],
            image_path=image_path,
        )
        if delay_s:
            msg.next_try_at = datetime.now(UTC) + timedelta(seconds=delay_s)
        db.add(msg)
        out.append(msg)
    return out


# --- rasm to'ldirish (sessiyasiz hodisalar) -------------------------------------

IMAGE_WAIT_S = 120  # MediaWorker rasmi shuncha vaqt kutiladi, keyin yozuvdan olinadi
IMAGE_DELAY_S = 5  # rasm tayyorlanmagan xabar shuncha vaqt orqaga suriladi


def _grab_event_frame(e: Any, m: TelegramMessage) -> bool:
    """Oxirgi chora: kamera yozuvidan hodisa vaqtidagi kadrni olib, xabarga biriktiradi."""
    from app.capture.recorder import grab_frame
    from app.config import get_settings

    if not e.camera_id:
        return False
    at = e.at if e.ended_at is None else e.at + (e.ended_at - e.at) / 2
    data_dir = get_settings().data_dir
    day = at.astimezone().strftime("%Y-%m-%d")
    out = data_dir / "events" / day / f"tg-{m.id}.jpg"
    try:
        grab_frame(data_dir / "recordings" / e.camera_id, at, out)
    except Exception as exc:  # noqa: BLE001 - yozuv yo'q: xabar rasmsiz ketadi
        logger.debug("yozuvdan kadr olinmadi ({}): {}", e.camera_id, exc)
        return False
    m.image_path = str(out)
    return True


def backfill_images(db: Session) -> int:
    """Rasmsiz alohida xabarlarni to'ldiradi: hodisa rasmi (kontur bilan) bo'lsa - qo'yadi;
    rasm hali tayyorlanayotgan bo'lsa xabar biroz orqaga suriladi; oxirgi chora - yozuvdan
    kadr olinadi. Zanjir xabarlari (sessiya) albomlarda ketgani uchun o'tkazib yuboriladi."""
    from app.notify.sessionfeed import event_image
    from app.storage.models import Event, EventStatus

    now = datetime.now(UTC)
    rows = db.scalars(
        select(TelegramMessage)
        .where(
            TelegramMessage.status == TelegramStatus.queued,
            TelegramMessage.session_id.is_(None),
            TelegramMessage.image_path.is_(None),
            TelegramMessage.event_id.is_not(None),
            TelegramMessage.media_type.is_(None),
        )
        .limit(50)
    ).all()
    changed = 0
    for m in rows:
        e = db.get(Event, m.event_id)
        if e is None:
            continue
        if e.image_path and Path(e.image_path).is_file():
            m.image_path = event_image(e, None) or e.image_path
            changed += 1
        elif e.status is EventStatus.pending and (now - e.at).total_seconds() < IMAGE_WAIT_S:
            m.next_try_at = max(m.next_try_at, now) + timedelta(seconds=IMAGE_DELAY_S)
            changed += 1
        elif _grab_event_frame(e, m):
            changed += 1
    if changed:
        db.commit()
    return changed


def _chain_order(m: TelegramMessage) -> tuple:
    """Zanjir ichidagi tartib: "Sessiya tugadi" oxirida, video qismlari ketma-ket."""
    meta = m.meta or {}
    return (m.kind == "close", meta.get("origin", m.id), meta.get("part", 0))


def _unsent_before_close(db: Session, close: TelegramMessage) -> bool:
    """Zanjirda yopilishdan oldin ketishi kerak bo'lgan xabar qolganmi. Qulfsiz o'qiladi:
    video oqimi tayyorlayotgan qatorini qulflab turadi va u `skip_locked` ro'yxatiga tushmaydi."""
    return db.scalar(select(TelegramMessage.id).where(
        TelegramMessage.status == TelegramStatus.queued,
        TelegramMessage.session_id == close.session_id,
        TelegramMessage.chat_id == close.chat_id,
        TelegramMessage.kind != "close").limit(1)) is not None  # fmt: skip


def _rendering(db: Session, m: TelegramMessage) -> bool:
    """Zanjirda hali tayyorlanayotgan video bormi (qulfsiz, `_unsent_before_close` kabi)."""
    return db.scalar(select(TelegramMessage.id).where(
        TelegramMessage.status == TelegramStatus.queued,
        TelegramMessage.session_id == m.session_id,
        TelegramMessage.chat_id == m.chat_id,
        TelegramMessage.media_type == "render").limit(1)) is not None  # fmt: skip


def _video_batch(first: TelegramMessage, rows: list[TelegramMessage], now: datetime,
                 limit: int) -> list[TelegramMessage]:  # fmt: skip
    """`first` dan boshlab bitta albomga sig'adigan ketma-ket tayyor videolar."""

    def size(m: TelegramMessage) -> int | None:
        p = Path(m.media_path or "")
        return p.stat().st_size if m.media_type == "video" and p.is_file() else None

    batch, total = [first], size(first)
    if total is None:
        return batch
    for m in rows[rows.index(first) + 1 :]:
        n = size(m)
        if (len(batch) >= min(limit, ALBUM_MAX) or n is None or total + n > ALBUM_BYTES
                or (m.session_id, m.chat_id) != (first.session_id, first.chat_id)
                or m.next_try_at > now):  # fmt: skip
            break
        batch.append(m)
        total += n
    return batch


def _drop_video(m: TelegramMessage, why: str) -> bool:
    """Video ketmayapti: zanjir to'xtab qolmasin, o'rniga sababi yoziladi."""
    if m.media_type != "video":
        return False
    m.media_type, m.media_path = None, None
    m.text += f"\n⚠️ Video yuborilmadi ({why}). Videoni panelda ko'ring."
    m.next_try_at, m.attempts = datetime.now(UTC), 0
    return True


def _discard_videos(db: Session, paths: set[str]) -> int:
    """Telegram uchun tayyorlangan sessiya videolari (video saqlash o'chiq bo'lsa): navbatda
    shu faylni kutayotgan xabar qolmagan bo'lsa o'chiriladi. Faqat `clips/sessions/` ichidan."""
    from app.config import get_settings

    root = (get_settings().data_dir / "clips" / "sessions").resolve()
    removed = 0
    for path in paths:
        p = Path(path).resolve()
        if not p.is_relative_to(root) or db.scalar(select(TelegramMessage.id).where(
                TelegramMessage.status == TelegramStatus.queued,
                TelegramMessage.media_type == "video",
                TelegramMessage.media_path == path).limit(1)) is not None:  # fmt: skip
            continue
        p.unlink(missing_ok=True)
        removed += 1
    return removed


def process_queue(db: Session, client: httpx.Client, limit: int = 20) -> dict[str, int]:
    """Navbatdagi vaqti kelgan xabarlarni yuboradi."""
    from app.storage.capture import load_capture

    cfg = load_settings(db)
    keep_videos = load_capture(db).session_video
    spent: set[str] = set()  # urinilgan video fayllari (video saqlash o'chiq bo'lsa tozalanadi)
    now = datetime.now(UTC)
    # har chatda faqat eng eski tugamagan zanjir yuboriladi (zanjir kaliti: ildiz xabar id si)
    chain = func.coalesce(TelegramMessage.reply_to_id, TelegramMessage.id)
    heads = (
        select(func.min(chain))
        .where(TelegramMessage.status == TelegramStatus.queued,
               TelegramMessage.session_id.is_not(None))
        .group_by(TelegramMessage.chat_id)
    )  # fmt: skip
    queued = select(TelegramMessage).where(TelegramMessage.status == TelegramStatus.queued)
    singles = db.scalars(
        queued.where(
            TelegramMessage.session_id.is_(None),
            TelegramMessage.next_try_at <= now,
        )
        .order_by(TelegramMessage.id)
        .limit(limit)
        .with_for_update(skip_locked=True)
    ).all()
    chained = db.scalars(
        queued.where(TelegramMessage.session_id.is_not(None), chain.in_(heads)).with_for_update(
            skip_locked=True
        )
    ).all()
    # alohida xabarlar (kamera, ishdan tashqari) zanjirni kutmaydi
    rows = [*singles, *sorted(chained, key=_chain_order)]
    stats = {"sent": 0, "retry": 0, "failed": 0}
    recent: dict[str | None, int] = {}
    waiting: set[str | None] = set()  # zanjiri to'xtab turgan chatlar
    handled: set[int] = set()  # albom bilan birga ketganlar
    for m in rows:
        if m.id in handled:
            continue
        in_chain = m.session_id is not None
        if in_chain:
            if m.chat_id in waiting:
                continue
            if (m.media_type == "render" or m.next_try_at > now
                    or (m.media_type == "video" and _rendering(db, m))):  # fmt: skip
                waiting.add(m.chat_id)  # keyingilari bundan oldin ketmasin
                continue
            if m.kind == "close" and _unsent_before_close(db, m):
                continue
        root = db.get(TelegramMessage, m.reply_to_id) if m.reply_to_id else None
        if root is not None and root.status == TelegramStatus.queued:
            continue  # zanjir davomi birinchi xabaridan keyin ketadi
        if m.chat_id not in recent:
            recent[m.chat_id] = db.scalar(select(func.count()).where(
                TelegramMessage.chat_id == m.chat_id,
                TelegramMessage.sent_at > now - timedelta(seconds=60))) or 0  # fmt: skip
        if recent[m.chat_id] >= PER_MINUTE:
            waiting.add(m.chat_id)
            continue
        batch = [m]
        if in_chain and m.media_type == "video":
            batch = _video_batch(m, rows, now, PER_MINUTE - recent[m.chat_id])
        handled.update(x.id for x in batch)
        spent.update(x.media_path for x in batch if x.media_type == "video" and x.media_path)
        for x in batch:
            x.attempts += 1
        chat = (
            db.scalar(select(TelegramChat).where(TelegramChat.chat_id == int(m.chat_id)))
            if m.chat_id and m.chat_id.lstrip("-").isdigit()
            else None
        )
        try:
            if len(batch) > 1:
                ids = send_videos(client, cfg.bot_token, m.chat_id or "", batch)
            else:
                ids = [send(
                    client, cfg.bot_token, m.chat_id or "", m.text, m.image_path,
                    video=m.media_path if m.media_type == "video" else None,
                    album=(m.meta or {}).get("album"))]  # fmt: skip
            recent[m.chat_id] += len(batch)
            for x, tg_id in zip(batch, ids, strict=True):
                x.tg_message_id = tg_id
                x.status = TelegramStatus.sent
                x.sent_at = datetime.now(UTC)
                x.last_error = None
            if chat:
                chat.last_error = None
            stats["sent"] += len(batch)
        except MigratedError as e:
            new_id = str(e.new_chat_id)
            for x in batch:
                x.chat_id, x.last_error = new_id, str(e)
            if chat and not db.scalar(
                select(TelegramChat).where(TelegramChat.chat_id == e.new_chat_id)
            ):
                chat.chat_id = e.new_chat_id
                chat.kind = "supergroup"
            stats["retry"] += len(batch)
            waiting.add(m.chat_id)
        except PermanentError as e:
            for x in batch:
                x.last_error = str(e)
                if _drop_video(x, "Telegram qabul qilmadi"):
                    stats["retry"] += 1
                    waiting.add(x.chat_id)
                    continue
                x.status = TelegramStatus.failed
                if chat:
                    chat.last_error = str(e)[:500]
                    if "kicked" in str(e) or "not a member" in str(e):
                        chat.member_status = "kicked"
                stats["failed"] += 1
        except ConnectionError as e:
            for x in batch:
                delay = min(15 * 2 ** (x.attempts - 1), MAX_BACKOFF_S)
                x.next_try_at = datetime.now(UTC) + timedelta(seconds=delay)
                x.last_error = str(e)
                if x.attempts >= VIDEO_ATTEMPTS:
                    _drop_video(x, "tarmoq xatosi")
                stats["retry"] += 1
            db.commit()
            break  # tarmoq yo'q: qolganlarini keyingi siklda
        db.commit()
    db.commit()
    if not keep_videos and spent:
        _discard_videos(db, spent)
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


def _video_worker(stop: threading.Event) -> None:  # pragma: no cover
    """Video tayyorlash uzoq davom etadi: matnli xabarlar kutib qolmasligi uchun alohida oqim."""
    from app.notify import sessionfeed
    from app.storage.db import SessionLocal

    while not stop.is_set():
        try:
            with SessionLocal() as db:
                busy = sessionfeed.render_one(db)
        except Exception as e:  # noqa: BLE001
            logger.error("video xatosi: {}", e)
            busy = False
        if not busy:
            stop.wait(5)


def main() -> None:  # pragma: no cover - systemd orqali ishlaydi
    from app.log import setup_logging
    from app.storage.db import SessionLocal

    setup_logging("notifier")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    last_check = 0.0
    threading.Thread(target=_video_worker, args=(stop,), daemon=True, name="video").start()
    with httpx.Client(timeout=40) as client:
        while not stop.is_set():
            try:
                if time.time() - last_check > 3600:  # aniqlik pasayishi (T6.4), soatda bir
                    from app.logic.accuracy import check_drops

                    last_check = time.time()
                    with SessionLocal() as db:
                        if check_drops(db) + check_disk(db):
                            db.commit()
                try:
                    from app.notify import sessionfeed

                    with SessionLocal() as db:
                        sessionfeed.plan(db)
                except Exception as e:  # noqa: BLE001 - zanjir xatosi boshqa xabarlarni to'smasin
                    logger.error("sessiya zanjiri xatosi: {}", e)
                with SessionLocal() as db:
                    backfill_images(db)  # rasmsiz alohida xabarlarga rasm topilsin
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
