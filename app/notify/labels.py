"""Telegramdan belgilash: qo'l uchrashuvi xabari ostidagi tugmalar.

💵 pul / 🤝 salomlashish / 📦 boshqa / ❌ xato. Faqat ruxsat berilgan chatdan qabul qilinadi. Belgi
hodisa turini o'zgartiradi, aniqlik hisobotiga (`event_reviews`) va o'qitish namunalariga
(`label_samples`) yoziladi. Qayta bosilsa oxirgisi qoladi.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.storage.models import (
    Event,
    EventReview,
    EventStatus,
    EventType,
    LabelSample,
    TelegramChat,
    TelegramChatStatus,
    TelegramMessage,
)
from app.storage.videosamples import HAND_EVENTS

PREFIX = "lbl"
# kod -> (tugma, hodisa turi yoki None = xato, namuna belgisi)
CHOICES: dict[str, tuple[str, str | None, str]] = {
    "m": ("💵 Pul", "money_transfer", "pul_berish"),
    "h": ("🤝 Salomlashish", "handshake", "qol_berish"),
    "o": ("📦 Boshqa", "item_transfer", "boshqa_buyum"),
    "x": ("❌ Xato", None, "hodisa_emas"),
}
SAMPLE_KINDS = ("hand", "video")


def keyboard(message_id: int, chosen: str | None = None) -> dict[str, Any]:
    """Xabar ostidagi tugmalar (`message_id`: `telegram_queue.id`)."""
    buttons = [
        {"text": ("✅ " if code == chosen else "") + name,
         "callback_data": f"{PREFIX}:{message_id}:{code}"}
        for code, (name, _t, _l) in CHOICES.items()
    ]  # fmt: skip
    return {"inline_keyboard": [buttons[:2], buttons[2:]]}


def apply_label(db: Session, e: Event, code: str, who: str, user_id: int | None = None) -> None:
    """Belgini hodisaga, baholashga va namunalarga yozadi (commit chaqiruvchida).
    `user_id`: panel foydalanuvchisi; Telegramdan belgilanganda yo'q."""
    via = "panel" if user_id is not None else "Telegram"
    _name, kind, sample = CHOICES[code]
    data = dict(e.data or {})
    data.setdefault("retyped_from", e.type.value)
    data["labelled_by"] = who
    e.data = data
    if kind is None:
        e.type = EventType(data["retyped_from"])
        e.status = EventStatus.rejected
    else:
        e.type = EventType(kind)
        e.status = EventStatus.changed
    db.add(EventReview(
        event_id=e.id, user_id=user_id, correct=kind is not None,
        corrected_type=EventType(kind) if kind else None, comment=f"{via}: {who}"[:2000],
    ))  # fmt: skip
    rows = select(LabelSample).where(LabelSample.event_id == e.id,
                                     LabelSample.kind.in_(SAMPLE_KINDS))  # fmt: skip
    for s in db.scalars(rows):
        s.label, s.labeled_at, s.labeled_by_user_id = sample, datetime.now(UTC), user_id
        s.meta = {**(s.meta or {}), "labelled_via": f"{via}: {who}"}


def handle_callback(db: Session, cq: dict[str, Any], api: Callable[[str, dict], Any],
                    who: str) -> str:  # fmt: skip
    """Tugma bosilishi; qaytaradi: foydalanuvchiga ko'rsatilgan javob."""

    def answer(text: str) -> str:
        api("answerCallbackQuery", {"callback_query_id": cq.get("id", ""), "text": text[:190]})
        return text

    parts = str(cq.get("data") or "").split(":")
    chat_id = ((cq.get("message") or {}).get("chat") or {}).get("id")
    if len(parts) != 3 or parts[0] != PREFIX or parts[2] not in CHOICES or chat_id is None:
        return answer("Noma'lum tugma")
    chat = db.scalar(select(TelegramChat).where(TelegramChat.chat_id == int(chat_id)))
    if chat is None or chat.status is not TelegramChatStatus.approved:
        return answer("Bu chatga ruxsat berilmagan")
    row = db.get(TelegramMessage, int(parts[1])) if parts[1].isdigit() else None
    if row is None or row.chat_id != str(chat_id):
        return answer("Xabar topilmadi")
    ids = [int(x) for x in (row.meta or {}).get("events") or []]
    events = list(db.scalars(select(Event).where(Event.id.in_(ids))))
    events = [e for e in events if e.type.value in HAND_EVENTS]
    if not events:
        return answer("Hodisa topilmadi")
    for e in events:
        apply_label(db, e, parts[2], who)
    row.meta = {**(row.meta or {}), "label": parts[2], "label_by": who}
    message_id = (cq.get("message") or {}).get("message_id")
    if message_id is not None:
        api("editMessageReplyMarkup", {"chat_id": chat_id, "message_id": message_id,
                                       "reply_markup": keyboard(row.id, parts[2])})  # fmt: skip
    return answer(f"Belgilandi: {CHOICES[parts[2]][0]}")
