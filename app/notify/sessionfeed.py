"""Telegramda sessiya zanjiri (`notifier` ichida, `vision` ga tegmaydi).

Sessiya davom etayotganda hech narsa yuborilmaydi. Tugagach butun zanjir birdan navbatga
qo'yiladi, ildiz xabar va unga javoblar (heshteg `#s123` bo'yicha sessiyaning hamma xabari
Telegram qidiruvida topiladi):
1. 🟢 "Sessiya boshlandi": mijoz yuzi va tanasi rasmi, ostida vaqt, kassa, mijoz (nechanchi
   tashrif) va kassir;
2. hodisalar rasmlari albomi (avval pul, joyi kontur bilan; takrorlangan hodisaga bitta rasm),
   ostida ixcham ro'yxat (takrorlar bitta qatorda);
3. mijoz kamerasidan video (`face_cameras`), birinchi hodisadan `pre_event_s` (10 s) oldindan
   sessiya tugaganidan (chiqib ketgan payti) `post_exit_s` (10 s) keyingacha;
4. videolar yuborib bo'lingach 🔴 "Sessiya tugadi": vaqt oralig'i, davomiyligi, qanday tugagani,
   hukm (pul oldi-berdi) va hodisalar soni (zanjirning oxirgi xabari).
Ko'rsatiladigan hodisalar: qo'l uchrashuvlari, kassirdan boshqa odam stoldan olgani yoki stolga
qo'ygani, ishdan tashqari vaqtdagi hodisalar va ikki kamera tasdiqlagan kassir tomoniga o'tish
(`shown`); qolganlari panelda. Ko'rsatiladigan hodisasi yo'q sessiya zanjirga chiqmaydi.
Sessiyasi aniqlanmagan ko'rsatiladigan hodisa zanjirga tushmaydi: u darhol alohida xabar bo'lib
ketadi (`messages.orphan`).
Har chatda zanjirlar navbatma-navbat ketadi: biri tugamaguncha keyingisi boshlanmaydi
(`app/notify/telegram.py`). Xodim va birlashtirilgan sessiyalar yuborilmaydi.

Holat alohida saqlanmaydi: nima navbatga qo'yilgani `telegram_queue` qatorlaridan bilinadi
(`session_id`, `kind`). Zanjir faqat yoqilgandan keyin boshlangan sessiyalar uchun.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.logic import focus
from app.notify.messages import TITLES, _dur, _local, direction_unclear, escape
from app.notify.sessionvideo import render, windows
from app.notify.telegram import load_settings, target_chats
from app.storage.models import (
    Camera,
    CameraRole,
    Event,
    EventStatus,
    EventType,
    FaceEmbedding,
    Person,
    PersonRole,
    PersonSession,
    SessionCloseReason,
    SessionStatus,
    TelegramMessage,
    TelegramStatus,
)
from app.storage.settings import get_setting, put_setting

STATE_KEY = "telegram_feed"
FEED_TYPES = ("desk_take", "desk_put", "desk_cross", "hand_contact", "money_transfer",
              "handshake", "item_transfer")  # fmt: skip
# zanjirga kiradigan hodisalar: ishdan tashqari vaqtdagisi ham (uning o'z ogohlantirishi darhol
# alohida ketadi, zanjirda rasmi va videosi sessiya tugagach)
CHAIN_TYPES = (*FEED_TYPES, "after_hours")
CONFIRMED = (EventStatus.confirmed, EventStatus.changed)
LOOKBACK_H = 12
RENDER_WAIT_S = 8  # oxirgi segment diskka yozilib ulgurishi uchun
SETTLE_S = 10  # tugagandan keyin oxirgi hodisalar yozilib ulgurishi uchun
PENDING_WAIT_S = 300  # tekshirilayotgan hodisa shundan uzoq kutilmaydi
TIMELINE_CHARS = 3200  # hodisalar ro'yxati (Telegram chegarasi 4096)
ALBUM_MAX = 10  # Telegram albomi chegarasi
MONEY = {"money_transfer"}
MAX_RENDER_ATTEMPTS = 5
CLOSE_UZ = {"exit_line": "eshikdan chiqdi", "timeout": "ko'rinmay qoldi",
            "manual": "tahlil to'xtatildi"}  # fmt: skip


class FeedState(BaseModel):
    since: datetime | None = None  # zanjir yoqilgan vaqt


# --- rasm ---------------------------------------------------------------------


def _face_path(db: Session, person_id: int) -> str | None:
    f = FaceEmbedding
    return db.scalar(
        select(f.image_path).where(f.person_id == person_id, f.image_path.is_not(None))
        .order_by((f.pose == "old").desc(), f.quality.desc()).limit(1)
    )  # fmt: skip


def compose(paths: list[str | None], out: Path, height: int = 360) -> str | None:
    """Rasmlarni bir balandlikda yonma-yon qo'yadi (yuz va tana)."""
    images = []
    for p in paths:
        img = cv2.imread(p) if p and Path(p).is_file() else None
        if img is not None:
            w = max(1, round(img.shape[1] * height / img.shape[0]))
            images.append(cv2.resize(img, (w, height), interpolation=cv2.INTER_CUBIC))
    if not images:
        return None
    gap = np.full((height, 8, 3), 255, np.uint8)
    parts = [x for img in images for x in (img, gap)][:-1]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(parts), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(out)


def _session_dir(sid: int) -> Path:
    return get_settings().data_dir / "clips" / "sessions" / str(sid)


# --- matnlar ------------------------------------------------------------------


def tag(sid: int) -> str:
    """Sessiya heshtegi: Telegram qidiruvida sessiyaning hamma xabari chiqadi."""
    return f"#s{sid}"


def shown(e: Event) -> bool:
    """Xabarda ko'rsatiladigan hodisa: qo'l uchrashuvlari, kassirdan boshqa odam stoldan olgani
    yoki stolga qo'ygani, ishdan tashqari vaqtdagi hodisalar, ikki kamera tasdiqlagan yoki narsa
    olingani ko'ringan kassir tomoniga o'tish. Bitta kamera ko'rgan oddiy o'tish panelda qoladi
    (ishdan tashqari vaqtda u ham ko'rsatiladi)."""
    t = e.type.value
    if t == "after_hours" or (e.data or {}).get("after_hours"):
        return True
    if t == "desk_cross":
        if (e.stage2_result or {}).get("item_taken"):
            return True
        return len((e.data or {}).get("cameras") or []) > 1
    return t in FEED_TYPES


def _two_cams(group: list[Event]) -> bool:
    return any(len((e.data or {}).get("cameras") or []) > 1 for e in group)


def group_events(events: list[Event], gap_s: float) -> list[list[Event]]:
    """Ketma-ket kelgan bir xil hodisalar bitta guruh: orada boshqa tur bo'lmasin va
    tanaffus `gap_s` dan oshmasin. `events` vaqt bo'yicha tartiblangan."""
    groups: list[list[Event]] = []
    for e in events:
        last = groups[-1][-1] if groups else None
        if (last is not None and last.type is e.type
                and (e.at - last.at).total_seconds() <= gap_s):  # fmt: skip
            groups[-1].append(e)
        else:
            groups.append([e])
    return groups


def _clock(dt: datetime) -> str:
    return dt.astimezone().strftime("%H:%M:%S")


def _title(e: Event) -> tuple[str, str]:
    return TITLES.get(e.type.value, ("ℹ️", e.type.value))


SHORT = {"desk_take": "stoldan olish", "desk_put": "stolga qo'yish",
         "after_hours": "ishdan tashqari vaqtda odam", "desk_cross": "kassir tomoniga o'tish",
         "hand_contact": "qo'llar uchrashdi", "money_transfer": "pul uzatish",
         "handshake": "qo'l berib ko'rishish", "item_transfer": "narsa uzatish"}  # fmt: skip


def counts(groups: list[list[Event]]) -> str:
    """Hodisalar soni turi bo'yicha: "2× stoldan olish · 1× pul uzatish"."""
    c = Counter(e.type.value for g in groups for e in g)
    return " · ".join(f"{n}× {SHORT.get(t, t)}" for t, n in c.most_common())


def timeline(groups: list[list[Event]], limit: int = TIMELINE_CHARS) -> list[str]:
    """Har guruh bir qator: vaqt, hodisa, ikki kamera tasdiqlagani va takrorlar soni."""
    lines, used = [], 0
    for i, g in enumerate(groups):
        icon, title = _title(g[0])
        line = f"{_clock(g[0].at)} {icon} {escape(title)}"
        if any((e.data or {}).get("passed_from") == "cashier" for e in g):
            line += " (kassir qo'ygan narsa)"
        if any((e.stage2_result or {}).get("item_taken") for e in g):
            line += " (narsa olingan)"
        if all(direction_unclear(e) for e in g):
            line += " (olish/qo'yish aniq emas)"
        if _two_cams(g):
            line += " (ikkala kamera)"
        if len(g) > 1:
            line += f" ×{len(g)}"
        used += len(line) + 1
        if used > limit:
            rest = sum(len(x) for x in groups[i:])
            lines.append(f"… yana {rest} ta hodisa (panelda)")
            break
        lines.append(line)
    return lines


def _customer(db: Session, s: PersonSession, person: Person | None) -> str:
    if person is None:
        return "kimligi aniqlanmadi" if s.ambiguous else "yuzi tanilmadi"
    visits = db.scalar(
        select(func.count()).where(
            PersonSession.person_id == person.id, PersonSession.started_at <= s.started_at,
            PersonSession.close_reason.is_distinct_from(SessionCloseReason.merged))
    ) or 1  # fmt: skip
    return f"<b>{escape(person.name)}</b> ({visits}-tashrif)"


def cashier_of(db: Session, events: list[Event]) -> Person | None:
    """Sessiya hodisalarida eng ko'p qatnashgan, yuzidan tanilgan kassir."""
    seen = Counter(
        p["person_id"] for e in events for p in (e.data or {}).get("persons") or []
        if p.get("role") == "cashier" and p.get("person_id")
    )  # fmt: skip
    for pid, _ in seen.most_common():
        if (p := db.get(Person, pid)) is not None:
            return p
    return None


def _tills(events: list[Event]) -> str:
    tills = sorted({e.till for e in events if e.till is not None})
    return ", ".join(f"{t}-kassa" for t in tills)


def open_text(db: Session, s: PersonSession, person: Person | None,
              events: list[Event]) -> str:  # fmt: skip
    """Zanjir boshi (mijoz rasmi ostida): qachon, qayerda, kim."""
    cashier = cashier_of(db, events)
    where = _tills(events)
    lines = [
        f"🟢 <b>Sessiya boshlandi</b> · {tag(s.id)}",
        f"🕒 {_local(s.started_at)}" + (f" · {where}" if where else ""),
        f"👤 Mijoz: {_customer(db, s, person)}",
        f"💼 Kassir: {escape(cashier.name) if cashier else 'aniqlanmadi'}",
    ]
    if any(e.type.value == "after_hours" or (e.data or {}).get("after_hours") for e in events):
        lines.insert(1, "🚨 <b>Ishdan tashqari vaqt</b>")
    return "\n".join(lines)


def events_text(s: PersonSession, groups: list[list[Event]]) -> str:
    """Hodisalar albomi ostidagi ixcham ro'yxat."""
    n = sum(len(g) for g in groups)
    return "\n".join([f"📋 <b>Hodisalar</b> ({n}) · {tag(s.id)}", *timeline(groups)])


def close_text(s: PersonSession, events: list[Event], groups: list[list[Event]],
               panel: str = "") -> str:  # fmt: skip
    """Zanjir oxiri (videolardan keyin): qachon tugadi, qancha davom etdi, hukm, jami."""
    end = s.ended_at or datetime.now(UTC)
    reason = s.close_reason.value if s.close_reason else "manual"
    lines = [
        f"🔴 <b>Sessiya tugadi</b> · {tag(s.id)}",
        f"🕒 {_clock(s.started_at)}–{_clock(end)} · {_dur((end - s.started_at).total_seconds())}"
        f" · {CLOSE_UZ.get(reason, reason)}",
    ]
    if any(e.type.value in MONEY for e in events):
        lines.append("💵 <b>Pul oldi-berdi bo'ldi</b>")
    if summary := counts(groups):
        lines.append(f"📊 {summary}")
    if panel:
        lines.append(f'🔗 <a href="{escape(panel.rstrip("/"))}/sessions/{s.id}">Panelda ochish</a>')
    return "\n".join(lines)


def event_image(e: Event, sid: int) -> str | None:
    """Hodisa rasmi, tegishli joyi kontur bilan (kontur ma'lumoti bo'lmasa asl rasm)."""
    if not e.image_path or not Path(e.image_path).is_file():
        return None
    data = e.data or {}
    polygons = data.get("focus")
    img = cv2.imread(e.image_path)
    if img is None:
        return None
    if not polygons and data.get("at"):  # stoldan olish/qo'yish: o'zgargan joy ma'lum
        polygons = focus.regions(e.type.value, [], (img.shape[1], img.shape[0]), at=data["at"])
    if not polygons:
        return e.image_path
    out = _session_dir(sid) / f"event-{e.id}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), focus.draw(img, polygons), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(out)


# --- rejalashtirish -----------------------------------------------------------


def face_cameras(db: Session, events: list[Event]) -> list[Camera]:
    """Mijoz yuzi ko'rinadigan kameralar (roli `customer`, yozuvi yoqilgan). Sessiya hodisalari
    qaysi kassada bo'lgani ma'lum bo'lsa faqat o'sha kassaniki."""
    cams = db.scalars(
        select(Camera).where(Camera.record.is_(True), Camera.role == CameraRole.customer)
        .order_by(Camera.id)
    ).all()  # fmt: skip
    tills = {e.till for e in events if e.till is not None}
    return [c for c in cams if c.till in tills] or list(cams)


def _queue(
    db: Session,
    chat,
    sid: int,
    kind: str,
    text: str,
    *,
    root=None,
    image=None,
    event_id=None,
    media_type=None,
    meta=None,
    delay_s: float = 0,
) -> TelegramMessage:
    m = TelegramMessage(
        chat_id=str(chat.chat_id), session_id=sid, kind=kind, text=text[:4000],
        image_path=image, event_id=event_id, media_type=media_type, meta=meta,
        reply_to_id=root.id if root is not None else None,
    )  # fmt: skip
    if delay_s:
        m.next_try_at = datetime.now(UTC) + timedelta(seconds=delay_s)
    db.add(m)
    db.flush()
    return m


def session_photos(db: Session, s: PersonSession, person: Person | None,
                   events: list[Event]) -> list[str | None]:
    """Sessiya rasmi: faqat yuz, mijoz kamerasidan (`face_cameras`), shu sessiya vaqtida. Tana
    rasmi yo'q (eshik kamerasi tanasi kerak emas). Mijoz kamerasidan yuz bo'lmasa eng yaxshi
    saqlangan yuz qoladi."""
    cams = [c.id for c in face_cameras(db, events)]
    pad = timedelta(seconds=30)
    start, end = s.started_at - pad, (s.ended_at or s.started_at) + pad
    f = FaceEmbedding
    face = None
    if person is not None:
        face = db.scalar(
            select(f.image_path)
            .where(f.person_id == person.id, f.image_path.is_not(None), f.camera_id.in_(cams),
                   f.created_at >= start, f.created_at <= end)
            .order_by((f.pose == "old").desc(), f.quality.desc()).limit(1)
        )  # fmt: skip
        face = face or _face_path(db, person.id)
    return [face]


def _plan_session(db: Session, cfg, chat, s: PersonSession, now: datetime,
                  post_s: float = 10) -> int:  # fmt: skip
    if s.status is not SessionStatus.closed or s.ended_at is None:
        return 0
    if s.close_reason is SessionCloseReason.merged:
        return 0  # hodisalari qo'shilgan sessiya zanjirida ketadi
    age = (now - s.ended_at).total_seconds()
    if age < SETTLE_S:
        return 0
    if age < PENDING_WAIT_S and db.scalar(select(Event.id).where(
            Event.session_id == s.id, Event.status == EventStatus.pending).limit(1)):  # fmt: skip
        return 0
    rows = db.scalars(
        select(TelegramMessage)
        .where(TelegramMessage.session_id == s.id, TelegramMessage.chat_id == str(chat.chat_id))
        .order_by(TelegramMessage.id)
    ).all()
    if any(r.kind == "close" for r in rows):
        return 0
    person = db.get(Person, s.person_id) if s.person_id else None
    if person is not None and person.role is not PersonRole.guest:
        return 0
    events = db.scalars(
        select(Event).where(Event.session_id == s.id, Event.status.in_(CONFIRMED),
                            Event.type.in_([EventType(t) for t in CHAIN_TYPES]))
        .order_by(Event.at)
    ).all()  # fmt: skip
    groups = group_events([e for e in events if shown(e)], cfg.event_gap_s)
    if not groups and not rows:
        return 0  # ko'rsatiladigan hodisa yo'q: sessiya Telegramga chiqmaydi
    root = next((r for r in rows if r.kind == "open"), None)
    added = 0
    if root is None:
        photo = compose(session_photos(db, s, person, events), _session_dir(s.id) / "open.jpg")
        root = _queue(db, chat, s.id, "open", open_text(db, s, person, events), image=photo)
        added += 1
    if not any(r.kind == "album" for r in rows):
        # takrorlangan hodisaga bitta rasm; pul birinchi
        ordered = sorted(groups, key=lambda g: (g[0].type.value not in MONEY, g[0].at))
        album = [p for g in ordered if (p := event_image(g[0], s.id))][:ALBUM_MAX]
        _queue(db, chat, s.id, "album", events_text(s, groups), root=root,
               meta={"album": album})  # fmt: skip
        added += 1
    if cfg.send_video:
        # sessiya birinchi hodisadan `pre_event_s` oldin boshlanadi: video ham shundan
        start = s.started_at.timestamp()
        # chiqib ketgan payt (qaytmagan bo'lsa sessiya shu vaqt bilan yopiladi) + `post_exit_s`
        end = s.ended_at.timestamp() + post_s
        spans = windows(start, end)
        for cam in face_cameras(db, events):
            for i, (a, b) in enumerate(spans):
                part = "" if len(spans) == 1 else " (boshi)" if i == 0 else " (oxiri)"
                when = f"{_clock(_utc(a))}–{_clock(_utc(b))}"
                _queue(
                    db,
                    chat,
                    s.id,
                    "video",
                    f"🎥 {escape(cam.name)}{part} · {when} · {tag(s.id)}",
                    root=root,
                    media_type="render",
                    delay_s=RENDER_WAIT_S + post_s,
                    meta={"camera_id": cam.id, "start": a, "end": b, "tag": f"-{i}"},
                )
                added += 1
    # videolardan keyin ketadi (yuboruvchi videolar tugashini kutadi)
    _queue(db, chat, s.id, "close", close_text(s, events, groups, cfg.panel_url), root=root)
    return added + 1


def _utc(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, UTC)


def plan(db: Session, now: datetime | None = None) -> int:
    """Navbatga yangi zanjir xabarlarini qo'yadi (commit shu yerda)."""
    now = now or datetime.now(UTC)
    cfg = load_settings(db)
    state = get_setting(db, STATE_KEY, FeedState)
    if not cfg.session_feed:
        if state.since is not None:  # o'chirilganda: keyin eski sessiyalar yog'ilmasin
            put_setting(db, STATE_KEY, FeedState())
            db.commit()
        return 0
    if state.since is None:
        state = FeedState(since=now)
        put_setting(db, STATE_KEY, state)
    chats = target_chats(db)
    total = 0
    if chats:
        from app.logic.sessions import SETTINGS_KEY as SESSIONS_KEY
        from app.logic.sessions import SessionSettings

        post_s = get_setting(db, SESSIONS_KEY, SessionSettings).post_exit_s
        since = max(state.since, now - timedelta(hours=LOOKBACK_H))
        sessions = db.scalars(
            select(PersonSession).where(PersonSession.started_at >= since)
            .order_by(PersonSession.id)
        ).all()  # fmt: skip
        for s in sessions:
            for chat in chats:
                total += _plan_session(db, cfg, chat, s, now, post_s)
    db.commit()
    return total


# --- video --------------------------------------------------------------------


def render_one(db: Session) -> bool:
    """Navbatdagi bitta video topshirig'ini bajaradi. Ish bo'lmasa False."""
    now = datetime.now(UTC)
    m = db.scalar(
        select(TelegramMessage)
        .where(TelegramMessage.status == TelegramStatus.queued,
               TelegramMessage.media_type == "render", TelegramMessage.next_try_at <= now)
        .order_by(TelegramMessage.id).limit(1).with_for_update(skip_locked=True)
    )  # fmt: skip
    if m is None:
        return False
    meta: dict[str, Any] = m.meta or {}
    try:
        parts = render(
            get_settings().data_dir / "recordings",
            _session_dir(m.session_id),
            meta["camera_id"],
            meta["start"],
            meta["end"],
            meta.get("tag", ""),
        )
    except Exception as e:  # noqa: BLE001 - yozuv hali yo'q yoki ffmpeg xatosi
        m.attempts += 1
        m.last_error = str(e)[:500]
        m.next_try_at = now + timedelta(seconds=30 * m.attempts)
        if m.attempts >= MAX_RENDER_ATTEMPTS:
            m.media_type = None  # video o'rniga sababi yoziladi
            m.text += "\n⚠️ Video tayyorlab bo'lmadi (yozuv topilmadi yoki xato)."
            m.next_try_at, m.attempts = now, 0
            logger.warning("S{} {}: video tayyorlanmadi: {}", m.session_id,
                           meta.get("camera_id"), e)  # fmt: skip
        db.commit()
        return True
    title = m.text
    origin = m.id
    for i, path in enumerate(parts):
        text = title if len(parts) == 1 else f"{title} · {i + 1}/{len(parts)}"
        row = (
            m
            if i == 0
            else TelegramMessage(
                chat_id=m.chat_id, session_id=m.session_id, kind="video", reply_to_id=m.reply_to_id
            )
        )
        row.text, row.media_type, row.media_path = text, "video", str(path)
        row.next_try_at, row.attempts, row.last_error = now, 0, None
        row.meta = {**meta, "origin": origin, "part": i}
        db.add(row)
    db.commit()
    return True
