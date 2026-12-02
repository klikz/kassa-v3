"""Telegramda sessiya zanjiri (`notifier` ichida, `vision` ga tegmaydi).

Sessiya davom etayotganda hech narsa yuborilmaydi. Tugagach butun zanjir birdan navbatga
qo'yiladi, ildiz xabar va unga javoblar (heshteg `#s123` bo'yicha sessiyaning hamma xabari
Telegram qidiruvida topiladi). Ko'rinishi cv_grok kassa xabarlari bo'yicha:
1. 🟢 "Sessiya boshlandi";
2. mijoz yuzi va to'liq xulosa: vaqt, mijoz (nechanchi tashrif), kassir, hodisalar tartib bilan
   (takrorlar bitta qatorda, qaysi kamera ko'rgani, bergan odam kassir bo'lmasa ogohlantirish);
3. har qo'l uchrashuvining rasmi va belgilash tugmalari (`app/notify/labels.py`), qolgan hodisalar
   rasmlari albomi;
4. kassir va mijoz kamerasi videosi, sessiyadan `pre_event_s` oldin boshlanib `post_exit_s`
   keyin tugaydi; yuborib bo'lmasa o'rniga sababi yoziladi;
5. 🔴 "Sessiya tugadi" (zanjirning oxirgi xabari).
Ko'rsatiladigan hodisalar: qo'l uchrashuvlari, mijoz stoldan olgani (yoki kassir qo'yganini
olgani), ikki kamera tasdiqlagan kassir tomoniga o'tish va ishdan tashqari vaqtdagi hamma hodisa
(`shown`); qolganlari panelda. Ko'rsatiladigan hodisasi yo'q sessiya zanjirga chiqmaydi.
Sessiyasiz hodisa (ishdan tashqari xodim) darhol alohida xabar bo'ladi (`messages.orphan`).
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
FEED_TYPES = ("desk_take", "desk_put", "desk_pass", "desk_cross", "hand_contact",
              "money_transfer", "handshake", "item_transfer")  # fmt: skip
HAND_TYPES = ("hand_contact", "money_transfer", "handshake", "item_transfer")
HAND_GAP_S = 2.0  # shundan uzoq ikki uchrashuv alohida hodisa (salomlashish, keyin pul)
# zanjirga kiradigan hodisalar: ishdan tashqari vaqtdagisi ham (uning o'z ogohlantirishi darhol
# alohida ketadi, zanjirda rasmi va videosi sessiya tugagach)
CHAIN_TYPES = (*FEED_TYPES, "after_hours")
CONFIRMED = (EventStatus.confirmed, EventStatus.changed)
LOOKBACK_H = 12
RENDER_WAIT_S = 8  # oxirgi segment diskka yozilib ulgurishi uchun
SETTLE_S = 10  # tugagandan keyin oxirgi hodisalar yozilib ulgurishi uchun
PENDING_WAIT_S = 600  # tekshirilayotgan hodisa shundan uzoq kutilmaydi
EVENT_LINES = 25  # xulosadagi hodisalar
MAX_MEETS = 10  # tugmali uchrashuv xabarlari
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
    """Xabarda ko'rsatiladigan hodisa (`app/desk/candidates.shown` qoidasi; eski yoki qo'lda
    o'zgartirilgan yozuvlarda turi bo'yicha)."""
    t, data = e.type.value, e.data or {}
    if data.get("missed"):
        return False  # admin keyin qo'shgan
    if t == "after_hours" or data.get("after_hours"):
        return True
    if t in HAND_TYPES:
        return True
    if t == "desk_cross":
        return len(data.get("cameras") or []) > 1
    if t == "desk_put":
        return bool(data.get("shown"))
    if t in ("desk_take", "desk_pass"):
        return data.get("to_role") in (None, "customer")
    return t in FEED_TYPES


def group_events(events: list[Event], gap_s: float) -> list[list[Event]]:
    """Ketma-ket kelgan bir xil hodisalar bitta guruh: orada boshqa tur bo'lmasin va tanaffus
    `gap_s` dan oshmasin (qo'l uchrashuvlarida `HAND_GAP_S`). `events` vaqt bo'yicha."""
    groups: list[list[Event]] = []
    for e in events:
        last = groups[-1][-1] if groups else None
        gap = min(gap_s, HAND_GAP_S) if e.type.value in HAND_TYPES else gap_s
        if (last is not None and last.type is e.type and _roles(last) == _roles(e)
                and (e.at - (last.ended_at or last.at)).total_seconds() <= gap):  # fmt: skip
            groups[-1].append(e)
        else:
            groups.append([e])
    return groups


def _roles(e: Event) -> tuple:
    d = e.data or {}
    return d.get("from_role"), d.get("to_role")


def _clock(dt: datetime) -> str:
    return dt.astimezone().strftime("%H:%M:%S")


SHORT = {"desk_take": "stoldan olish", "desk_put": "stolga qo'yish",
         "desk_pass": "stol orqali o'tkazish",
         "after_hours": "ishdan tashqari vaqtda odam", "desk_cross": "kassir tomoniga o'tish",
         "hand_contact": "qo'llar uchrashdi", "money_transfer": "pul oldi-berdi",
         "handshake": "so'rashish", "item_transfer": "narsa uzatish"}  # fmt: skip
LINES = {"hand_contact": "Qo'llar uchrashdi", "money_transfer": "Pul oldi-berdi",
         "handshake": "So'rashdi", "item_transfer": "Narsa uzatildi",
         "desk_cross": "Mijoz kassir tomoniga o'tdi",
         "after_hours": "Ishdan tashqari vaqtda odam"}  # fmt: skip
ROLE_NAME = {"cashier": "Kassir", "customer": "Mijoz", "staff": "Xodim", "other": "Kassir emas"}
ROLE_FROM = {"cashier": "kassirdan", "customer": "mijozdan"}
ROLE_TO = {"cashier": "kassirga", "customer": "mijozga"}
VIEWS = {"cashier": "faqat kassir kamerasi", "customer": "faqat mijoz kamerasi"}


def counts(groups: list[list[Event]]) -> str:
    """Hodisalar soni turi bo'yicha: "2× stoldan olish · 1× pul oldi-berdi"."""
    c = Counter(e.type.value for g in groups for e in g)
    return " · ".join(f"{n}× {SHORT.get(t, t)}" for t, n in c.most_common())


def _seen_by(group: list[Event]) -> str:
    views = {v for e in group for v in (e.data or {}).get("views") or []}
    if len(views) > 1 or any(len((e.data or {}).get("cameras") or []) > 1 for e in group):
        return "ikkala kamera tasdiqladi"
    return VIEWS.get(next(iter(views), ""), "")


def event_line(group: list[Event], names: dict[int, str] | None = None) -> str:
    """Xulosadagi bitta hodisa qatori."""
    e, data = group[0], group[0].data or {}
    t, frm, to = e.type.value, data.get("from_role"), data.get("to_role")
    if t == "desk_put":
        text = f"{ROLE_NAME.get(frm, 'Kimdir')} stolga qo'ydi"
    elif t == "desk_take":
        text = f"{ROLE_NAME.get(to, 'Mijoz')} stoldan oldi"
    elif t == "desk_pass":
        text = f"Stol orqali: {ROLE_FROM.get(frm, '?')} {ROLE_TO.get(to, '?')}"
    else:
        text = LINES.get(t, TITLES.get(t, ("", t))[1])
    if t in HAND_TYPES or t == "desk_cross":
        seen = _seen_by(group)
        text += f" ({seen})" if seen else ""
    if t in HAND_TYPES and frm in ("staff", "other"):
        name = (names or {}).get(data.get("giver_person_id") or 0)
        if frm == "staff":
            text += f" — bergan: xodim {escape(name)}" if name else " — bergan: xodim"
        else:
            text = f"⚠️ {text} — bergan: kassir emas" + (f" ({escape(name)})" if name else "")
    if data.get("ambiguous"):
        text += " — kimniki ekani noaniq"
    if direction_unclear(e):
        text += " (olish/qo'yish aniq emas)"
    return f"{_clock(e.at)} {text}" + (f" ×{len(group)}" if len(group) > 1 else "")


def _customer(db: Session, s: PersonSession, person: Person | None) -> str:
    if person is None:
        return "kimligi aniqlanmadi" if s.ambiguous else "yuzi ko'rinmadi"
    visits = db.scalar(
        select(func.count()).where(
            PersonSession.person_id == person.id, PersonSession.started_at <= s.started_at,
            PersonSession.close_reason.is_distinct_from(SessionCloseReason.merged))
    ) or 1  # fmt: skip
    return f"<b>{escape(person.name)}</b> ({visits}-tashrif)"


def cashier_of(db: Session, s: PersonSession, events: list[Event]) -> Person | None:
    """Sessiya kassiri; yozilmagan bo'lsa hodisalarda eng ko'p qatnashgan tanilgan kassir."""
    if s.cashier_person_id is not None:
        return db.get(Person, s.cashier_person_id)
    seen = Counter(
        p["person_id"] for e in events for p in (e.data or {}).get("persons") or []
        if p.get("role") == "cashier" and p.get("person_id")
    )  # fmt: skip
    for pid, _ in seen.most_common():
        if (p := db.get(Person, pid)) is not None:
            return p
    return None


def _place(s: PersonSession, events: list[Event]) -> str:
    tills = sorted({t for t in [s.till, *(e.till for e in events)] if t is not None})
    return ", ".join(f"{t}-kassa" for t in tills) or "kassa"


def _off_hours(events: list[Event]) -> bool:
    return any(e.type.value == "after_hours" or (e.data or {}).get("after_hours")
               for e in events)  # fmt: skip


def open_text(s: PersonSession, events: list[Event]) -> str:
    """Zanjir boshi."""
    lines = [f"🟢 <b>Sessiya boshlandi</b> {tag(s.id)}"]
    if _off_hours(events):
        lines.append("🚨 <b>Ishdan tashqari vaqt</b>")
    lines.append(f"{_place(s, events)} · {_local(s.started_at)}")
    return "\n".join(lines)


def summary_text(db: Session, s: PersonSession, person: Person | None, events: list[Event],
                 groups: list[list[Event]], panel: str = "") -> str:  # fmt: skip
    """To'liq xulosa: kim, qachon, kassir va hodisalar tartib bilan."""
    end = s.ended_at or datetime.now(UTC)
    cashier = cashier_of(db, s, events)
    start = s.started_at.astimezone()
    givers = {(e.data or {}).get("giver_person_id") for e in events} - {None}
    names = {p.id: p.name for p in db.scalars(select(Person).where(Person.id.in_(givers)))}
    lines = [f"🧾 <b>Kassa nazorati</b> · {_place(s, events)} · {tag(s.id)}"]
    if any(e.type.value in MONEY for e in events):
        lines.append("✅ <b>Hodisa: pul oldi-berdi</b>")
    lines += [
        f"Vaqt: {start:%d.%m.%Y} {_clock(s.started_at)}–{_clock(end)}"
        f" ({_dur((end - s.started_at).total_seconds())})",
        f"Mijoz: {_customer(db, s, person)}",
        f"Kassir: {escape(cashier.name) if cashier else 'aniqlanmadi'}",
    ]
    if s.entered_at is not None:
        left = f", chiqdi {_clock(s.left_at)}" if s.left_at is not None else ""
        lines.append(f"Xonaga kirdi {_clock(s.entered_at)}{left}")
    moments = [event_line(g, names) for g in groups]
    if len(moments) > EVENT_LINES:
        rest = len(moments) - EVENT_LINES
        moments = [*moments[:EVENT_LINES], f"… yana {rest} ta hodisa (panelda)"]
    lines += ["Hodisalar:", f"{_clock(s.started_at)} Sessiya ochildi", *moments,
              f"{_clock(end)} Sessiya yopildi"]  # fmt: skip
    if panel:
        lines.append(f'<a href="{escape(panel.rstrip("/"))}/sessions/{s.id}">Panelda ochish</a>')
    return "\n".join(lines)


def close_text(s: PersonSession, events: list[Event], groups: list[list[Event]]) -> str:
    """Zanjir oxiri (videolardan keyin)."""
    end = s.ended_at or datetime.now(UTC)
    lines = [f"🔴 <b>Sessiya tugadi</b> {tag(s.id)}",
             f"{_place(s, events)} · {_clock(end)}"
             f" ({_dur((end - s.started_at).total_seconds())})"]  # fmt: skip
    if summary := counts(groups):
        lines.append(f"📊 {summary}")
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


def till_cameras(db: Session, s: PersonSession, events: list[Event],
                 roles=(CameraRole.cashier, CameraRole.customer)) -> list[Camera]:  # fmt: skip
    """Sessiya kassasining kameralari (yozuvi yoqilgan): avval kassirniki, keyin mijozniki."""
    cams = db.scalars(select(Camera).where(Camera.record.is_(True), Camera.role.in_(roles))).all()
    tills = {t for t in [s.till, *(e.till for e in events)] if t is not None}
    cams = [c for c in cams if c.till in tills] or list(cams)
    return sorted(cams, key=lambda c: (roles.index(c.role), c.id))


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


def session_photos(
    db: Session, s: PersonSession, person: Person | None, events: list[Event]
) -> list[str | None]:
    """Sessiya rasmi: faqat yuz, mijoz kamerasidan (`till_cameras`), shu sessiya vaqtida. Tana
    rasmi yo'q (eshik kamerasi tanasi kerak emas). Mijoz kamerasidan yuz bo'lmasa eng yaxshi
    saqlangan yuz qoladi."""
    cams = [c.id for c in till_cameras(db, s, events, (CameraRole.customer,))]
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
                  post_s: float = 10, pre_s: float = 10) -> int:  # fmt: skip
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
    if not rows and chat.approved_at is not None and s.ended_at < chat.approved_at:
        return 0  # chatga ruxsat keyin berilgan: eski sessiyalar unga yog'ilmasin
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
        root = _queue(db, chat, s.id, "open", open_text(s, events))
        added += 1
    if not any(r.kind == "summary" for r in rows):
        photo = compose(session_photos(db, s, person, events), _session_dir(s.id) / "open.jpg")
        _queue(db, chat, s.id, "summary", summary_text(db, s, person, events, groups,
                                                       cfg.panel_url), root=root,
               image=photo)  # fmt: skip
        added += 1
        meets = [g for g in groups if g[0].type.value in HAND_TYPES]
        for g in meets[:MAX_MEETS]:
            _queue(db, chat, s.id, "meet", f"{event_line(g)} · {tag(s.id)}", root=root,
                   image=event_image(g[0], s.id), event_id=g[0].id,
                   meta={"buttons": True, "events": [e.id for e in g]})  # fmt: skip
            added += 1
        others = [g for g in groups if g[0].type.value not in HAND_TYPES]
        album = [p for g in others if (p := event_image(g[0], s.id))][:ALBUM_MAX]
        if album:
            text = "\n".join(event_line(g) for g in others[:ALBUM_MAX])
            _queue(db, chat, s.id, "album", f"{text}\n{tag(s.id)}", root=root,
                   meta={"album": album})  # fmt: skip
            added += 1
    if cfg.send_video:
        # kassa sessiyasi odam kelgan paytdan boshlanadi; vision tashrifi hodisadan oldin ochilgan
        start = s.started_at.timestamp() - (pre_s if s.till is not None else 0)
        # chiqib ketgan payt (qaytmagan bo'lsa sessiya shu vaqt bilan yopiladi) + `post_exit_s`
        end = s.ended_at.timestamp() + post_s
        spans = windows(start, end)
        for cam in till_cameras(db, s, events):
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
    _queue(db, chat, s.id, "close", close_text(s, events, groups), root=root)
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

        times = get_setting(db, SESSIONS_KEY, SessionSettings)
        since = max(state.since, now - timedelta(hours=LOOKBACK_H))
        sessions = db.scalars(
            select(PersonSession).where(PersonSession.started_at >= since)
            .order_by(PersonSession.id)
        ).all()  # fmt: skip
        for s in sessions:
            for chat in chats:
                total += _plan_session(db, cfg, chat, s, now, times.post_exit_s, times.pre_event_s)
    db.commit()
    return total


# --- video --------------------------------------------------------------------


def _rendered(db: Session, m: TelegramMessage) -> list[Path] | None:
    """Shu sessiya, kamera va oraliq videosi boshqa chat uchun tayyorlangan bo'lsa uning qismlari.
    Fayllar bitta papkada bir xil nomli: qayta tayyorlash boshqa chatning hali yuborilmagan
    videosini o'chirib yozadi (yuborilayotgan payt to'g'ri kelsa video yo'qoladi)."""
    meta = m.meta or {}
    key = ("camera_id", "start", "end", "tag")
    rows = db.scalars(select(TelegramMessage).where(
        TelegramMessage.session_id == m.session_id, TelegramMessage.kind == "video",
        TelegramMessage.media_type == "video", TelegramMessage.id != m.id)).all()  # fmt: skip
    rows = [r for r in rows if all((r.meta or {}).get(k) == meta.get(k) for k in key)]
    if not rows:
        return None
    origin = (rows[0].meta or {}).get("origin")
    same = sorted((r for r in rows if (r.meta or {}).get("origin") == origin),
                  key=lambda r: (r.meta or {}).get("part", 0))  # fmt: skip
    parts = [Path(r.media_path) for r in same if r.media_path]
    return parts if parts and all(p.is_file() for p in parts) else None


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
    parts = _rendered(db, m)  # boshqa chat uchun tayyorlangani qayta tayyorlanmaydi
    try:
        parts = parts or render(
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
