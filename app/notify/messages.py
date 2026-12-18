"""Telegram xabar matnlari (HTML): hodisa, shaxs, usul, ishonch, joy va vaqt.

Barcha hodisalar shu yerdan matn oladi va `notify_event` orqali navbatga qo'yiladi:
chatlar hodisa turi bo'yicha filtrlanadi, rasm chat sozlamasiga qarab qo'shiladi.
Foydalanuvchi kiritgan matn (ism, kamera nomi) HTML uchun ekranlanadi.
"""

from __future__ import annotations

from datetime import datetime
from html import escape as _escape
from typing import Any

from sqlalchemy.orm import Session

from app.storage.models import (
    Camera,
    Event,
    EventStatus,
    EventType,
    Person,
    PersonRole,
    PersonSession,
)

TITLES: dict[str, tuple[str, str]] = {
    "after_hours": ("🚨", "Ishdan tashqari vaqtda xonada odam"),
    "desk_take": ("⚠️", "Mijoz stoldan narsa oldi"),
    "desk_put": ("📥", "Mijoz stolga narsa qo'ydi"),
    "desk_pass": ("↔️", "Stol orqali o'tkazildi"),
    "desk_cross": ("⚠️", "Stol chegarasidan o'tildi"),
    "stranger": ("🚨", "Xodim bo'lmagan odam kassir joyida"),
    "hand_contact": ("✋", "Qo'llar uchrashdi"),
    "money_transfer": ("💵", "Pul uzatildi"),
    "handshake": ("🤝", "Qo'l berib ko'rishish"),
    "item_transfer": ("📦", "Narsa uzatildi"),
    "session_open": ("➡️", "Sessiya ochildi"),
    "session_close": ("⬅️", "Sessiya tugadi"),
    "camera_offline": ("📵", "Kamera uzildi"),
    "camera_blocked": ("🚫", "Kamera to'silgan yoki yopilgan"),
    "camera_frozen": ("🧊", "Kamera kadri qotib qoldi"),
    "camera_moved": ("↔️", "Kamera surilgan, kalibrovka buzilgan bo'lishi mumkin"),
}
RECOVERED = {
    "camera_offline": "Kamera qayta ulandi",
    "camera_blocked": "Kamera yana ko'ryapti",
    "camera_frozen": "Kamera kadri yana yangilanyapti",
    "camera_moved": "Kamera joyiga qaytdi",
}
METHODS = {"YUZ": "yuz", "KIYIM": "kiyim", "POL": "joylashuv", "KUZATUV": "kuzatuv",
           "JOY": "joy va vaqt", "QO'LDA": "qo'lda", "NOANIQ": "noaniq"}  # fmt: skip
ROLES = {PersonRole.cashier: "kassir", PersonRole.staff: "kassa xodimi", PersonRole.guest: "mehmon"}
CLOSE = {"exit_line": "eshikdan chiqdi", "timeout": "ko'rinmay qoldi", "manual": "to'xtatildi",
         "split": "bo'lindi", "merged": "birlashtirildi"}  # fmt: skip


def escape(text: str) -> str:
    """Matn uchun HTML ekranlash (Telegram HTML rejimida apostrof ekranlanmaydi)."""
    return _escape(text, quote=False)


ROLE_UZ = {"cashier": "kassir", "customer": "mijoz", "staff": "xodim",
           "other": "kassir emas", None: "noma'lum"}  # fmt: skip


def _dur(s: float) -> str:
    s = int(s)
    h, m = divmod(s // 60, 60)
    return f"{h} soat {m} daq" if h else f"{m} daq {s % 60} s" if m else f"{s} s"


def _local(dt: datetime) -> str:
    return dt.astimezone().strftime("%d.%m.%Y %H:%M:%S")


def person_line(person: Person | None, session: PersonSession | None, methods, conf) -> str:
    if person is not None:
        who = f"<b>{escape(person.name)}</b> ({ROLES.get(person.role, person.role.value)})"
    else:
        who = "<b>Noma'lum</b> (yuzi tanilmagan)"
    if session is not None:
        who += f", sessiya S{session.id}" + (" (noaniq)" if session.ambiguous else "")
    line = f"👤 {who}"
    if methods:
        m = ", ".join(METHODS.get(x, x) for x in methods)
        line += f"\n🔎 Tanish usuli: {m}" + (f", ishonch {round(conf * 100)}%" if conf else "")
    return line


def direction_unclear(e: Event) -> bool:
    """Stoldan olish/qo'yish yo'nalishi na kameralar, na 2-bosqich bilan aniqlanmagan."""
    if e.type.value not in ("desk_take", "desk_put") or not (e.data or {}).get(
            "direction_uncertain"):  # fmt: skip
        return False
    check = (e.stage2_result or {}).get("direction_check")
    return check is None or abs(check) < 0.15


def event_text(
    e: Event,
    *,
    person: Person | None = None,
    session: PersonSession | None = None,
    camera: Camera | None = None,
    panel_url: str = "",
    recovered: bool = False,
) -> str:
    t = e.type.value
    icon, title = TITLES.get(t, ("ℹ️", t))
    if recovered:
        icon, title = "✅", RECOVERED.get(t, "Tiklandi")
    data: dict[str, Any] = e.data or {}
    lines = [f"{icon} <b>{escape(title)}</b>"]
    when = e.ended_at if recovered and e.ended_at else e.at
    lines.append(f"🕒 {_local(when)}")
    place = []
    if e.till:
        place.append(f"{e.till}-kassa")
    if camera is not None:
        place.append(f"kamera: {escape(camera.name)}")
    elif e.camera_id:
        place.append(f"kamera: {escape(e.camera_id)}")
    if place:
        lines.append("📍 " + ", ".join(place))
    if t.startswith("camera_"):
        if recovered and e.ended_at:
            lines.append(f"⏱ Muammo davomiyligi: {_dur((e.ended_at - e.at).total_seconds())}")
    else:
        methods = e.methods
        conf = e.confidence
        if not methods and session is not None:
            methods = data.get("methods")
        lines.append(person_line(person, session, methods, conf))
    persons = data.get("persons") or []
    if (
        t
        in (
            "hand_contact",
            "desk_take",
            "desk_put",
            "desk_pass",
            "desk_cross",
            "money_transfer",
            "handshake",
            "item_transfer",
        )
        and persons
    ):
        who = ", ".join(
            ROLE_UZ.get(p.get("role"), str(p.get("role")))
            + (f" (S{p['session_id']})" if p.get("session_id") else "")
            for p in persons
        )
        lines.append(f"👥 Ishtirokchilar: {who}" + (" — NOANIQ" if data.get("ambiguous") else ""))
    s2 = e.stage2_result or {}
    if t == "desk_cross" and s2.get("item_taken"):
        lines.append("❗ Kassir tomonidan narsa olingan")
    if direction_unclear(e):
        lines.append("↔️ Olindimi yoki qo'yildimi, aniq emas (videoni ko'ring)")
    if s2.get("direction") and s2.get("direction") != "aniq emas" and t != "handshake":
        lines.append(f"↪️ Yo'nalish: {escape(str(s2['direction']))}")
    if t == "after_hours" and data.get("reason"):
        lines.append(f"ℹ️ Tasdiq: {escape(str(data['reason']))}")
    if t == "session_close":
        if data.get("duration_s") is not None:
            lines.append(f"⏱ Davomiyligi: {_dur(data['duration_s'])}")
        if data.get("reason"):
            lines.append(f"ℹ️ {CLOSE.get(data['reason'], data['reason'])}")
    elif (t not in ("session_open", "after_hours", "stranger") and not t.startswith("camera_")
          and e.confidence):  # fmt: skip
        lines.append(f"📊 Hodisa ishonchi: {round(e.confidence * 100)}%")
    if panel_url:
        url = _escape(panel_url.rstrip("/"), quote=True)
        lines.append(f'<a href="{url}/events/{e.id}">Panelda ochish</a>')
    return "\n".join(lines)


IMAGE_DELAY_S = 5.0  # rasm kelmaganda xabar shuncha vaqt kutadi (notifier to'ldiradi)


def notify_event(db: Session, e: Event, *, recovered: bool = False) -> int:
    """Hodisani ruxsat berilgan chatlarga navbatga qo'yadi (commit chaqiruvchida).
    Qaytaradi: navbatga qo'yilgan xabarlar soni."""
    from app.notify.sessionfeed import FEED_TYPES, event_image
    from app.notify.telegram import enqueue, load_settings

    cfg = load_settings(db)
    session = db.get(PersonSession, e.session_id) if e.session_id else None
    pid = e.person_id or (session.person_id if session else None)
    person = db.get(Person, pid) if pid else None
    camera = db.get(Camera, e.camera_id) if e.camera_id else None
    text = event_text(e, person=person, session=session, camera=camera,
                      panel_url=cfg.panel_url, recovered=recovered)  # fmt: skip
    # zanjir yoqilgan bo'lsa sessiya va stol hodisalari (qo'l uchrashuvi ham) sessiya tugagach
    # zanjirda ketadi; faqat sessiyasi yo'q hodisa (ishdan tashqari xodim) alohida xabar bo'ladi
    if cfg.session_feed and e.type.value in (*FEED_TYPES, "session_open", "session_close"):
        if not orphan(e):
            return 0
        text += "\nℹ️ Mijoz sessiyasi yo'q: alohida xabar"
    image = None if recovered else e.image_path
    if image:
        image = event_image(e, None) or image  # kontur bilan chizilgan nusxa
    delay = 0.0
    if image is None and e.status is EventStatus.pending:
        # rasmni MediaWorker tayyorlamoqda: xabar biroz kutadi, notifier keyin to'ldiradi
        delay = IMAGE_DELAY_S
    msgs = enqueue(db, text, image_path=image, event_id=e.id, delay_s=delay)
    return len(msgs)


def orphan(e: Event) -> bool:
    """Zanjirga tushmaydigan, lekin ko'rsatiladigan hodisa: sessiyasi yo'q."""
    from app.notify.sessionfeed import FEED_TYPES, shown

    return e.session_id is None and e.type.value in FEED_TYPES and shown(e)


__all__ = ["EventType", "event_text", "notify_event"]
