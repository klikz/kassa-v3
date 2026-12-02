"""Tugagan kassa sessiyasini bazaga yozish: sessiya va uning hodisalari.

Ko'rsatiladigan hodisalar `pending` holatda yoziladi: rasm va kliplari tayyor bo'lgach
(`app/desk/media.py`) `confirmed` bo'ladi, Telegram zanjiri shuni kutadi. Takror
yozilmaydi (jarayon qayta ishga tushib loglarni qayta o'qisa ham).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.desk.desk import EVENT_TYPES, DeskSession, Moment, Stranger
from app.logic.accuracy import THRESHOLDS_KEY, EventThresholds
from app.logic.confcal import SETTINGS_KEY as CAL_KEY
from app.logic.confcal import Calibration
from app.storage.models import (
    Event,
    EventStatus,
    EventType,
    Floorplan,
    Person,
    PersonRole,
    PersonSession,
    SessionCloseReason,
    SessionStatus,
)
from app.storage.settings import get_setting

SEVERITY = {"desk_cross": 3, "desk_take": 2, "desk_pass": 2, "desk_put": 1, "hand_contact": 2}
SAME_S = 1.0  # shundan yaqin boshlangan bir turdagi hodisa - o'sha hodisa
BOTH_CONF, ONE_CONF = 0.9, 0.6  # ikkala kamera / bitta kamera ko'rgan


@dataclass
class Saved:
    session_id: int | None
    event_ids: list[int] = field(default_factory=list)
    notify: list[int] = field(default_factory=list)  # sessiyasiz, darhol yuboriladigan


def _dt(t: float) -> datetime:
    return datetime.fromtimestamp(t, UTC)


def _active_floorplan(db: Session) -> int | None:
    return db.scalar(select(Floorplan.id).order_by(Floorplan.id.desc()).limit(1))


def already(db: Session, till: int | None, m: Moment) -> bool:
    lo, hi = _dt(m.start - SAME_S), _dt(m.start + SAME_S)
    # turi keyin o'zgargan bo'lishi mumkin (model yoki odam belgilagan): vaqti va treklari bo'yicha
    cond = [Event.at >= lo, Event.at <= hi]
    cond.append(Event.till == till if till is not None else Event.till.is_(None))
    for e in db.scalars(select(Event).where(*cond)):
        data = e.data or {}
        kind = data.get("retyped_from") or e.type.value
        if data.get("desk") and kind == EVENT_TYPES[m.kind] and data.get("tracks") == _tracks(m):
            return True
    return False


def _tracks(m: Moment) -> dict[str, list]:
    out = {}
    for side, view in m.features.items():
        if side in ("cashier", "customer") and isinstance(view, dict):
            out[side] = [view.get("giver"), view.get("taker", view.get("track"))]
    return out


def confidence(m: Moment) -> float:
    return BOTH_CONF if len(m.views) > 1 else ONE_CONF


def save(db: Session, s: DeskSession, cams: dict[str, str], pid: int | None,
         entered: float | None = None, left: float | None = None,
         models: dict[str, str] | None = None) -> Saved:  # fmt: skip
    """`cams`: tomon -> kamera. `pid`: mijoz (vaqtinchalik raqami haqiqiysiga almashtirilgan).
    Commit chaqiruvchida."""
    moments = [m for m in s.moments if not already(db, s.till, m)]
    thresholds = get_setting(db, THRESHOLDS_KEY, EventThresholds)
    cal = get_setting(db, CAL_KEY, Calibration)
    scored = []
    for m in moments:
        kind = EVENT_TYPES[m.kind]
        conf = round(cal.apply(kind, confidence(m)), 3)
        cam = cams.get(m.views[0]) if m.views else None
        ok = conf >= thresholds.get(kind, cam or "")
        scored.append((m, kind, conf, ok))
    if not any(m.shown and ok for m, _k, _c, ok in scored):
        return Saved(None)
    person = db.get(Person, pid) if pid is not None and pid > 0 else None
    if person is not None and (person.is_deleted or person.merged_into_id):
        person = db.get(Person, person.merged_into_id) if person.merged_into_id else None
    staff = person is not None and person.role is not PersonRole.guest
    cashier = db.get(Person, s.cashier_pid) if (s.cashier_pid or 0) > 0 else None
    row = None
    if not staff:  # xodimga sessiya ochilmaydi (ishdan tashqari hodisasi alohida xabar)
        row = _session(db, s, person, cashier, entered, left)
    out = Saved(row.id if row is not None else None)
    for m, kind, conf, ok in scored:
        e = _event(m, kind, conf, s, cams, row, person, cashier)
        e.data = {**(e.data or {}), "models": models or {}}
        if not ok:
            e.status = EventStatus.rejected
            e.stage2_result = {"verdict": "rejected", "reason": "chegaradan past"}
        elif not m.shown:
            e.status = EventStatus.confirmed  # panelda turadi: rasm va klip tayyorlanmaydi
        db.add(e)
        db.flush()
        if ok and m.shown:
            out.event_ids.append(e.id)
        if row is None and ok and m.shown:
            out.notify.append(e.id)
    return out


def _session(db: Session, s: DeskSession, person, cashier, entered, left) -> PersonSession:
    start, end = _dt(s.start), _dt(s.end)
    row = None
    if s.customer.db is not None:  # ishdan tashqari: vision tashrifi allaqachon yozilgan
        row = db.get(PersonSession, s.customer.db)
    if row is None:
        row = PersonSession(status=SessionStatus.closed, started_at=start, ended_at=end,
                            close_reason=SessionCloseReason.timeout,
                            floorplan_id=_active_floorplan(db))  # fmt: skip
        db.add(row)
    else:
        row.started_at = min(row.started_at, start)
        if row.ended_at is not None:
            row.ended_at = max(row.ended_at, end)
    row.till = s.till
    row.cashier_person_id = cashier.id if cashier is not None else None
    if person is not None:
        row.person_id, row.faceless = person.id, False
        person.last_seen_at = max(filter(None, [person.last_seen_at, end]))
    row.ambiguous = row.ambiguous or any(m.ambiguous for m in s.moments)
    row.entered_at = _dt(entered) if entered is not None else row.entered_at
    row.left_at = _dt(left) if left is not None else row.left_at
    if left is not None and row.close_reason is SessionCloseReason.timeout:
        row.close_reason = SessionCloseReason.exit_line
    db.flush()
    return row


def _event(m: Moment, kind: str, conf: float, s: DeskSession, cams, row, person,
           cashier) -> Event:  # fmt: skip
    cameras = [cams[v] for v in m.views if v in cams]
    from_role, to_role, me = m.from_role, m.to_role, "customer"
    if row is None and person is not None and person.role is not PersonRole.guest:
        # xodimning o'z harakati (ishdan tashqari, sessiyasiz): dvigatel uni "mijoz" deb ko'radi
        me = "cashier" if person.role is PersonRole.cashier else "staff"
        from_role, to_role = (me if r == "customer" else r for r in (from_role, to_role))
    persons: list[dict[str, Any]] = [
        {
            "role": me,
            "person_id": person.id if person else None,
            "session_id": row.id if row is not None else None,
        }
    ]
    # xodimning o'z harakatida boshqa ishtirokchi yo'q
    if me == "customer" and "cashier" in (m.from_role, m.to_role):
        persons.append({"role": "cashier", "person_id": cashier.id if cashier else None})
    elif me == "customer" and m.from_role in ("other", "staff"):
        persons.append({"role": m.from_role, "person_id": m.giver_pid})
    data: dict[str, Any] = {
        "desk": True, "persons": persons, "cameras": cameras, "ambiguous": m.ambiguous,
        "from_role": from_role, "to_role": to_role, "views": m.views, "shown": m.shown,
        "tracks": _tracks(m), "features": {k: v for k, v in m.features.items() if k != "judge"},
    }  # fmt: skip
    if m.features.get("judge"):
        data["judge"] = m.features["judge"]
    if m.giver_pid is not None:
        data["giver_person_id"] = m.giver_pid
    if s.off_hours:
        data["after_hours"] = True
    return Event(
        type=EventType(kind), at=_dt(m.start), ended_at=_dt(m.end),
        camera_id=cameras[0] if cameras else None, till=s.till,
        session_id=row.id if row is not None else None,
        person_id=person.id if person is not None else None,
        owner_unknown=person is None and m.ambiguous, confidence=conf,
        methods=["NOANIQ"] if m.ambiguous else None, severity=SEVERITY.get(kind, 1),
        status=EventStatus.pending, data=data,
    )  # fmt: skip


def save_stranger(db: Session, x: Stranger, camera_id: str | None) -> Event | None:
    """Begona odam kassir joyida: hodisa va darhol xabar (commit chaqiruvchida)."""
    person = db.get(Person, x.pid) if x.pid > 0 else None
    if person is not None and person.role is not PersonRole.guest:
        return None  # shu orada xodim qilib belgilangan
    recent = select(Event.id).where(
        Event.type == EventType.stranger, Event.at >= _dt(x.at) - timedelta(minutes=10),
        or_(Event.person_id == x.pid, Event.person_id.is_(None)), Event.till == x.till)  # fmt: skip
    if db.scalar(recent.limit(1)) is not None:
        return None
    e = Event(type=EventType.stranger, at=_dt(x.at), till=x.till, camera_id=camera_id,
              person_id=person.id if person else None, severity=3, confidence=1.0,
              status=EventStatus.confirmed, data={"desk": True})  # fmt: skip
    db.add(e)
    db.flush()
    return e
