"""Sessiya menejeri hodisalarini bazaga yozish: sessiyalar, bog'lanishlar, treklar, namunalar.

Tashrif bazaga darhol yozilmaydi: hodisalari xotirada yig'iladi va `activate` chaqirilgandagina
(tasdiqlangan stol, qo'l yoki ishdan tashqari hodisa) sessiya yaratilib, yig'ilganlar tartib
bilan yoziladi. Sessiya (va uning videosi) birinchi hodisadan `pre_event_s` oldin boshlanadi,
odam undan keyinroq kirgan bo'lsa ham (video hodisa oldidagi holatni ko'rsatsin).
Hodisasiz tashrif yopilgach unutiladi: na sessiya, na xabar, na video qoladi.

Xodimga (kassir, kassa xodimi) sessiya ochilmaydi: tashrif yuzidan xodim deb tanilgan bo'lsa
`activate` hech narsa yaratmaydi. Sessiya yozilgandan keyin xodim ekani ma'lum bo'lsa, u
o'chiriladi va hodisalari boshqa nomzod sessiyaga o'tkaziladi (yo'q bo'lsa sessiyasiz qoladi).
Hodisa sessiya yopilgandan keyin bo'lgan bo'lsa (`CLOSE_SLACK_S` dan ortiq), unga
bog'lanmaydi: bu boshqa odamning hodisasi (masalan eskirgan trek ma'lumoti orqali kelgan).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.orm import Session as DbSession

from app.config import get_settings
from app.logic.appearance import AppearanceObs
from app.logic.sessions import NOANIQ, SessionEvent
from app.storage.faces import to_bytes
from app.storage.models import (
    AppearanceSample,
    Event,
    EventType,
    Person,
    PersonSession,
    SessionCloseReason,
    SessionLink,
    SessionStatus,
    Track,
)

MAX_SAMPLES = 12  # sessiyadagi kiyim namunalari
KEEP_CLOSED_S = 600  # yopilgan tashrifga hodisa tasdig'i shuncha kutiladi
CLOSE_SLACK_S = 3.0  # hodisa sessiya yopilganidan shuncha keyin bo'lsa ham o'shaniki
GUEST_ROLE = "mehmon"


@dataclass
class Visit:
    """Hali bazaga yozilmagan tashrif."""

    opened: SessionEvent
    # (hodisa, o'sha paytdagi kameralar, kiyim namunalari)
    items: list[tuple[SessionEvent, dict[str, int], list[AppearanceObs]]] = field(
        default_factory=list
    )
    closed_at: float | None = None
    samples: int = 0

    def add(self, e: SessionEvent, cams: dict[str, int], samples: list[AppearanceObs]) -> None:
        samples = sorted(samples, key=lambda x: -x.quality)[: min(3, MAX_SAMPLES - self.samples)]
        self.samples += len(samples)
        self.items.append((e, cams, samples))
        if e.kind == "close":
            self.closed_at = e.ts


def _dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, UTC)


def appearance_dir() -> Path:
    return get_settings().data_dir / "appearance"


class SessionStore:
    """Mantiqiy sessiya raqami (sid) -> bazadagi `sessions.id`."""

    def __init__(
        self, floorplan_id: int | None = None, model_name: str = "", pre_event_s: float = 10
    ) -> None:
        self.pre_event_s = pre_event_s
        self.visits: dict[int, Visit] = {}  # bazaga yozilmagan tashriflar
        self.aliases: dict[int, int] = {}  # birlashib ketgan sid -> qolgani
        self.db_ids: dict[int, int] = {}
        self.closed_ids: dict[int, int] = {}  # yopilgan sessiyalar: sid -> sessions.id
        self.link_ids: dict[tuple[int, int], int] = {}  # (sid, gid) -> session_links.id
        self.superseded: dict[int, int] = {}  # gid -> bekor qilingan link id
        self.floorplan_id = floorplan_id
        self.model_name = model_name
        self.pending_notify: list[Event] = []
        self.staff_sids: set[int] = set()  # yuzidan xodim deb tanilgan tashriflar
        # vaqtinchalik (manfiy) mehmon raqami -> bazadagi shaxs (`FaceStage.materialize`)
        self.resolver: Callable[[int | None], int | None] = lambda pid: pid

    def apply(
        self,
        db: DbSession,
        events: list[SessionEvent],
        cameras_of: dict[int, dict[str, int]],
        samples_of: dict[int, list[AppearanceObs]] | None = None,
    ) -> None:
        """cameras_of: gid -> {kamera: mahalliy trek}; samples_of: gid -> kiyim namunalari."""
        self.pending_notify: list[Event] = []
        samples_of = samples_of or {}
        for e in events:
            if e.kind in ("person", "person_revoked"):
                self._staff_mark(db, e)
            if e.kind == "open":
                self.visits[e.sid] = Visit(e)
            elif e.kind == "merge":
                self._merge_any(db, e)
            elif e.sid in self.visits:
                cams = dict(cameras_of.get(e.gid, {})) if e.gid is not None else {}
                samples = samples_of.get(e.gid, []) if e.gid is not None else []
                self.visits[e.sid].add(e, cams, samples)
            else:
                self._write(db, e, cameras_of, samples_of)
        if events:
            self._forget(max(e.ts for e in events))
        self._notify(db)

    def activate(self, db: DbSession, sid: int, at: float) -> int | None:
        """`at` vaqtidagi hodisa uchun sessiyani yaratadi (yoki borini qaytaradi)."""
        self.pending_notify = []
        sid = self.resolve(sid)
        if sid in self.staff_sids:
            return None  # xodimga sessiya ochilmaydi
        pk = self._activate(db, sid, at - self.pre_event_s, at)
        self._notify(db)
        return pk

    def resolve(self, sid: int) -> int:
        while sid in self.aliases:
            sid = self.aliases[sid]
        return sid

    def _activate(self, db: DbSession, sid: int, start: float,
                  at: float | None = None) -> int | None:  # fmt: skip
        visit = self.visits.get(sid)
        if (
            visit is not None
            and at is not None
            and visit.closed_at is not None
            and at > visit.closed_at + CLOSE_SLACK_S
        ):
            return None  # tashrif tugagandan keyingi hodisa uniki emas
        self.visits.pop(sid, None)
        if visit is None:
            row = self._row(db, sid)
            if row is None and sid in self.closed_ids:
                row = db.get(PersonSession, self.closed_ids[sid])
            if row is None:
                return None
            if (
                at is not None
                and row.ended_at is not None
                and _dt(at) > row.ended_at + timedelta(seconds=CLOSE_SLACK_S)
            ):
                return None
            if _dt(start) < row.started_at:  # oldinroq bo'lgan hodisa kech tasdiqlandi
                self._move_start(db, row, _dt(start))
            return row.id
        o = visit.opened
        if visit.closed_at is not None:
            start = min(start, visit.closed_at)
        self._open(db, SessionEvent("open", sid, start, o.gid, o.data))
        pk = self.db_ids[sid]
        for e, cams, samples in visit.items:
            gid = e.gid
            self._write(db, e, {gid: cams} if gid is not None else {},
                        {gid: samples} if gid is not None else {})  # fmt: skip
        return pk

    def _move_start(self, db: DbSession, row: PersonSession, start: datetime) -> None:
        row.started_at = start
        opening = (Event.session_id == row.id, Event.type == EventType.session_open)
        db.execute(update(Event).where(*opening).values(at=start))

    def _write(self, db, e: SessionEvent, cameras_of, samples_of) -> None:
        getattr(self, f"_{e.kind}", self._skip)(db, e, cameras_of, samples_of)

    def _notify(self, db: DbSession) -> None:
        if self.pending_notify:
            from app.notify.messages import notify_event

            db.flush()
            for ev in self.pending_notify:
                notify_event(db, ev)  # faqat shu turni tanlagan chatlarga
            self.pending_notify = []

    def _forget(self, now: float) -> None:
        old = [sid for sid, v in self.visits.items()
               if v.closed_at is not None and now - v.closed_at > KEEP_CLOSED_S]  # fmt: skip
        for sid in old:
            del self.visits[sid]
        if old:
            self.aliases = {a: b for a, b in self.aliases.items() if b not in old}

    def _merge_any(self, db: DbSession, e: SessionEvent) -> None:
        """Birlashish: tashriflarning biri yoki ikkalasi hali yozilmagan bo'lishi mumkin."""
        drop = e.data.get("merged")
        if drop is None:
            return
        keep_v, drop_v = self.visits.get(e.sid), self.visits.get(drop)
        if drop_v is None:  # birlashayotgani bazada bor
            if keep_v is not None:
                row = self._row(db, drop)
                if row is None:
                    return
                self._activate(db, e.sid, row.started_at.timestamp())
            self._merge(db, e)
        else:
            del self.visits[drop]
            moved = [x for x in drop_v.items if x[0].kind not in ("close", "exit", "resume")]
            for ev, cams, samples in moved:
                ev = SessionEvent(ev.kind, e.sid, ev.ts, ev.gid, ev.data)
                if keep_v is not None:
                    keep_v.add(ev, cams, samples)
                else:
                    gid = ev.gid
                    self._write(db, ev, {gid: cams} if gid is not None else {},
                                {gid: samples} if gid is not None else {})  # fmt: skip
            if keep_v is not None:  # kirish vaqti: ikkalasining eng ertasi
                o = keep_v.opened
                keep_v.opened = SessionEvent(
                    o.kind, o.sid, min(o.ts, drop_v.opened.ts), o.gid, o.data
                )
                keep_v.items.sort(key=lambda x: x[0].ts)
        self.aliases[drop] = e.sid

    def _skip(self, *_a) -> None:
        return None

    def _staff_mark(self, db: DbSession, e: SessionEvent) -> None:
        """Tashrif shaxsi xodimmi: belgilanadi; sessiya yozilgan bo'lsa o'chiriladi."""
        sid = self.resolve(e.sid)
        pid = e.data.get("person_id")
        if e.kind == "person_revoked":
            self.staff_sids.discard(sid)
            return
        # manfiy raqam: bazaga hali yozilmagan vaqtinchalik mehmon
        p = db.get(Person, pid) if pid is not None and pid > 0 else None
        if p is None or p.role.value == GUEST_ROLE:
            self.staff_sids.discard(sid)
            return
        self.staff_sids.add(sid)
        row = self._row(db, sid)
        if row is not None:
            self.drop_staff_session(db, row)
            self.db_ids.pop(sid, None)
            self.link_ids = {k: v for k, v in self.link_ids.items() if k[0] != sid}

    @staticmethod
    def drop_staff_session(db: DbSession, row: PersonSession) -> int:
        """Xodim sessiyasini o'chiradi; hodisalari boshqa nomzod sessiyaga o'tadi.
        Qaytaradi: ko'chirilgan (yoki sessiyasiz qolgan) hodisalar soni."""
        moved = 0
        for ev in db.scalars(select(Event).where(Event.session_id == row.id)):
            if ev.type in (EventType.session_open, EventType.session_close):
                db.delete(ev)
                continue
            others = [c for c in ev.candidate_session_ids or [] if c != row.id]
            ev.session_id = next((c for c in others if db.get(PersonSession, c)), None)
            ev.candidate_session_ids = others or None
            ev.data = {**(ev.data or {}), "staff_session_removed": row.id}
            moved += 1
        db.execute(update(PersonSession).where(PersonSession.split_from_id == row.id)
                   .values(split_from_id=None))  # fmt: skip
        db.flush()
        own = select(SessionLink.id).where(SessionLink.session_id == row.id)
        db.execute(update(SessionLink).where(SessionLink.superseded_by_id.in_(own))
                   .values(superseded_by_id=None))  # fmt: skip
        for model in (SessionLink, AppearanceSample):
            db.execute(delete(model).where(model.session_id == row.id))
        db.execute(update(Track).where(Track.session_id == row.id).values(session_id=None))
        db.execute(delete(PersonSession).where(PersonSession.id == row.id))
        db.expunge(row)
        return moved

    def _row(self, db: DbSession, sid: int) -> PersonSession | None:
        pk = self.db_ids.get(sid)
        return db.get(PersonSession, pk) if pk else None

    def _open(self, db, e: SessionEvent, *_) -> None:
        row = PersonSession(
            status=SessionStatus.open, started_at=_dt(e.ts), faceless=True,
            ambiguous=False, floorplan_id=self.floorplan_id,
        )  # fmt: skip
        db.add(row)
        db.flush()
        self.db_ids[e.sid] = row.id
        ev = Event(type=EventType.session_open, at=_dt(e.ts), session_id=row.id,
                   floorplan_id=self.floorplan_id,
                   data={"at_door": e.data.get("at_door")})  # fmt: skip
        db.add(ev)
        self.pending_notify.append(ev)

    def _link(self, db, e: SessionEvent, cameras_of, samples_of):
        row = self._row(db, e.sid)
        if row is None or e.gid is None:
            return
        cams = cameras_of.get(e.gid, {})
        methods = e.data.get("methods", [])
        lk = SessionLink(
            session_id=row.id, person_id=row.person_id,
            camera_id=next(iter(cams), None), methods=methods,
            confidence=float(e.data.get("confidence", 0.0)), at=_dt(e.ts),
            candidates=self._candidates(e.data.get("candidates")),
            evidence={"gid": e.gid, "cameras": cams},
        )  # fmt: skip
        db.add(lk)
        db.flush()
        self.link_ids[(e.sid, e.gid)] = lk.id
        old = self.superseded.pop(e.gid, None)
        if old:
            db.execute(update(SessionLink).where(SessionLink.id == old)
                       .values(superseded_by_id=lk.id))  # fmt: skip
        if NOANIQ in methods:
            row.ambiguous = True
        self._bind_tracks(db, row.id, cams, _dt(e.ts))
        self._samples(db, row.id, samples_of.get(e.gid, []))

    def _candidates(self, cands: list[dict] | None) -> list[dict] | None:
        if not cands:
            return None
        out = []
        for c in cands:
            c = dict(c)
            c["session_id"] = self.db_ids.get(c.pop("sid", None))
            out.append(c)
        return out

    def _bind_tracks(self, db, session_pk: int, cams: dict[str, int], at: datetime) -> None:
        """Bog'lanish paytida tirik bo'lgan treklar (yozilguncha tugagan bo'lishi mumkin)."""
        for cam, lid in cams.items():
            db.execute(
                update(Track)
                .where(Track.camera_id == cam, Track.local_id == lid,
                       or_(Track.ended_at.is_(None), Track.ended_at >= at))
                .values(session_id=session_pk)
            )  # fmt: skip

    def _samples(self, db, session_pk: int, samples: list[AppearanceObs]) -> None:
        have = db.scalar(
            select(func.count()).where(AppearanceSample.session_id == session_pk)
        ) or 0  # fmt: skip
        if have >= 12:
            return  # sessiyada yetarli namuna bor
        for s in sorted(samples, key=lambda x: -x.quality)[:3]:
            vec = s.vec_upper if s.vec_full is None else s.vec_full
            if vec is None:
                continue
            path = None
            if s.image is not None:
                d = appearance_dir() / str(session_pk)
                d.mkdir(parents=True, exist_ok=True)
                path = str(d / f"{uuid.uuid4().hex[:12]}.jpg")
                cv2.imwrite(path, s.image, [cv2.IMWRITE_JPEG_QUALITY, 88])
            db.add(AppearanceSample(
                session_id=session_pk, camera_id=s.camera_id or None, model=self.model_name,
                vector=to_bytes(vec),
                upper_color=None if s.upper_color is None else s.upper_color.tolist(),
                lower_color=None if s.lower_color is None else s.lower_color.tolist(),
                full_body=s.full_body, view=s.view, image_path=path, captured_at=_dt(s.ts),
            ))  # fmt: skip

    def _unlink(self, db, e: SessionEvent, *_):
        lid = self.link_ids.pop((e.sid, e.gid), None)  # type: ignore[arg-type]
        if lid and e.gid is not None:
            self.superseded[e.gid] = lid
            lk = db.get(SessionLink, lid)
            if lk is not None:
                lk.evidence = {**(lk.evidence or {}), "unlinked": e.data.get("reason")}

    def _person(self, db, e: SessionEvent, *_):
        row = self._row(db, e.sid)
        if row is None:
            return  # mehmon faqat sessiyasi yozilsa bazaga o'tadi
        pid = self.resolver(e.data.get("person_id"))
        if pid is None or db.get(Person, pid) is None:
            return
        row.person_id, row.faceless = pid, False
        db.execute(update(SessionLink).where(SessionLink.session_id == row.id,
                                             SessionLink.person_id.is_(None))
                   .values(person_id=pid))  # fmt: skip
        p = db.get(Person, pid)
        p.last_seen_at = _dt(e.ts)
        if p.first_seen_at is None:
            p.first_seen_at = _dt(e.ts)

    def _person_revoked(self, db, e: SessionEvent, *_):
        row = self._row(db, e.sid)
        pid = self.resolver(e.data.get("person_id"))
        if row is None or row.person_id != pid:
            return
        row.person_id, row.faceless = None, True
        db.execute(update(SessionLink).where(SessionLink.session_id == row.id,
                                             SessionLink.person_id == pid)
                   .values(person_id=None))  # fmt: skip

    def _ambiguous(self, db, e: SessionEvent, *_):
        row = self._row(db, e.sid)
        if row is not None:
            row.ambiguous = True

    def _merge(self, db, e: SessionEvent, *_):
        """Bir shaxsning ikki sessiyasi: yangisidagi hamma narsa eskisiga ko'chadi."""
        keep = self._row(db, e.sid)
        sid = e.data.get("merged")
        drop = self._row(db, sid) if sid is not None else None
        if keep is None or drop is None:
            return
        for model in (SessionLink, Track, AppearanceSample):
            db.execute(update(model).where(model.session_id == drop.id)
                       .values(session_id=keep.id))  # fmt: skip
        opening = None
        for ev in db.scalars(select(Event).where(Event.session_id == drop.id)):
            if ev.type is EventType.session_open:
                opening = ev  # birlashgani shu yozuvda qoladi
            else:
                ev.session_id = keep.id
        if opening is not None:
            opening.data = {**(opening.data or {}), "merged_into": keep.id}
        keep.started_at = min(keep.started_at, drop.started_at)
        keep.ambiguous = keep.ambiguous or drop.ambiguous
        drop.status, drop.close_reason = SessionStatus.closed, SessionCloseReason.merged
        drop.ended_at = _dt(e.ts)
        for s_id, gid in [k for k in self.link_ids if k[0] == sid]:
            self.link_ids[(e.sid, gid)] = self.link_ids.pop((s_id, gid))
        self.db_ids.pop(sid, None)

    def _close(self, db, e: SessionEvent, *_):
        row = self._row(db, e.sid)
        if row is None:
            return
        row.status = SessionStatus.closed
        row.ended_at = max(_dt(e.ts), row.started_at)
        reason = e.data.get("reason", "manual")  # "staff" va h.k. bazada yo'q: qo'lda
        row.close_reason = SessionCloseReason(
            reason if reason in SessionCloseReason.__members__ else "manual"
        )
        ev = Event(type=EventType.session_close, at=row.ended_at, session_id=row.id,
                   person_id=row.person_id, floorplan_id=self.floorplan_id,
                   data={"reason": row.close_reason.value,
                         "duration_s": round((row.ended_at - row.started_at)
                                             .total_seconds()),
                         **({"next_at_desk": True} if e.data.get("next_at_desk")
                            else {})})  # fmt: skip
        db.add(ev)
        self.pending_notify.append(ev)
        self.closed_ids[e.sid] = row.id
        self.db_ids.pop(e.sid, None)


def close_dangling(db: DbSession) -> int:
    """`vision` qayta ishga tushganda ochiq qolgan eski sessiyalarni oxirgi bog'lanish vaqti
    bilan yopadi (xotiradagi holat yo'qolgan, ularni davom ettirib bo'lmaydi)."""
    rows = db.scalars(select(PersonSession).where(PersonSession.status == SessionStatus.open)).all()
    for r in rows:
        last = db.scalar(select(func.max(SessionLink.at)).where(SessionLink.session_id == r.id))
        r.status = SessionStatus.closed
        r.close_reason = SessionCloseReason.timeout
        r.ended_at = max(last or r.started_at, r.started_at)
    return len(rows)
