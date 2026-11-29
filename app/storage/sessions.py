"""Sessiya menejeri hodisalarini bazaga yozish: sessiyalar, bog'lanishlar, treklar, namunalar."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

import cv2
from sqlalchemy import func, select, update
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


def _dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, UTC)


def appearance_dir() -> Path:
    return get_settings().data_dir / "appearance"


class SessionStore:
    """Mantiqiy sessiya raqami (sid) -> bazadagi `sessions.id`."""

    def __init__(self, floorplan_id: int | None = None, model_name: str = "") -> None:
        self.db_ids: dict[int, int] = {}
        self.link_ids: dict[tuple[int, int], int] = {}  # (sid, gid) -> session_links.id
        self.superseded: dict[int, int] = {}  # gid -> bekor qilingan link id
        self.floorplan_id = floorplan_id
        self.model_name = model_name
        self.pending_notify: list[Event] = []

    def apply(
        self,
        db: DbSession,
        events: list[SessionEvent],
        cameras_of: dict[int, dict[str, int]],
        samples_of: dict[int, list[AppearanceObs]] | None = None,
    ) -> None:
        """cameras_of: gid -> {kamera: mahalliy trek}; samples_of: gid -> kiyim namunalari."""
        self.pending_notify: list[Event] = []
        for e in events:
            getattr(self, f"_{e.kind}", self._skip)(db, e, cameras_of, samples_of or {})
        if self.pending_notify:
            from app.notify.messages import notify_event

            db.flush()
            for ev in self.pending_notify:
                notify_event(db, ev)  # faqat shu turni tanlagan chatlarga

    def _skip(self, *_a) -> None:
        return None

    def _row(self, db: DbSession, sid: int) -> PersonSession | None:
        pk = self.db_ids.get(sid)
        return db.get(PersonSession, pk) if pk else None

    def _open(self, db, e: SessionEvent, *_):
        parent = self.db_ids.get(e.data.get("split_from")) if e.data.get("split_from") else None
        row = PersonSession(
            status=SessionStatus.open, started_at=_dt(e.ts), faceless=True,
            ambiguous=parent is not None or not e.data.get("at_door", True),
            split_from_id=parent, floorplan_id=self.floorplan_id,
        )  # fmt: skip
        db.add(row)
        db.flush()
        self.db_ids[e.sid] = row.id
        ev = Event(type=EventType.session_open, at=_dt(e.ts), session_id=row.id,
                   floorplan_id=self.floorplan_id,
                   data={"at_door": e.data.get("at_door"), "split_from": parent})  # fmt: skip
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
        self._bind_tracks(db, row.id, cams)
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

    def _bind_tracks(self, db, session_pk: int, cams: dict[str, int]) -> None:
        for cam, lid in cams.items():
            db.execute(
                update(Track)
                .where(Track.camera_id == cam, Track.local_id == lid, Track.ended_at.is_(None))
                .values(session_id=session_pk)
            )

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
        pid = e.data.get("person_id")
        if row is None or pid is None or db.get(Person, pid) is None:
            return
        row.person_id, row.faceless = pid, False
        db.execute(update(SessionLink).where(SessionLink.session_id == row.id,
                                             SessionLink.person_id.is_(None))
                   .values(person_id=pid))  # fmt: skip
        p = db.get(Person, pid)
        p.last_seen_at = _dt(e.ts)
        if p.first_seen_at is None:
            p.first_seen_at = _dt(e.ts)

    def _ambiguous(self, db, e: SessionEvent, *_):
        row = self._row(db, e.sid)
        if row is not None:
            row.ambiguous = True

    def _split(self, db, e: SessionEvent, *_):
        self._ambiguous(db, e)

    def _close(self, db, e: SessionEvent, *_):
        row = self._row(db, e.sid)
        if row is None:
            return
        row.status = SessionStatus.closed
        row.ended_at = _dt(e.ts)
        row.close_reason = SessionCloseReason(e.data.get("reason", "manual"))
        ev = Event(type=EventType.session_close, at=_dt(e.ts), session_id=row.id,
                   person_id=row.person_id, floorplan_id=self.floorplan_id,
                   data={"reason": row.close_reason.value,
                         "duration_s": round((row.ended_at - row.started_at)
                                             .total_seconds())})  # fmt: skip
        db.add(ev)
        self.pending_notify.append(ev)
        self.db_ids.pop(e.sid, None)


def close_dangling(db: DbSession) -> int:
    """`vision` qayta ishga tushganda ochiq qolgan eski sessiyalarni oxirgi bog'lanish vaqti
    bilan yopadi (xotiradagi holat yo'qolgan, ularni davom ettirib bo'lmaydi)."""
    rows = db.scalars(select(PersonSession).where(PersonSession.status == SessionStatus.open)).all()
    for r in rows:
        last = db.scalar(select(func.max(SessionLink.at)).where(SessionLink.session_id == r.id))
        r.status = SessionStatus.closed
        r.close_reason = SessionCloseReason.timeout
        r.ended_at = last or r.started_at
    return len(rows)
