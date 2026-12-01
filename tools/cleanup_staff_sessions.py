"""Xodimga (kassir, kassa xodimi) ochilib qolgan eski sessiyalarni ko'rsatish va tozalash.

Endi xodimga sessiya ochilmaydi (`app/storage/sessions.py`), lekin oldin ochilganlari bazada
qolgan. Standart holatda faqat ro'yxat chiqadi, `--apply` bilan o'chiriladi: hodisalari
boshqa nomzod sessiyaga o'tadi (yo'q bo'lsa sessiyasiz qoladi).

    uv run python -m tools.cleanup_staff_sessions            # ro'yxat
    uv run python -m tools.cleanup_staff_sessions --apply    # o'chirish
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    from sqlalchemy import func, select

    from app.storage.db import SessionLocal
    from app.storage.models import Event, EventType, Person, PersonRole, PersonSession
    from app.storage.sessions import SessionStore

    with SessionLocal() as db:
        rows = db.execute(
            select(PersonSession, Person).join(Person, Person.id == PersonSession.person_id)
            .where(Person.role != PersonRole.guest, PersonSession.status == "closed")
            .order_by(PersonSession.id)
        ).all()  # fmt: skip
        total = 0
        for s, p in rows:
            n = db.scalar(select(func.count()).where(
                Event.session_id == s.id,
                Event.type.not_in([EventType.session_open, EventType.session_close])))  # fmt: skip
            total += n or 0
            print(f"S{s.id} {s.started_at.astimezone():%m-%d %H:%M} {p.name} ({p.role.value}): "
                  f"{n} ta hodisa")  # fmt: skip
            if args.apply:
                SessionStore.drop_staff_session(db, s)
        if args.apply:
            db.commit()
            print(f"o'chirildi: {len(rows)} sessiya, {total} hodisa boshqa sessiyaga o'tdi")
        else:
            print(f"jami {len(rows)} sessiya, {total} hodisa. O'chirish uchun: --apply")


if __name__ == "__main__":
    main()
