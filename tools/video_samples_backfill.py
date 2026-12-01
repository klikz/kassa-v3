"""Mavjud hodisalarning kliplaridan baholash videolari (bir marta; takror qo'shilmaydi).

uv run python -m tools.video_samples_backfill
"""

from __future__ import annotations

from sqlalchemy import select


def main() -> None:
    from app.storage.db import SessionLocal
    from app.storage.models import Event, EventType
    from app.storage.videosamples import DESK_EVENTS, HAND_EVENTS, add_video_sample

    added = 0
    with SessionLocal() as db:
        types = [EventType(t) for t in HAND_EVENTS + DESK_EVENTS]
        for e in db.scalars(select(Event).where(Event.type.in_(types)).order_by(Event.id)):
            if add_video_sample(db, e) is not None:
                added += 1
                db.commit()
    print("qo'shildi:", added)


if __name__ == "__main__":
    main()
