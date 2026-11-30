"""Stol hodisalarini sahnalashtirilgan yozuvlar bo'yicha baholash (T4.1-T4.5).

    uv run python -m tools.eval_desk                       # oxirgi 30 kun, jadval ekranga
    uv run python -m tools.eval_desk --days 14 --md docs/qabul/stol.md

Yozuvlar paytida `vision` jonli ishlagan bo'lishi kerak (hodisalar bazada).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--pad", type=float, default=1.0, help="yozuv chegarasidan zaxira, s")
    ap.add_argument("--md")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    from sqlalchemy import select

    from app.logic.deskeval import HAND_TYPES, KINDS, Ev, Take, evaluate, to_markdown
    from app.storage.db import SessionLocal
    from app.storage.models import Event, EventType, StagedTake

    since = datetime.now(UTC) - timedelta(days=args.days)
    with SessionLocal() as db:
        takes = [
            Take(t.id, t.scenario, t.started_at, t.ended_at, t.note or "")
            for t in db.scalars(select(StagedTake).where(
                StagedTake.valid.is_(True), StagedTake.ended_at.is_not(None),
                StagedTake.started_at >= since))
        ]  # fmt: skip
        events = [
            Ev(e.id, e.type.value, e.at, e.status.value,
               [p.get("role") for p in (e.data or {}).get("persons", [])],
               bool((e.data or {}).get("ambiguous")))
            for e in db.scalars(select(Event).where(
                Event.type.in_([EventType(k) for k in (*KINDS, *HAND_TYPES)]),
                Event.at >= since - timedelta(1)))
        ]  # fmt: skip
    if not takes:
        raise SystemExit("Tugagan va yaroqli sahnalashtirilgan yozuv yo'q (/staged)")
    res = evaluate(takes, events, args.pad)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    md = to_markdown(res, f"Stol hodisalari baholash ({datetime.now():%Y-%m-%d %H:%M})")
    print(md)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md)
        print("hisobot:", args.md)


if __name__ == "__main__":
    main()
