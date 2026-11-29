"""Sahnalashtirilgan yozuvlardan kliplarni kesish va manifest (T3.6).

    uv run python -m tools.staged_export          # klipi yo'q tugagan yozuvlar uchun
    uv run python -m tools.staged_export --all    # hammasini qayta kesish

Manifest: `data/staged/manifest.csv` (id, ssenariy, sinf, boshlanish, tugash, kamera, klip).
Belgilash muhitiga (T5.1) shu manifest bilan yuklanadi.
"""

from __future__ import annotations

import argparse
import csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    from sqlalchemy import select

    from app.config import get_settings
    from app.logic.scenarios import BY_ID
    from app.storage.db import SessionLocal
    from app.storage.models import StagedTake
    from app.web.routes.staged import export_take

    out = get_settings().data_dir / "staged" / "manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        rows = db.scalars(select(StagedTake).where(StagedTake.valid.is_(True),
                                                   StagedTake.ended_at.is_not(None))
                          .order_by(StagedTake.id)).all()  # fmt: skip
        for t in rows:
            if args.all or not t.clips:
                errors = export_take(db, t)
                db.commit()
                print(f"#{t.id} {t.scenario}: {len(t.clips or {})} klip", errors or "")
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "scenario", "label", "started_at", "ended_at", "camera", "clip"])
            for t in rows:
                sc = BY_ID.get(t.scenario)
                for cam, path in (t.clips or {}).items():
                    w.writerow([t.id, t.scenario, sc.label if sc else "", t.started_at.isoformat(),
                                t.ended_at.isoformat(), cam, path])  # fmt: skip
    print("manifest:", out)


if __name__ == "__main__":
    main()
