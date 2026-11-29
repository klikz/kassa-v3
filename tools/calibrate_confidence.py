"""Ishonch foizini operator belgilari bo'yicha kalibrlash (T5.5).

uv run python -m tools.calibrate_confidence            # hisobot (kalibrovka grafigi jadvali)
uv run python -m tools.calibrate_confidence --save     # sozlamaga yozish
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    from app.logic.confcal import SETTINGS_KEY, Calibration, ece, fit_isotonic, reliability
    from app.storage.db import SessionLocal
    from app.storage.settings import put_setting
    from app.web.routes.accuracy import load_reviews

    with SessionLocal() as db:
        reviews = load_reviews(db, datetime.now(UTC) - timedelta(days=args.days))
        by_kind: dict[str, list] = defaultdict(list)
        for r in reviews:
            by_kind[r.kind].append(r)
        cal = Calibration()
        for kind, rs in sorted(by_kind.items()):
            c = np.array([r.confidence for r in rs])
            y = np.array([r.correct for r in rs], float)
            before = reliability(c, y)
            print(f"\n{kind}: {len(rs)} belgi, kalibrovkagacha xato (ECE) {ece(before)}")
            for row in before:
                print(f"  {row['bin']}: {row['n']:4d} ta, ishonch {row['confidence']:.2f}, "
                      f"haqiqatda {row['accuracy']:.2f}")  # fmt: skip
            if len(rs) < args.min_n:
                print(f"  belgilar kam (<{args.min_n}): kalibrlanmaydi")
                continue
            cal.curves[kind] = fit_isotonic(c, y)
            after = reliability(np.array([cal.apply(kind, v) for v in c]), y)
            print(f"  kalibrovkadan keyin ECE {ece(after)}")
        if args.save:
            put_setting(db, SETTINGS_KEY, cal)
            db.commit()
            print("\nsaqlandi:", ", ".join(cal.curves) or "hech narsa")


if __name__ == "__main__":
    main()
