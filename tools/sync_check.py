"""Kameralar orasidagi kechikishni o'lchash (T3.4).

Ishga tushiring va o'lchov davomida xona chirog'ini 3-4 marta yoqib-o'chiring (har biri orasida
2-3 soniya). Kameralar `vision` bilan bir xil oqimdan (asosiy oqim) o'qiladi.

    uv run python -m tools.sync_check --seconds 40           # o'lchash
    uv run python -m tools.sync_check --seconds 40 --save    # natijani sozlamaga yozish
"""

from __future__ import annotations

import argparse
import threading
import time
from datetime import datetime

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--ref", default="cam-general", help="tayanch kamera")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    from sqlalchemy import select

    from app.capture.cameras import source_config
    from app.capture.source import VideoSource
    from app.config import get_settings
    from app.logic.camsync import SETTINGS_KEY, SyncSettings, find_steps, match_offsets
    from app.storage.db import SessionLocal
    from app.storage.models import Camera
    from app.storage.settings import put_setting

    s = get_settings()
    with SessionLocal() as db:
        cams = db.scalars(select(Camera).where(Camera.enabled.is_(True))).all()
        srcs = {c.id: VideoSource(source_config(c, s, width=640)).start() for c in cams}
    data: dict[str, list[tuple[float, float]]] = {c: [] for c in srcs}
    stop = threading.Event()

    def reader(cid: str, src: VideoSource) -> None:
        last = -1
        while not stop.is_set():
            f = src.wait(last, timeout=2)
            if f is None:
                continue
            last = f.index
            g = cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY)
            data[cid].append((f.ts, float(g.mean())))

    for src in srcs.values():
        src.wait(timeout=20)
    threads = [threading.Thread(target=reader, args=(c, s_), daemon=True) for c, s_ in srcs.items()]
    for t in threads:
        t.start()
    print(f"O'lchanmoqda {args.seconds:.0f} s: endi chiroqni bir necha marta yoqib-o'chiring...")
    time.sleep(args.seconds)
    stop.set()
    for src in srcs.values():
        src.stop()

    steps = {}
    for cid, rows in data.items():
        if len(rows) < 10:
            print(cid, "kadr kam:", len(rows))
            continue
        a = np.array(rows)
        dt = np.diff(a[:, 0])
        steps[cid] = find_steps(a[:, 0], a[:, 1])
        print(f"{cid}: {len(rows)} kadr, {1 / np.median(dt):.1f} kadr/s, kadr oralig'i "
              f"tebranishi {np.std(dt) * 1000:.0f} ms, sakrashlar: {len(steps[cid])}")  # fmt: skip
    if args.ref not in steps or not steps[args.ref]:
        print(
            "Tayanch kamerada yorug'lik sakrashi topilmadi: chiroqni yoqib-o'chirib qayta urining"
        )
        return
    res = match_offsets(steps, args.ref)
    print(f"\nTayanch: {args.ref}, hodisalar: {res.events}")
    for cid, d in res.delays_ms.items():
        ok = "OK" if abs(d) <= 40 else "1 kadrdan ko'p"
        print(f"  {cid}: {d:+.0f} ms (tarqoqlik {res.spread_ms.get(cid, 0):.0f} ms) {ok}")
    missing = set(steps) - set(res.delays_ms)
    if missing:
        print("  moslanmagan:", ", ".join(sorted(missing)))
    if args.save:
        with SessionLocal() as db:
            put_setting(db, SETTINGS_KEY, SyncSettings(
                delays_ms=res.delays_ms, measured_at=datetime.now().astimezone().isoformat(),
                events=res.events))  # fmt: skip
            db.commit()
        print("Saqlandi: vision kadr vaqtidan shu kechikishlarni ayiradi")


if __name__ == "__main__":
    main()
