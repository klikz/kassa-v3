"""Yozib olingan perception loglar ustida dvigatelni qayta ishlatish (GPU va yozuvsiz).

    uv run python -m tools.desk_replay --from "2026-12-03 09:00" --to "2026-12-03 18:00"
    uv run python -m tools.desk_replay ... --till 1 --set leave_s=30 --set contact_ratio=0.4
    uv run python -m tools.desk_replay ... --json natija.json
    uv run python -m tools.desk_replay --cvgrok <recordings/kassa/plog/<task>> \\
        --zones zonalar.json --from ... --to ...     # cv_grok logi (solishtirish uchun)

Bazadan faqat zonalar va sozlamalar o'qiladi, hech narsa yozilmaydi. `--cvgrok` da ikki kamera
papkalari `cashier/` va `customer/`; zonalar JSON: {"cashier": {"customer": [[x, y], ...], ...}}.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from app.desk.config import SETTINGS_KEY, SIDES, DeskSettings
from app.desk.desk import EVENT_TYPES, DeskSession, replay
from app.desk.judge import active_weights
from app.desk.plog import SideMerger, read_range


def epoch(text: str) -> float:
    return datetime.fromisoformat(text).astimezone().timestamp()


def clock(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M:%S")


def merged(folders: dict[str, Path], start: float, end: float) -> Iterator[tuple[float, str, dict]]:
    """Ikki kamera yozuvlari vaqt tartibida (ishdagi `SideMerger` bilan bir xil)."""
    merger = SideMerger()
    step = 30.0
    t = start
    while t < end:
        for side, folder in folders.items():
            merger.push(side, list(read_range(folder, t, min(t + step, end) - 1e-6)))
        yield from merger.ready()
        t += step
    merger.waiting.sort(key=lambda x: x[0])
    yield from merger.waiting


def load_till(till: int | None, overrides: dict[str, float]):
    """(kamera papkasi uchun tomonlar, dvigatel sozlamasi) bazadan."""
    from app.desk.main import load_tills
    from app.storage.db import SessionLocal
    from app.storage.settings import get_setting

    with SessionLocal() as db:
        cfg = get_setting(db, SETTINGS_KEY, DeskSettings)
        cfg = DeskSettings.model_validate({**cfg.model_dump(), **overrides})
        tills, _general = load_tills(db, cfg)
    for t in tills:
        if till is None or t.till == till:
            return t
    raise SystemExit(f"Kassa topilmadi: {till}")


def to_records(sessions: list[DeskSession], t0: float) -> list[dict[str, Any]]:
    """`tools.replay_check` formatidagi hodisalar."""
    out = []
    for s in sessions:
        for m in s.moments:
            kind = EVENT_TYPES[m.kind]
            judge = (m.features.get("judge") or {}).get("verdict")
            typed = {"money": "money_transfer", "handshake": "handshake"}.get(judge or "", kind)
            # stol orqali o'tkazish mijoz uchun "stoldan olish"
            family = "desk_take" if kind == "desk_pass" else kind
            out.append({
                "kind": family, "type": typed if kind == "hand_contact" else family,
                "start": round(m.start - t0, 2), "end": round(m.end - t0, 2), "cams": m.views,
                "verdict": "confirmed" if m.shown else "rejected",
                "reason": None if m.shown else "ko'rsatilmaydi", "from_role": m.from_role,
                "to_role": m.to_role, "ambiguous": m.ambiguous, "person": s.customer.pid,
            })  # fmt: skip
    return sorted(out, key=lambda r: r["start"])


def show(sessions: list[DeskSession]) -> None:
    for s in sessions:
        who = f"shaxs {s.customer.pid}" if s.customer.pid is not None else "noma'lum"
        print(f"{clock(s.start)} - {clock(s.end)} {s.end - s.start:6.0f} s  {who}, "
              f"kassir {s.cashier_pid}, {len(s.moments)} hodisa")  # fmt: skip
        for m in s.moments:
            judge = m.features.get("judge") or {}
            guess = f" taxmin: {judge['verdict']}" if judge.get("verdict") else ""
            mark = "" if m.shown else " (ko'rsatilmaydi)"
            print(
                f"    {clock(m.start)} {m.kind:11} {m.from_role or ''}->{m.to_role or ''} "
                f"{'+'.join(m.views)}{guess}{mark}{' NOANIQ' if m.ambiguous else ''}"
            )
    print(f"{len(sessions)} sessiya, {sum(len(s.moments) for s in sessions)} hodisa")


def main() -> None:
    from app.vision.models import MODELS_DIR

    fmt = argparse.RawTextHelpFormatter
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=fmt)
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--till", type=int)
    ap.add_argument("--plog", type=Path, help="log papkasi (standart: DATA_DIR/plog)")
    ap.add_argument("--cvgrok", type=Path, help="cv_grok log papkasi (cashier/, customer/)")
    ap.add_argument("--zones", type=Path, help="--cvgrok uchun zonalar JSON")
    ap.add_argument("--set", action="append", default=[], help="sozlama=qiymat")
    ap.add_argument("--off-hours", action="store_true", help="ishdan tashqari qoidasi bilan")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    over = {k: float(v) for k, v in (x.split("=", 1) for x in a.set)}
    if a.cvgrok:
        zones = json.loads(a.zones.read_text()) if a.zones else {s: {} for s in SIDES}
        config = {**DeskSettings(**over).model_dump(), "zones": zones, "till": None}
        folders = {s: a.cvgrok / s for s in SIDES}
    else:
        from app.config import get_settings

        t = load_till(a.till, over)
        root = a.plog or get_settings().data_dir / "plog"
        config, folders = t.config, {s: root / c for s, c in t.cams.items()}
    start, end = epoch(a.start), epoch(a.end)
    off = (lambda _t: True) if a.off_hours else None
    sessions = replay(merged(folders, start, end), config, active_weights(MODELS_DIR / "judge"),
                      off)  # fmt: skip
    show(sessions)
    if a.json:
        a.json.write_text(json.dumps(to_records(sessions, start), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
