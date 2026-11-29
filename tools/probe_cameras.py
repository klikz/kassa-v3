"""Kameralarni tekshirish (T3.1): ISAPI orqali model, oqimlar, vaqt, tarmoq; ffprobe bilan
haqiqiy oqim. Natija `cameras.info` ga yoziladi (panel `/cameras` da ko'rinadi) va rejaga
nisbatan farqlar chiqariladi. Faqat o'qiydi, kamera sozlamasini o'zgartirmaydi.

    uv run python -m tools.probe_cameras            # bazadagi barcha RTSP kameralar
    uv run python -m tools.probe_cameras --no-save  # bazaga yozmasdan
"""

from __future__ import annotations

import argparse
import json

from sqlalchemy import select


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--json", action="store_true", help="to'liq JSON chiqarish")
    ap.add_argument("--report", help="markdown hisobot fayli (seriya raqami va MAC'siz)")
    args = ap.parse_args()

    from app.capture.isapi import probe_camera
    from app.config import get_settings
    from app.storage.db import SessionLocal
    from app.storage.models import Camera

    s = get_settings()
    rows = []
    with SessionLocal() as db:
        cams = db.scalars(select(Camera).where(Camera.source_kind == "rtsp").order_by(Camera.id))
        for cam in cams:
            info = probe_camera(cam, s)
            rows.append((cam, info))
            if not args.no_save:
                cam.info = info
            if args.json:
                print(json.dumps({cam.id: info}, ensure_ascii=False, indent=2))
                continue
            isa = info.get("isapi") or {}
            m = isa.get("main") or {}
            print(f"\n== {cam.id} ({cam.role.value}) {cam.host}: {isa.get('model', '?')}, "
                  f"{isa.get('firmware', '')}")  # fmt: skip
            if info.get("isapi_error"):
                print("   ISAPI xatosi:", info["isapi_error"])
            print(
                f"   asosiy: {m.get('codec')} {m.get('width')}x{m.get('height')} "
                f"{m.get('fps')} kadr/s, {m.get('rate_control')} {m.get('bitrate_kbps')} kbit/s"
            )
            for k, st in info["streams"].items():
                print(f"   ffprobe {k}: {st}")
            print(f"   soat farqi: {isa.get('clock_offset_s')} s, NTP: {isa.get('ntp')}")
            for f in info.get("findings", []):
                print(
                    f"   [{f['level']}] {f['key']}: {f['current']} -> {f['wanted']} ({f['note']})"
                )
        if not args.no_save:
            db.commit()
            print("\ncameras.info yangilandi")
    if args.report:
        write_report(args.report, rows)


def write_report(path: str, rows) -> None:
    from datetime import datetime

    out = [
        f"# Kameralar holati ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        "`tools/probe_cameras.py --report` bilan yaratilgan. Login, parol, seriya raqami va "
        "MAC kiritilmagan.",
        "",
        "| Kamera | Model | Asosiy oqim | Qo'shimcha | Soat farqi | NTP |",
        "|---|---|---|---|---|---|",
    ]
    for cam, info in rows:
        i = info.get("isapi") or {}
        m, sub = i.get("main") or {}, (info.get("streams") or {}).get("sub") or {}
        out.append(
            f"| `{cam.id}` ({cam.host}) | {i.get('model', '?')} {i.get('firmware', '')} | "
            f"{m.get('codec')} {m.get('width')}x{m.get('height')} {m.get('fps')} kadr/s, "
            f"{m.get('rate_control')} {m.get('bitrate_kbps')} kbit/s | "
            f"{sub.get('codec')} {sub.get('width')}x{sub.get('height')} | "
            f"{i.get('clock_offset_s')} s | {(i.get('ntp') or {}).get('server')} |"
        )
    out += ["", "## Rejaga nisbatan farqlar", ""]
    for cam, info in rows:
        out.append(f"### `{cam.id}`")
        fs = info.get("findings") or []
        out += [f"- **{f['level']}** `{f['key']}`: {f['current']} -> {f['wanted']}. {f['note']}"
                for f in fs] or ["- farq yo'q"]  # fmt: skip
        out.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(out))
    print("hisobot:", path)


if __name__ == "__main__":
    main()
