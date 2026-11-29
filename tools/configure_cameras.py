"""Kamera sozlamalarini rejaga keltirish (T3.2), Hikvision ISAPI.

Standart holatda faqat rejani ko'rsatadi (hech narsa o'zgarmaydi). `--apply` bilan:
1) joriy XML `data/camera_backups/` ga saqlanadi (qaytarish uchun `--restore FAYL`);
2) faqat kerakli maydonlar o'zgartirilib PUT qilinadi;
3) kamera qayta o'qilib, natija ko'rsatiladi.
Oqim sozlamasi o'zgarganda kamera oqimni bir necha soniya uzadi (recorder/vision qayta ulanadi).

    uv run python -m tools.configure_cameras                    # reja
    uv run python -m tools.configure_cameras --apply            # hammasi
    uv run python -m tools.configure_cameras --apply --only cam-k1-cashier --skip ntp
    uv run python -m tools.configure_cameras --ntp 192.168.0.10 # NTP serverni ham qo'shish
"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from app.capture.isapi import WANTED

NS = "http://www.hikvision.com/ver20/XMLSchema"
STREAM = "/ISAPI/Streaming/channels/101"
NTP = "/ISAPI/System/time/ntpServers/1"


def _q(tag: str) -> str:
    return f"{{{NS}}}{tag}"


def _find(root: ET.Element, path: str) -> ET.Element | None:
    el = root
    for part in path.split("/"):
        el = el.find(_q(part)) if el is not None else None
        if el is None:
            return None
    return el


def plan_stream(
    root: ET.Element, role: str, max_fps: float | None = None
) -> list[tuple[str, str, str]]:
    """(maydon, joriy, yangi) ro'yxati va XML'ni joyida o'zgartiradi. `max_fps`: kamera
    joriy o'lchamda bera oladigan eng katta kadr tezligi (capabilities)."""
    changes = []
    fps = min(WANTED["fps"], max_fps or WANTED["fps"])
    want = {
        "Video/maxFrameRate": str(round(fps * 100)),
        "Video/videoCodecType": WANTED["codec"],
        "Video/SVC/enabled": "false",
        "Video/SmartCodec/enabled": "false",
        "Video/GovLength": str(round(fps * 2)),
    }
    br = WANTED["min_bitrate_kbps"].get(role, 6144)
    cur_br = _find(root, "Video/vbrUpperCap")
    if cur_br is not None and int(cur_br.text or 0) < br:
        want["Video/vbrUpperCap"] = str(br)
        want["Video/constantBitRate"] = str(br)
    for path, value in want.items():
        el = _find(root, path)
        if el is not None and (el.text or "").strip() != value:
            changes.append((path, (el.text or "").strip(), value))
            el.text = value
    return changes


def plan_ntp(root: ET.Element, server: str) -> list[tuple[str, str, str]]:
    changes = []
    kind = "ipaddress" if re.fullmatch(r"[\d.]+", server) else "hostname"
    fields = {"addressingFormatType": kind, "synchronizeInterval": "30",
              "ipAddress" if kind == "ipaddress" else "hostName": server}  # fmt: skip
    for tag, value in fields.items():
        el = root.find(_q(tag))
        if el is None:
            el = ET.SubElement(root, _q(tag))
        if (el.text or "").strip() != value:
            changes.append((f"NTP/{tag}", (el.text or "").strip(), value))
            el.text = value
    return changes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="o'zgartirishni bajarish")
    ap.add_argument("--only", action="append", default=[], help="faqat shu kamera(lar)")
    ap.add_argument("--skip", action="append", default=[], choices=["stream", "ntp"])
    ap.add_argument("--ntp", help="NTP server manzili (masalan shu serverning IP si)")
    ap.add_argument("--restore", help="zaxira XML faylni kameraga qaytarish")
    args = ap.parse_args()

    import httpx
    from sqlalchemy import select

    from app.capture.cameras import credentials
    from app.config import get_settings
    from app.storage.db import SessionLocal
    from app.storage.models import Camera

    ET.register_namespace("", NS)
    s = get_settings()
    backup_dir = s.data_dir / "camera_backups"
    with SessionLocal() as db:
        cams = [c for c in db.scalars(select(Camera).where(Camera.source_kind == "rtsp"))
                if c.host and (not args.only or c.id in args.only)]  # fmt: skip
        for cam in cams:
            user, pwd, _ = credentials(cam, s)
            base = f"http://{cam.host}"
            with httpx.Client(auth=httpx.DigestAuth(user, pwd), timeout=10) as c:
                if args.restore:
                    p = Path(args.restore)
                    if not p.name.startswith(cam.id + "_"):
                        continue
                    path = "/" + p.stem.split("_", 2)[2].replace("~", "/")
                    r = c.put(base + path, content=p.read_bytes())
                    print(cam.id, "qaytarildi", path, r.status_code)
                    continue
                print(f"\n== {cam.id} ({cam.role.value}) {cam.host}")
                jobs = []
                if "stream" not in args.skip:
                    root = ET.fromstring(c.get(base + STREAM).content)
                    cap = ET.fromstring(c.get(base + STREAM + "/capabilities").content)
                    opt = _find(cap, "Video/maxFrameRate")
                    max_fps = (max(int(x) for x in opt.get("opt").split(",")) / 100
                               if opt is not None and opt.get("opt") else None)  # fmt: skip
                    jobs.append((STREAM, root, plan_stream(root, cam.role.value, max_fps)))
                if args.ntp and "ntp" not in args.skip:
                    root = ET.fromstring(c.get(base + NTP).content)
                    jobs.append((NTP, root, plan_ntp(root, args.ntp)))
                for path, root, changes in jobs:
                    for field, old, new in changes:
                        print(f"   {field}: {old} -> {new}")
                    if not changes or not args.apply:
                        continue
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                    bk = backup_dir / f"{cam.id}_{stamp}_{path.strip('/').replace('/', '~')}.xml"
                    bk.write_bytes(c.get(base + path).content)
                    r = c.put(base + path, content=ET.tostring(root, encoding="utf-8"))
                    ok = r.status_code == 200 and "<statusCode>1</statusCode>" in r.text
                    sub = re.search(r"<subStatusCode>(\w+)", r.text)
                    print(f"   PUT {path}: {'OK' if ok else 'XATO'} ({r.status_code}"
                          f"{', ' + sub.group(1) if sub else ''}); zaxira: {bk}")  # fmt: skip
                    if sub and sub.group(1) == "lowPrivilege":
                        print(
                            "   .env dagi kamera foydalanuvchisida sozlamani o'zgartirish huquqi "
                            "yo'q: administrator hisobi kerak (CAM_<ID>_USER/PASSWORD)"
                        )
                if not args.apply:
                    print("   (reja; bajarish uchun --apply)")


if __name__ == "__main__":
    main()
