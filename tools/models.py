"""Model versiyalarini boshqarish (T5.6).

    uv run python -m tools.models list
    uv run python -m tools.models add reid models/reid_osnet_v2.onnx --metric rank1=0.87
    uv run python -m tools.models activate reid reid_osnet_v2.onnx     # yomonroq bo'lsa rad etadi
    uv run python -m tools.models rollback reid
Keyin: sudo systemctl restart kassa3-vision
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.vision import registry as r


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    a = sub.add_parser("add")
    a.add_argument("task")
    a.add_argument("file")
    a.add_argument("--metric", action="append", default=[], help="nom=qiymat")
    a.add_argument("--note", default="")
    b = sub.add_parser("activate")
    b.add_argument("task")
    b.add_argument("file")
    b.add_argument("--force", action="store_true")
    c = sub.add_parser("rollback")
    c.add_argument("task")
    args = ap.parse_args()

    if args.cmd == "list":
        reg = r.load()
        for task, ver in r.active_versions(reg).items():
            print(f"{task:16} faol: {ver}")
            for v in (reg.get(task) or {}).get("versions", []):
                print(f"{'':18}{v['file']}  {v['sha256'][:12]}  {v['metrics']}  {v['note']}")
        return
    try:
        if args.cmd == "add":
            metrics = {k: float(v) for k, v in (m.split("=", 1) for m in args.metric)}
            reg = r.add(args.task, Path(args.file).resolve(), metrics, args.note)
            msg = "qo'shildi"
        elif args.cmd == "activate":
            reg, msg = r.activate(args.task, args.file, args.force)
        else:
            reg, msg = r.rollback(args.task), "oldingi versiyaga qaytarildi"
    except (KeyError, ValueError, FileNotFoundError) as e:
        raise SystemExit(f"XATO: {e}") from e
    r.save(reg)
    print(f"{args.task}: {msg}. `sudo systemctl restart kassa3-vision` bilan kuchga kiradi.")


if __name__ == "__main__":
    main()
