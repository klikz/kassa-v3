"""Yuklama sinovi (T7.6): `vision` ni N ta video oqim bilan hamma bosqichlari bilan ishga
tushirib, har oqim kadr tezligi, kechikish, tashlangan kadrlar va GPU ni o'lchaydi.

    uv run python -m tools.loadtest --streams 3 7 --seconds 60 \\
        --video data/test_videos/cam-general.mkv --video ...  [--md docs/qabul/yuklama.md]

Videolar oqimlar soniga yetguncha aylantirib ishlatiladi. Bazaga yozilmaydi (`--no-db`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path


def gpu_sampler(stop: threading.Event, out: list) -> None:
    from app.logic.sysmon import gpu_stats

    while not stop.is_set():
        out.extend(gpu_stats())
        stop.wait(2)


def run(n: int, videos: list[str], seconds: float, width: int, serial: bool = False) -> dict:
    files = []
    for i in range(n):
        role = ("customer", "cashier", "general")[i % 3]
        files += ["--files", f"cam-load{i}-{role}={videos[i % len(videos)]}"]
    cmd = [sys.executable, "-m", "app.vision.main", *files, "--duration", str(seconds),
           "--no-db", "--report", "--width", str(width)]  # fmt: skip
    if serial:
        cmd.append("--serial")
    stop, gpu = threading.Event(), []
    th = threading.Thread(target=gpu_sampler, args=(stop, gpu), daemon=True)
    th.start()
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 900)
    stop.set()
    txt = r.stdout[r.stdout.find("{") :]
    rep = json.loads(txt) if txt.strip().startswith("{") else {"error": r.stderr[-500:]}
    rep["wall_s"] = round(time.time() - t0, 1)
    if gpu:
        rep["gpu_max_util"] = max(g["util_pct"] or 0 for g in gpu)
        rep["gpu_max_mem_gb"] = round(max(g["mem_used_mb"] or 0 for g in gpu) / 1024, 1)
        rep["gpu_max_temp"] = max(g["temp_c"] or 0 for g in gpu)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, nargs="+", default=[3, 7])
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--video", action="append", required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--md")
    ap.add_argument("--serial", action="store_true", help="bir oqimli sikl (solishtirish uchun)")
    args = ap.parse_args()
    lines = [f"# Yuklama sinovi ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"Videolar: {', '.join(Path(v).name for v in args.video)}; tahlil kadri eni "
             f"{args.width}; har sinov {args.seconds:.0f} s; sikl "
             f"{'bir oqimli' if args.serial else 'uch oqimli'}; barcha bosqichlar "
             "(detektor, poza, yuz, kiyim, jonli kadr).", "",
             "| Oqim | O'rtacha kadr/s (min-max) | Kechikish max, ms | Tashlangan | Detektor ms "
             "| Poza ms | Yuz ms | Kiyim ms | GPU max | GPU xotira | Harorat |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for n in args.streams:
        print(f"{n} ta oqim, {args.seconds:.0f} s ...", flush=True)
        rep = run(n, args.video, args.seconds, args.width, args.serial)
        if "cameras" not in rep:
            print("xato:", rep.get("error"))
            continue
        cams = rep["cameras"].values()
        # o'rtacha: qayta ishlangan kadrlar / davomiylik (oxirgi 2 s oyna emas)
        fps = [c["processed"] / args.seconds for c in cams]
        lag = max(c["lag_ms"] for c in cams)
        drop = sum(c["dropped"] for c in cams)
        proc = sum(c["processed"] for c in cams)
        row = (f"| {n} | {min(fps):.1f}-{max(fps):.1f} | {lag} | {drop} / {proc} | "
               f"{rep['det_ms']} | {rep['pose_ms']} | {rep['face_ms']} | {rep['app_ms']} | "
               f"{rep.get('gpu_max_util', '—')}% | {rep.get('gpu_max_mem_gb', '—')} GB | "
               f"{rep.get('gpu_max_temp', '—')}°C |")  # fmt: skip
        print(row)
        lines.append(row)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text("\n".join(lines) + "\n")
        print("hisobot:", args.md)


if __name__ == "__main__":
    main()
