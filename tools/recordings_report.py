"""Yozuvlar jadvali (T3.5): har kamera, har kun va soat bo'yicha qamrov, uzilishlar, hajm,
yorug'lik (kunduz / kechqurun / IR) va (ixtiyoriy) odamlar soni.

    uv run python -m tools.recordings_report                     # jadval terminalda
    uv run python -m tools.recordings_report --md docs/recordings/jadval.md --people

Har soatdan bitta kadr olinadi (segment o'rtasidan). IR: rangsiz tasvir (to'yinganlik past).
`--people`: o'sha kadrda odam detektori (GPU) - xilma-xillikni baholash uchun.
"""

from __future__ import annotations

import argparse
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from app.capture.recorder import list_segments


def grab(path: Path, at_s: float = 5.0) -> np.ndarray | None:
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(at_s), "-i", str(path), "-frames:v", "1",
           "-vf", "scale=960:-2", "-f", "image2pipe", "-vcodec", "png", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, timeout=60)
    if r.returncode != 0 or not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


def light(img: np.ndarray) -> str:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = float(hsv[..., 1].mean()), float(hsv[..., 2].mean())
    if sat < 12:
        return "IR"
    return "kunduz" if val > 110 else "kechqurun"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="recordings papkasi (standart: DATA_DIR/recordings)")
    ap.add_argument("--md", help="markdown faylga yozish")
    ap.add_argument("--people", action="store_true", help="har soat kadrida odamlarni sanash")
    ap.add_argument("--days", type=int, default=31)
    args = ap.parse_args()

    from app.config import get_settings

    root = Path(args.root) if args.root else get_settings().data_dir / "recordings"
    det = None
    if args.people:
        from app.vision.models import YoloxDetector

        det = YoloxDetector()
    since = datetime.now() - timedelta(days=args.days)
    lines = ["| Kamera | Sana | Soatlar | Yozilgan | Uzilishlar | Hajm | Yorug'lik | Odamlar |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    total_gb = 0.0
    for cam_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        segs = [s for s in list_segments(cam_dir) if s.start >= since]
        by_day = defaultdict(list)
        for s in segs:
            by_day[s.start.date()].append(s)
        for day, ss in sorted(by_day.items()):
            ss.sort(key=lambda s: s.start)
            size = sum(s.path.stat().st_size for s in ss if s.path.exists())
            total_gb += size / 1e9
            rec_s = sum((s.end - s.start).total_seconds() for s in ss)
            gaps = [(a.end, b.start) for a, b in zip(ss, ss[1:], strict=False)
                    if (b.start - a.end).total_seconds() > 30]  # fmt: skip
            hours = sorted({s.start.hour for s in ss})
            lights, people = defaultdict(int), []
            for h in hours:
                cand = [s for s in ss if s.start.hour == h]
                img = grab(cand[len(cand) // 2].path)
                if img is None:
                    continue
                lights[light(img)] += 1
                if det is not None:
                    people.append(len(det([img])[0]))
            lt = ", ".join(f"{k} {v} soat" for k, v in sorted(lights.items()))
            gap_txt = (f"{len(gaps)} ta, eng uzuni "
                       f"{max((b - a).total_seconds() for a, b in gaps) / 60:.0f} daq"
                       if gaps else "yo'q")  # fmt: skip
            lines.append(
                f"| `{cam_dir.name}` | {day} | {hours[0]:02d}-{hours[-1] + 1:02d} | "
                f"{rec_s / 3600:.1f} soat | {gap_txt} | {size / 1e9:.1f} GB | {lt or '—'} | "
                f"{max(people) if people else '—'} |"
            )
    lines += ["", f"Jami: {total_gb:.1f} GB"]
    text = "\n".join(lines)
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        head = (
            f"# Yozuvlar jadvali ({datetime.now():%Y-%m-%d %H:%M})\n\n"
            "`tools/recordings_report.py` bilan yaratilgan. Har soatdan bitta kadr; "
            "odamlar: shu kadrlardagi eng ko'p son.\n\n"
        )
        Path(args.md).write_text(head + text + "\n")


if __name__ == "__main__":
    main()
