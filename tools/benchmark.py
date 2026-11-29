"""Modellar tezligi (T3.7): o'rnatilgan har model RTX 4090 da TensorRT FP16 bilan, paket
o'lchamlari bo'yicha. Aniqlik solishtiruvi belgilangan test to'plami (T5.1) bilan alohida.

    uv run python -m tools.benchmark [--md docs/modellar-tezlik.md]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def timeit(fn: Callable[[], object], warmup: int = 5, n: int = 30) -> float:
    for _ in range(warmup):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    args = ap.parse_args()

    from app.logic.sysmon import gpu_stats
    from app.vision.face import FaceEngine
    from app.vision.models import RTMPose, YoloxDetector
    from app.vision.reid import YoutuReid

    rng = np.random.default_rng(0)
    img = (rng.random((1080, 1920, 3)) * 255).astype(np.uint8)
    rows: list[tuple[str, str, float, float]] = []  # model, paket, ms, ms/kadr

    det = YoloxDetector()
    for b in (1, 3, 8):
        ms = timeit(lambda b=b: det([img] * b))
        rows.append((det.name, str(b), ms, ms / b))
    pose = RTMPose()
    boxes = np.array([[800, 200, 1100, 900, 0.9]], np.float32)
    for b in (1, 8, 32):
        ms = timeit(lambda b=b: pose([img], [np.repeat(boxes, b, 0)]))
        rows.append((pose.name, f"{b} odam", ms, ms / b))
    reid = YoutuReid()
    crop = img[200:700, 800:1050]
    for b in (1, 16, 32):
        ms = timeit(lambda b=b: reid([crop] * b))
        rows.append((reid.name, f"{b} kesma", ms, ms / b))
    face = FaceEngine()
    head = cv2.resize(img[100:400, 850:1150], (320, 320))
    ms = timeit(lambda: face._detect(head))
    rows.append(("face_yunet_2023mar (CPU)", "320 px", ms, ms))
    aligned = cv2.resize(head, (112, 112))
    ms = timeit(lambda: face.rec.feature(aligned))
    rows.append(("face_sface_2021dec (CPU)", "1 yuz", ms, ms))

    gpu = (gpu_stats() or [{}])[0]
    lines = [f"# Modellar tezligi ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"GPU: {gpu.get('name', '?')}, ONNX Runtime + TensorRT FP16 (yuz modellari OpenCV, "
             "CPU). `tools/benchmark.py` bilan o'lchangan, kadr 1920x1080.", "",
             "| Model | Paket | ms/chaqiriq | ms/birlik |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {m} | {b} | {ms:.1f} | {per:.2f} |" for m, b, ms, per in rows]
    text = "\n".join(lines)
    print(text)
    if args.md:
        Path(args.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
