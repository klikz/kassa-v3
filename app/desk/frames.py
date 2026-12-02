"""Hodisa paytidagi aniq kadrlar: `desk` so'raydi, `vision` xotirasidagi kadrdan yozib beradi.

Yozuvdan kesilgan kadr kalit kadrga bog'liq (1-2 s siljiydi), qo'l uchrashuvi esa 0.2-1 s davom
etadi. Shuning uchun `vision` oxirgi `KEEP_S` soniya kadrlarini (JPEG) xotirada ushlab turadi,
`desk` hodisani topishi bilan (1-3 s ichida) Redis navbati orqali vaqtini aytadi.
Fayl: `<DATA_DIR>/desk/frames/<kun>/<kamera>/<ms>.jpg`.
"""

from __future__ import annotations

import json
import shutil
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REQUESTS = "kassa3:frame_requests"
KEEP_S = 25.0
WIDTH = 1600
MAX_GAP_S = 0.35
KEEP_DAYS = 2
MAX_REQUESTS = 200


def frames_root(data_dir: Path) -> Path:
    return Path(data_dir) / "desk" / "frames"


def frame_path(root: Path, camera_id: str, t: float) -> Path:
    day = datetime.fromtimestamp(t).strftime("%Y%m%d")
    return root / day / camera_id / f"{int(t * 1000)}.jpg"


def request(redis, camera_id: str, times: list[float]) -> None:
    if redis is None:
        return
    redis.rpush(REQUESTS, json.dumps({"camera": camera_id, "times": [round(t, 3) for t in times]}))
    redis.ltrim(REQUESTS, -MAX_REQUESTS, -1)
    redis.expire(REQUESTS, 60)


def nearest(root: Path, camera_id: str, t: float, gap_s: float = 0.5) -> tuple[float, Path] | None:
    """Saqlangan kadrlardan `t` ga eng yaqini."""
    folder = frame_path(root, camera_id, t).parent
    best = None
    for p in folder.glob("*.jpg") if folder.is_dir() else []:
        if not p.stem.isdigit():
            continue
        at = int(p.stem) / 1000
        if abs(at - t) <= gap_s and (best is None or abs(at - t) < abs(best[0] - t)):
            best = (at, p)
    return best


def prune(root: Path, now: datetime | None = None) -> None:
    oldest = ((now or datetime.now()) - timedelta(days=KEEP_DAYS)).strftime("%Y%m%d")
    for d in root.iterdir() if root.is_dir() else []:
        if d.is_dir() and d.name.isdigit() and d.name < oldest:
            shutil.rmtree(d, ignore_errors=True)


class FrameBuffer:
    """`vision` tomoni: har kameraning oxirgi kadrlari va so'rovlarni bajarish."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.frames: dict[str, deque] = {}
        self.pending: list[dict[str, Any]] = []
        self.pruned = ""

    def push(self, camera_id: str, t: float, frame: np.ndarray) -> None:
        k = min(1.0, WIDTH / frame.shape[1])
        img = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return
        q = self.frames.setdefault(camera_id, deque())
        q.append((t, jpg.tobytes()))
        while q and q[0][0] < t - KEEP_S:
            q.popleft()

    def serve(self, redis, now: float) -> int:
        """Navbatdagi so'rovlar; kadri hali kelmagani keyingi safarga qoladi."""
        if redis is not None:
            while (raw := redis.lpop(REQUESTS)) is not None:
                self.pending.append(json.loads(raw))
        done, rest = 0, []
        for r in self.pending:
            q = self.frames.get(r["camera"])
            left = []
            for t in r["times"]:
                if not q or q[-1][0] < t:
                    if now - t < KEEP_S:
                        left.append(t)
                    continue
                at, jpg = min(q, key=lambda x: abs(x[0] - t))
                if abs(at - t) > MAX_GAP_S:
                    continue
                out = frame_path(self.root, r["camera"], at)
                if not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(jpg)
                done += 1
            if left:
                rest.append({**r, "times": left})
        self.pending = rest[-MAX_REQUESTS:]
        day = datetime.fromtimestamp(now).strftime("%Y%m%d")
        if day != self.pruned:
            self.pruned = day
            prune(self.root)
        return done
