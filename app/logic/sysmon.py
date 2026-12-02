"""Tizim ko'rsatkichlari (T7.5): GPU (nvidia-smi), disk, ogohlantirishlar."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

GPU_KEY = "kassa3:gpu"
FIELDS = "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,name"


def gpu_stats(timeout: float = 5.0) -> list[dict[str, Any]]:
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=timeout)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return []
    out = []
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            continue

        def num(x: str) -> float | None:
            try:
                return float(x)
            except ValueError:
                return None

        out.append({"temp_c": num(p[0]), "util_pct": num(p[1]), "mem_used_mb": num(p[2]),
                    "mem_total_mb": num(p[3]), "power_w": num(p[4]), "name": p[5]})  # fmt: skip
    return out


def disk_stats(path: Path) -> dict[str, float]:
    p = path if path.exists() else Path("/")
    u = shutil.disk_usage(p)
    return {"total_gb": round(u.total / 1e9, 1), "free_gb": round(u.free / 1e9, 1),
            "free_ratio": round(u.free / u.total, 3)}  # fmt: skip


def warnings(disk: dict[str, float], gpus: list[dict], default_admin: bool,
             recorders: dict[str, dict]) -> list[str]:  # fmt: skip
    w = []
    if default_admin:
        w.append("Standart admin paroli (admin123) hali almashtirilmagan")
    if disk.get("free_ratio", 1) < 0.10:
        w.append(f"Diskda joy kam: {disk['free_gb']} GB bo'sh ({disk['free_ratio']:.0%})")
    for g in gpus:
        if (g.get("temp_c") or 0) >= 85:
            w.append(f"GPU harorati yuqori: {g['temp_c']:.0f}°C")
    for cam, st in recorders.items():
        if st and st.get("recording") is False:
            w.append(f"{cam}: yozuv to'xtagan ({(st.get('record_error') or '')[:80]})")
    return w
