"""Qaysi `ffmpeg` ishlatiladi: GPU kodlash (NVENC) ishlaydigani.

Yangi ffmpeg yig'malari drayverdan yangiroq NVENC API talab qilishi mumkin (masalan 9.0: API 13.1,
drayver 595: 13.0). Unda video CPU'da (libx264) kodlanadi va 12 yadrogacha band qiladi. Shuning
uchun nomzodlar sinab ko'riladi: `FFMPEG_BIN` (berilsa faqat u), PATH'dagi `ffmpeg`, tizimniki.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache

CANDIDATES = ("ffmpeg", "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg")


def _nvenc_works(binary: str) -> bool:
    """Bitta kichik kadrni h264_nvenc bilan kodlay oladimi."""
    cmd = [binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "lavfi",
           "-i", "color=black:s=256x256:d=0.1", "-frames:v", "1", "-c:v", "h264_nvenc",
           "-f", "null", "-"]  # fmt: skip
    try:
        return subprocess.run(cmd, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@lru_cache
def ffmpeg_bin() -> str:
    if forced := os.environ.get("FFMPEG_BIN"):
        return forced
    found = list(dict.fromkeys(p for c in CANDIDATES if (p := shutil.which(c))))
    for binary in found:
        if _nvenc_works(binary):
            return binary
    return found[0] if found else "ffmpeg"


@lru_cache
def nvenc_available() -> bool:
    return _nvenc_works(ffmpeg_bin())
