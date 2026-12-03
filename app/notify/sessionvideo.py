"""Sessiya videosi: kamera yozuvidan klip, brauzer va telefonda ochiladigan H.264 720p,
Telegram bot chegarasiga (50 MB) sig'adigan qismlar.

Kodlash GPU'da: dekodlash (NVDEC), kichraytirish (`scale_cuda`) va H.264 (NVENC). 60 s lik 4K
klipga 0.9 s CPU, libx264 bilan 32 s (12 yadrogacha band qilardi; o'lchov: 2026-12-03). GPU yo'li
ishlamasa NVENC + CPU kichraytirish, u ham bo'lmasa libx264."""

from __future__ import annotations

import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

from app.capture.ffbin import ffmpeg_bin, nvenc_available
from app.capture.recorder import cut_clip

BITRATE = 1_200_000
MAX_BITRATE = 1_500_000
PART_S = 240  # MAX_BITRATE da ~45 MB
MAX_PART_BYTES = 49 * 1024 * 1024
MAX_SESSION_S = 1200  # undan uzun sessiyaning boshi va oxiri yuboriladi


def windows(start: float, end: float, limit_s: float = MAX_SESSION_S
            ) -> list[tuple[float, float]]:  # fmt: skip
    """Yuboriladigan vaqt oraliqlari: uzun sessiyada boshi va oxiri."""
    if end - start <= limit_s:
        return [(start, end)]
    half = limit_s / 2
    return [(start, start + half), (end - half, end)]


def codecs() -> tuple[str, ...]:
    """Sinab ko'riladigan yo'llar, eng yengili birinchi."""
    return ("gpu", "nvenc", "x264") if nvenc_available() else ("x264",)


def _encode(src: Path, pattern: Path, codec: str) -> subprocess.CompletedProcess:
    rate = ["-b:v", str(BITRATE), "-maxrate", str(MAX_BITRATE), "-bufsize", str(2 * MAX_BITRATE)]
    if codec == "gpu":
        decode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        picture = ["-vf", "scale_cuda=w='min(1280,iw)':h=-2:format=nv12"]
    else:
        decode = []
        picture = ["-vf", "scale='min(1280,iw)':-2", "-pix_fmt", "yuv420p"]
    video = (["-c:v", "h264_nvenc", "-forced-idr", "1", *rate] if codec in ("gpu", "nvenc")
             else ["-c:v", "libx264", "-preset", "veryfast", *rate])  # fmt: skip
    cmd = [
        ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *decode,
        "-i", str(src), *picture, "-an", *video,
        "-force_key_frames", f"expr:gte(t,n_forced*{PART_S})",
        "-f", "segment", "-segment_time", str(PART_S), "-reset_timestamps", "1",
        "-segment_format", "mp4", "-segment_format_options", "movflags=+faststart",
        str(pattern),
    ]  # fmt: skip
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1800)


def render(recordings: Path, out_dir: Path, camera_id: str, start: float, end: float,
           tag: str = "") -> list[Path]:  # fmt: skip
    """[start, end] (Unix vaqti) oralig'idagi video qismlari. Yozuv yo'q bo'lsa xato."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{camera_id}{tag}"
    local = [datetime.fromtimestamp(x).replace(tzinfo=None) for x in (start, end)]
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        src = cut_clip(recordings / camera_id, local[0], local[1], Path(tmp) / "src.mp4")
        for codec in codecs():
            for old in out_dir.glob(f"{stem}_*.mp4"):
                old.unlink()
            r = _encode(src, out_dir / f"{stem}_%02d.mp4", codec)
            parts = sorted(out_dir.glob(f"{stem}_*.mp4"))
            if r.returncode == 0 and parts:
                break
        else:
            raise RuntimeError(r.stderr.strip()[-300:] or "video tayyorlanmadi")
    parts = [p for p in parts if p.stat().st_size > 0]
    if big := [p.name for p in parts if p.stat().st_size > MAX_PART_BYTES]:
        raise RuntimeError(f"qism juda katta: {', '.join(big)}")
    return parts
