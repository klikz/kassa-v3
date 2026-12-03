"""Bazadagi kamera yozuvidan video manba sozlamasini yasash va bitta kadr olish."""

from __future__ import annotations

import os
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path

from app.capture.ffbin import ffmpeg_bin
from app.capture.source import (
    SourceConfig,
    SourceKind,
    build_rtsp_url,
    redact_text,
    with_credentials,
)
from app.config import Settings
from app.storage.models import Camera


def _env_key(camera_id: str, name: str) -> str:
    return f"CAM_{re.sub(r'[^A-Za-z0-9]', '_', camera_id).upper()}_{name}"


@lru_cache
def _dotenv() -> dict[str, str | None]:
    from dotenv import dotenv_values

    return dict(dotenv_values(".env"))


def _env(key: str) -> str | None:
    """Jarayon muhiti, bo'lmasa `.env` fayli (CLI asboblarda muhitga eksport qilinmagan)."""
    return os.environ.get(key) or _dotenv().get(key) or None


def credentials(cam: Camera, settings: Settings) -> tuple[str, str, str]:
    """(login, parol, manba). Kamera uchun alohida qiymat `.env` da
    `CAM_<ID>_USER` / `CAM_<ID>_PASSWORD` (masalan CAM_CAM_K1_CASHIER_PASSWORD),
    bo'lmasa umumiy `CAMERA_USER` / `CAMERA_PASSWORD`."""
    user = _env(_env_key(cam.id, "USER"))
    pwd = _env(_env_key(cam.id, "PASSWORD"))
    if user or pwd:
        return user or settings.camera_user, pwd or "", "kamera uchun alohida (.env)"
    if settings.camera_user:
        return settings.camera_user, settings.camera_password.get_secret_value(), "umumiy (.env)"
    return "", "", "berilmagan"


def source_config(
    cam: Camera, settings: Settings, *, sub: bool = False, **overrides: object
) -> SourceConfig:
    kind = SourceKind(cam.source_kind)
    if kind is SourceKind.rtsp:
        user, pwd, _ = credentials(cam, settings)
        if cam.rtsp_url:
            uri = with_credentials(cam.rtsp_url, user, pwd)
        else:
            if not cam.host:
                raise ValueError("Kamera IP manzili berilmagan")
            path = cam.rtsp_path_sub if sub else cam.rtsp_path_main
            uri = build_rtsp_url(
                cam.host, channel=cam.channel, sub=sub, port=cam.port, user=user, password=pwd,
                path=path or None,
            )  # fmt: skip
    else:
        if not cam.source_path:
            raise ValueError("Manba yo'li berilmagan")
        uri = cam.source_path
    return SourceConfig(kind=kind, uri=uri, name=cam.id, **overrides)  # type: ignore[arg-type]


def grab_snapshot(cfg: SourceConfig, out: Path, width: int = 1280, timeout: float = 20) -> Path:
    """Manbadan bitta kadrni JPEG qilib saqlaydi."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.jpg")
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if cfg.kind is SourceKind.rtsp:
        cmd += ["-rtsp_transport", "tcp", "-timeout", "8000000"]
    elif cfg.kind is SourceKind.webcam:
        cmd += ["-f", "v4l2"]
    cmd += ["-i", cfg.uri, "-frames:v", "1", "-vf", f"scale='min({width},iw)':-2", "-q:v", "3"]
    cmd += [str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not tmp.exists():
        raise RuntimeError(redact_text(r.stderr.strip())[-300:] or "kadr olinmadi")
    tmp.replace(out)
    return out


def snapshot_path(data_dir: Path, camera_id: str) -> Path:
    return data_dir / "snapshots" / f"{camera_id}.jpg"


def snapshot_fresh(path: Path, max_age_s: float) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < max_age_s
