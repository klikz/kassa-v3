"""loguru sozlamasi: konsol va aylanadigan log fayllari."""

from __future__ import annotations

import sys

from loguru import logger

from app.config import get_settings


def setup_logging(process: str) -> None:
    settings = get_settings()
    logger.remove()
    logger.add(sys.stderr, level=settings.log_level)
    log_dir = settings.data_dir / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_dir / f"{process}.log",
            level=settings.log_level,
            rotation="50 MB",
            retention=10,
            compression="gz",
        )
    except PermissionError:
        logger.warning("Log papkasiga yozib bo'lmadi: {}", log_dir)
