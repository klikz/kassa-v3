"""Ilova sozlamalari. Qiymatlar `.env` faylidan va muhit o'zgaruvchilaridan olinadi."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class CameraSeed(BaseModel):
    """Bazada kamera yozuvi bo'lmasa yaratiladigan boshlang'ich kamera."""

    id: str
    name: str
    role: str  # general | customer | cashier
    host: str
    till: int | None = None  # kassa raqami (umumiy kamerada yo'q)
    description: str = ""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://kassa:CHANGE_ME@localhost:5432/kassa"
    redis_url: str = "redis://localhost:6379/0"

    camera_user: str = ""
    camera_password: SecretStr = SecretStr("")

    # 1-kassa kameralari
    cam_general_host: str = "192.168.0.52"
    cam_k1_customer_host: str = "192.168.0.24"
    cam_k1_cashier_host: str = "192.168.0.21"

    telegram_bot_token: SecretStr = SecretStr("")
    telegram_chat_id: str = ""

    data_dir: Path = Path("/var/lib/kassa")
    log_level: str = "INFO"

    session_ttl_hours: int = 12
    cookie_secure: bool = False

    def camera_seeds(self) -> list[CameraSeed]:
        return [
            CameraSeed(
                id="cam-general",
                name="Umumiy",
                role="general",
                host=self.cam_general_host,
                description="Eshik, kirish/chiqish, butun tana va kiyim, xona, tungi nazorat",
            ),
            CameraSeed(
                id="cam-k1-customer",
                name="1-kassa: mijoz yuzi",
                role="customer",
                host=self.cam_k1_customer_host,
                till=1,
                description="Mijoz yuzi (asosiy yuz manbai), mijoz qo'llari old tomondan",
            ),
            CameraSeed(
                id="cam-k1-cashier",
                name="1-kassa: kassir",
                role="cashier",
                host=self.cam_k1_cashier_host,
                till=1,
                description=(
                    "Kassir yuzi va qo'llari; mijoz turgan joy, mijoz qo'llari va "
                    "qo'l egasini aniqlash uchun asosiy kamera"
                ),
            ),
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
