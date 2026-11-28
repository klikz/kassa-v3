"""`settings` jadvalidagi kalit-qiymat sozlamalari (standart qiymatlar bilan)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.storage.models import Setting


def get_setting[T: BaseModel](db: Session, key: str, model: type[T]) -> T:
    row = db.get(Setting, key)
    data: dict[str, Any] = row.value if row and isinstance(row.value, dict) else {}
    return model.model_validate(data)


def put_setting(db: Session, key: str, value: BaseModel) -> None:
    row = db.get(Setting, key)
    data = value.model_dump(mode="json")
    if row is None:
        db.add(Setting(key=key, value=data))
    else:
        row.value = data
