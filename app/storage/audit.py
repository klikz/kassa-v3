"""Amallar jurnali (audit)."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.storage.models import AuditLog, User


def audit(
    db: Session,
    user: User | None,
    action: str,
    entity: str = "",
    entity_id: object | None = None,
    details: dict[str, Any] | None = None,
    ip: str | None = None,
) -> None:
    """Jurnalga yozuv qo'shadi (commit chaqiruvchi tomonda)."""
    db.add(
        AuditLog(
            user_id=user.id if user else None,
            username=user.username if user else "",
            action=action,
            entity=entity,
            entity_id=None if entity_id is None else str(entity_id),
            details=details,
            ip=ip,
        )
    )
