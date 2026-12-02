"""telegram chat: ruxsat berilgan vaqt (yangi chatga eski sessiyalar yuborilmasin)

Revision ID: d3a1f7c2e8b4
Revises: b5e8d3f6a914
Create Date: 2026-12-02 23:40:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d3a1f7c2e8b4"
down_revision: str | Sequence[str] | None = "b5e8d3f6a914"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "telegram_chats", sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("telegram_chats", "approved_at")
