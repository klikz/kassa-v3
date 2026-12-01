"""telegram navbati: sessiya zanjiri ustunlari

Revision ID: e9a3b7c4d1f0
Revises: c7d2e5a1f9b3
Create Date: 2026-11-30 16:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "e9a3b7c4d1f0"
down_revision: str | Sequence[str] | None = "c7d2e5a1f9b3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE = "telegram_queue"


def upgrade() -> None:
    json = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
    op.add_column(TABLE, sa.Column("session_id", sa.Integer(), nullable=True))
    op.add_column(TABLE, sa.Column("kind", sa.String(length=16), nullable=True))
    op.add_column(TABLE, sa.Column("media_type", sa.String(length=16), nullable=True))
    op.add_column(TABLE, sa.Column("media_path", sa.String(length=512), nullable=True))
    op.add_column(TABLE, sa.Column("meta", json, nullable=True))
    op.add_column(TABLE, sa.Column("reply_to_id", sa.Integer(), nullable=True))
    op.add_column(TABLE, sa.Column("tg_message_id", sa.BigInteger(), nullable=True))
    op.create_index(op.f("ix_telegram_queue_session_id"), TABLE, ["session_id"])
    op.create_foreign_key(op.f("fk_telegram_queue_session_id_sessions"), TABLE, "sessions",
                          ["session_id"], ["id"], ondelete="SET NULL")  # fmt: skip
    op.create_foreign_key(op.f("fk_telegram_queue_reply_to_id_telegram_queue"), TABLE, TABLE,
                          ["reply_to_id"], ["id"], ondelete="SET NULL")  # fmt: skip


def downgrade() -> None:
    op.drop_constraint(op.f("fk_telegram_queue_reply_to_id_telegram_queue"), TABLE)
    op.drop_constraint(op.f("fk_telegram_queue_session_id_sessions"), TABLE)
    op.drop_index(op.f("ix_telegram_queue_session_id"), table_name=TABLE)
    for col in ("tg_message_id", "reply_to_id", "meta", "media_path", "media_type", "kind",
                "session_id"):  # fmt: skip
        op.drop_column(TABLE, col)
