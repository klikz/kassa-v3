"""kassa sessiyasi: kassa, kassir, xonaga kirish/chiqish vaqti; desk_pass va stranger hodisalari

Revision ID: b5e8d3f6a914
Revises: e9a3b7c4d1f0
Create Date: 2026-12-02 22:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b5e8d3f6a914"
down_revision: str | Sequence[str] | None = "e9a3b7c4d1f0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NEW_TYPES = ("desk_pass", "stranger")


def upgrade() -> None:
    op.execute("ALTER TYPE event_type ADD VALUE IF NOT EXISTS 'desk_pass' AFTER 'desk_put'")
    op.execute("ALTER TYPE event_type ADD VALUE IF NOT EXISTS 'stranger' AFTER 'after_hours'")
    op.add_column("sessions", sa.Column("till", sa.SmallInteger(), nullable=True))
    op.add_column("sessions", sa.Column("cashier_person_id", sa.Integer(), nullable=True))
    op.add_column("sessions", sa.Column("entered_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("sessions", sa.Column("left_at", sa.DateTime(timezone=True), nullable=True))
    op.create_foreign_key(
        op.f("fk_sessions_cashier_person_id_persons"),
        "sessions",
        "persons",
        ["cashier_person_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(op.f("ix_sessions_till"), "sessions", ["till"])


def downgrade() -> None:
    op.drop_index(op.f("ix_sessions_till"), table_name="sessions")
    op.drop_constraint(op.f("fk_sessions_cashier_person_id_persons"), "sessions",
                       type_="foreignkey")  # fmt: skip
    for c in ("left_at", "entered_at", "cashier_person_id", "till"):
        op.drop_column("sessions", c)
    # enum qiymatini olib tashlash: shu turdagi hodisalar o'chiriladi, tur qayta yaratiladi
    quoted = ", ".join(f"'{t}'" for t in NEW_TYPES)
    op.execute(f"DELETE FROM events WHERE type IN ({quoted})")
    op.execute(f"UPDATE event_reviews SET corrected_type = NULL WHERE corrected_type IN ({quoted})")
    labels = op.get_bind().execute(sa.text(
        "SELECT e.enumlabel FROM pg_enum e JOIN pg_type t ON t.oid = e.enumtypid "
        "WHERE t.typname = 'event_type' ORDER BY e.enumsortorder")).scalars().all()  # fmt: skip
    old = ", ".join(f"'{x}'" for x in labels if x not in NEW_TYPES)
    op.execute("ALTER TYPE event_type RENAME TO event_type_old")
    op.execute(f"CREATE TYPE event_type AS ENUM ({old})")
    for table, column in (("events", "type"), ("event_reviews", "corrected_type")):
        op.execute(f"ALTER TABLE {table} ALTER COLUMN {column} TYPE event_type "
                   f"USING {column}::text::event_type")  # fmt: skip
    op.execute("DROP TYPE event_type_old")
