"""rasm namunalari (label_samples) va desk_put hodisa turi

Revision ID: 6b1d0e4c2a77
Revises: 19856e7d8781
Create Date: 2026-11-30 10:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "6b1d0e4c2a77"
down_revision: str | Sequence[str] | None = "19856e7d8781"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_TYPES = (
    "session_open", "session_close", "desk_take", "desk_cross", "hand_contact", "money_transfer",
    "handshake", "item_transfer", "after_hours", "camera_offline", "camera_blocked",
    "camera_frozen", "camera_moved",
)  # fmt: skip


def upgrade() -> None:
    op.execute("ALTER TYPE event_type ADD VALUE IF NOT EXISTS 'desk_put' AFTER 'desk_take'")
    json = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
    op.create_table(
        "label_samples",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("event_id", sa.Integer(), nullable=True),
        sa.Column("camera_id", sa.String(length=64), nullable=True),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("image_path", sa.String(length=512), nullable=False),
        sa.Column("data_path", sa.String(length=512), nullable=False),
        sa.Column("suggestion", sa.String(length=32), nullable=True),
        sa.Column("suggestion_source", sa.String(length=32), nullable=True),
        sa.Column("suggestion_score", sa.Float(), nullable=True),
        sa.Column("label", sa.String(length=32), nullable=True),
        sa.Column("labeled_by_user_id", sa.Integer(), nullable=True),
        sa.Column("labeled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("split", sa.String(length=8), nullable=False),
        sa.Column("meta", json, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),  # fmt: skip
        sa.ForeignKeyConstraint(
            ["event_id"],
            ["events.id"],
            name=op.f("fk_label_samples_event_id_events"),
            ondelete="SET NULL",
        ),  # fmt: skip
        sa.ForeignKeyConstraint(
            ["camera_id"],
            ["cameras.id"],
            name=op.f("fk_label_samples_camera_id_cameras"),
            ondelete="SET NULL",
        ),  # fmt: skip
        sa.ForeignKeyConstraint(
            ["labeled_by_user_id"],
            ["users.id"],
            name=op.f("fk_label_samples_labeled_by_user_id_users"),
            ondelete="SET NULL",
        ),  # fmt: skip
        sa.PrimaryKeyConstraint("id", name=op.f("pk_label_samples")),
    )
    for col in ("kind", "event_id", "at", "label"):
        op.create_index(op.f(f"ix_label_samples_{col}"), "label_samples", [col])


def downgrade() -> None:
    for col in ("kind", "event_id", "at", "label"):
        op.drop_index(op.f(f"ix_label_samples_{col}"), table_name="label_samples")
    op.drop_table("label_samples")
    # enum qiymatini olib tashlash: desk_put hodisalari o'chiriladi, tur qayta yaratiladi
    op.execute("DELETE FROM events WHERE type = 'desk_put'")
    op.execute("UPDATE event_reviews SET corrected_type = NULL WHERE corrected_type = 'desk_put'")
    op.execute("ALTER TYPE event_type RENAME TO event_type_old")
    op.execute("CREATE TYPE event_type AS ENUM (" + ", ".join(f"'{t}'" for t in OLD_TYPES) + ")")
    op.execute("ALTER TABLE events ALTER COLUMN type TYPE event_type "
               "USING type::text::event_type")  # fmt: skip
    op.execute("ALTER TABLE event_reviews ALTER COLUMN corrected_type TYPE event_type "
               "USING corrected_type::text::event_type")  # fmt: skip
    op.execute("DROP TYPE event_type_old")
