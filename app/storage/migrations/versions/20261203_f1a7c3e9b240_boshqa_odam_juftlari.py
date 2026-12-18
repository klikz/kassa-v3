"""admin "boshqa-boshqa odam" deb belgilagan shaxs juftlari

Revision ID: f1a7c3e9b240
Revises: b5e8d3f6a914
Create Date: 2026-12-03 18:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f1a7c3e9b240"
down_revision: str | Sequence[str] | None = "b5e8d3f6a914"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "person_distinct",
        sa.Column("person_a_id", sa.Integer(), nullable=False),
        sa.Column("person_b_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
        sa.ForeignKeyConstraint(["person_a_id"], ["persons.id"], ondelete="CASCADE",
                                name=op.f("fk_person_distinct_person_a_id_persons")),
        sa.ForeignKeyConstraint(["person_b_id"], ["persons.id"], ondelete="CASCADE",
                                name=op.f("fk_person_distinct_person_b_id_persons")),
        sa.PrimaryKeyConstraint("person_a_id", "person_b_id", name=op.f("pk_person_distinct")),
    )  # fmt: skip


def downgrade() -> None:
    op.drop_table("person_distinct")
