"""yuz uchun ikkinchi model vektori (AuraFace)

Revision ID: c7d2e5a1f9b3
Revises: a4f1c9d2b6e8
Create Date: 2026-11-30 14:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c7d2e5a1f9b3"
down_revision: str | Sequence[str] | None = "a4f1c9d2b6e8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("face_embeddings", sa.Column("vector2", sa.LargeBinary(), nullable=True))


def downgrade() -> None:
    op.drop_column("face_embeddings", "vector2")
