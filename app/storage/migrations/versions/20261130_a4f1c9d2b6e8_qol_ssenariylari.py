"""qo'l ssenariylari soddalashtirildi: pul (3 xil) -> money, hujjat va telefon -> other_item

Revision ID: a4f1c9d2b6e8
Revises: 6b1d0e4c2a77
Create Date: 2026-11-30 12:00:00

"""

from collections.abc import Sequence

from alembic import op

revision: str = "a4f1c9d2b6e8"
down_revision: str | Sequence[str] | None = "6b1d0e4c2a77"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("UPDATE staged_takes SET scenario = 'money' "
               "WHERE scenario IN ('money_single', 'money_stack', 'money_folded')")  # fmt: skip
    op.execute("UPDATE staged_takes SET scenario = 'other_item' "
               "WHERE scenario IN ('document', 'phone')")  # fmt: skip


def downgrade() -> None:
    """Eski bo'linishni tiklab bo'lmaydi: yozuvlar yangi nomda qoladi."""
