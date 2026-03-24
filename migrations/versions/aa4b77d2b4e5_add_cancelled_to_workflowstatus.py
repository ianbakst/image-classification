"""add_CANCELLED_to_workflowstatus

Revision ID: aa4b77d2b4e5
Revises: b0dda94e3355
Create Date: 2026-03-24 00:04:06.249446

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel
import sqlmodel.sql.sqltypes


# revision identifiers, used by Alembic.
revision: str = 'aa4b77d2b4e5'
down_revision: Union[str, Sequence[str], None] = 'b0dda94e3355'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("COMMIT")
    op.execute("ALTER TYPE workflowstatus ADD VALUE IF NOT EXISTS 'CANCELLED'")

def downgrade() -> None:
    pass  # Postgres cannot remove enum values


def downgrade() -> None:
    """Downgrade schema."""
    pass
