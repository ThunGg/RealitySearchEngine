"""Distinguish unfinished reservations from committed slot tombstones."""

import sqlalchemy as sa
from alembic import context, op

revision = "0003_claim_ownership"
down_revision = "0002_minute_slots"
branch_labels = None
depends_on = None


def upgrade():
    if context.config.attributes["database_kind"] != "samples":
        return
    op.add_column("sample_claims", sa.Column("owner_token", sa.Text))
    # Mark all existing claims as completed: a missing sample may have been removed
    # by retention, and its slot must stay reserved until the claim expires.
    op.add_column(
        "sample_claims", sa.Column("completed", sa.Integer, nullable=False, server_default="1")
    )


def downgrade():
    raise RuntimeError("Restore a backup to downgrade claim ownership")
