"""Keep first sample per source/UTC minute; archive legacy duplicates losslessly."""

import sqlalchemy as sa
from alembic import context, op

from rse.time_slots import minute_slot

revision = "0002_minute_slots"
down_revision = "0001_adopt_legacy"
branch_labels = None
depends_on = None


def upgrade():
    if context.config.attributes["database_kind"] != "samples":
        return
    conn = op.get_bind()
    op.add_column("samples", sa.Column("minute_slot", sa.Integer))
    # Preserve full original rows before removing duplicates/invalid timestamps.
    conn.exec_driver_sql("CREATE TABLE samples_pre_slots_archive AS SELECT * FROM samples WHERE 0")
    seen = set()
    for sample_id, source, timestamp in conn.exec_driver_sql(
        "SELECT id, source_id, captured_at FROM samples ORDER BY id"
    ).fetchall():
        try:
            slot = minute_slot(timestamp)
        except (TypeError, ValueError, OverflowError, AttributeError):
            slot = None
        if slot is None or (source, slot) in seen:
            conn.exec_driver_sql(
                "INSERT INTO samples_pre_slots_archive SELECT * FROM samples WHERE id=?",
                (sample_id,),
            )
            conn.exec_driver_sql("DELETE FROM samples WHERE id=?", (sample_id,))
        else:
            seen.add((source, slot))
            conn.exec_driver_sql("UPDATE samples SET minute_slot=? WHERE id=?", (slot, sample_id))
    op.create_index(
        "samples_source_minute_unique", "samples", ["source_id", "minute_slot"], unique=True
    )
    op.create_table(
        "sample_claims",
        sa.Column("source_id", sa.Text, primary_key=True),
        sa.Column("minute_slot", sa.Integer, primary_key=True),
    )
    conn.exec_driver_sql("INSERT INTO sample_claims SELECT source_id, minute_slot FROM samples")
    # Fail closed if an obsolete capture process attempts to write the old schema.
    conn.exec_driver_sql("""CREATE TRIGGER samples_require_minute BEFORE INSERT ON samples
        WHEN NEW.minute_slot IS NULL BEGIN
        SELECT RAISE(ABORT, 'Update capture code: minute_slot is required'); END""")


def downgrade():
    raise RuntimeError("Restore a backup to downgrade minute-slot storage")
