"""Adopt legacy tables in place; add only previously supported optional columns.

No encrypted records, sample IDs, credentials, or keys are rewritten.
"""

import sqlalchemy as sa
from alembic import context, op

revision = "0001_adopt_legacy"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    connection = op.get_bind()
    kind = context.config.attributes["database_kind"]
    # Freeze v1 DDL here; do not import future application metadata into old revisions.
    definitions = {
        "samples": [
            (
                "samples",
                [
                    sa.Column("id", sa.Integer, primary_key=True),
                    sa.Column("source_id", sa.Text, nullable=False),
                    sa.Column("source_type", sa.Text, nullable=False),
                    sa.Column("captured_at", sa.Text, nullable=False),
                    sa.Column("detected_objects", sa.Text, nullable=False),
                    sa.Column("weather_objects", sa.Text, nullable=False, server_default="{}"),
                    sa.Column("detections", sa.Text, nullable=False),
                    sa.Column("image_jpeg", sa.LargeBinary),
                    sa.Column("thumbnail_jpeg", sa.LargeBinary),
                ],
            )
        ],
        "locations": [
            (
                "sources",
                [
                    sa.Column("source_id", sa.Text, primary_key=True),
                    sa.Column("source_type", sa.Text, nullable=False),
                    sa.Column("location_name", sa.Text),
                    sa.Column("postal_code", sa.Text),
                    sa.Column("latitude", sa.Float),
                    sa.Column("longitude", sa.Float),
                    sa.Column("updated_at", sa.Text, nullable=False),
                    sa.Column("admin_override", sa.Integer, nullable=False, server_default="0"),
                    sa.Column("sealed_location", sa.LargeBinary),
                    sa.CheckConstraint("admin_override IN (0,1)"),
                    sa.CheckConstraint(
                        "postal_code IS NULL OR (length(postal_code)=6 AND postal_code NOT GLOB '*[^0-9]*')"
                    ),
                ],
            ),
            (
                "capture_registry_meta",
                [
                    sa.Column("name", sa.Text, primary_key=True),
                    sa.Column("value", sa.Text, nullable=False),
                ],
            ),
        ],
        "admins": [
            (
                "users",
                [
                    sa.Column("username_index", sa.LargeBinary, primary_key=True),
                    sa.Column("sealed_record", sa.LargeBinary, nullable=False),
                ],
            ),
            (
                "sessions",
                [
                    sa.Column("token_index", sa.LargeBinary, primary_key=True),
                    sa.Column("sealed_record", sa.LargeBinary, nullable=False),
                    sa.Column("expires_at", sa.Integer, nullable=False),
                ],
            ),
        ],
    }
    optional = {
        "samples": {"weather_objects", "image_jpeg", "thumbnail_jpeg"},
        "sources": {"admin_override", "sealed_location"},
    }
    for name, definitions_for_table in definitions[kind]:
        if not sa.inspect(connection).has_table(name):
            op.create_table(name, *definitions_for_table)
        else:
            existing = {col["name"] for col in sa.inspect(connection).get_columns(name)}
            for column in definitions_for_table:
                if not isinstance(column, sa.Column) or column.name in existing:
                    continue
                if column.name not in optional.get(name, set()):
                    raise RuntimeError(f"Unsupported legacy schema: {name} lacks {column.name}")
                op.add_column(name, column)
    if kind == "samples":
        indices = {index["name"] for index in sa.inspect(connection).get_indexes("samples")}
        if "samples_source_latest" not in indices:
            op.create_index("samples_source_latest", "samples", ["source_id", sa.text("id DESC")])


def downgrade():
    raise RuntimeError("Automatic destructive downgrade disabled; restore the pre-migration backup")
