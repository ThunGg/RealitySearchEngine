"""Canonical schema; encrypted blobs and timestamps retain their legacy formats."""

from sqlalchemy import (
    CheckConstraint,
    Column,
    Float,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Table,
    Text,
)

metadata = MetaData()
sources = Table(
    "sources",
    metadata,
    Column("source_id", Text, primary_key=True),
    Column("source_type", Text, nullable=False),
    Column("location_name", Text),
    Column("postal_code", Text),
    Column("latitude", Float),
    Column("longitude", Float),
    Column("updated_at", Text, nullable=False),
    Column("admin_override", Integer, nullable=False, server_default="0"),
    Column("sealed_location", LargeBinary),
    CheckConstraint("admin_override IN (0,1)"),
    CheckConstraint(
        "postal_code IS NULL OR (length(postal_code)=6 AND postal_code NOT GLOB '*[^0-9]*')"
    ),
)
registry = Table(
    "capture_registry_meta",
    metadata,
    Column("name", Text, primary_key=True),
    Column("value", Text, nullable=False),
)
samples = Table(
    "samples",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("source_id", Text, nullable=False),
    Column("source_type", Text, nullable=False),
    Column("captured_at", Text, nullable=False),
    Column("minute_slot", Integer, nullable=False),
    Column("detected_objects", Text, nullable=False),
    Column("weather_objects", Text, nullable=False, server_default="{}"),
    Column("detections", Text, nullable=False),
    Column("image_jpeg", LargeBinary),
    Column("thumbnail_jpeg", LargeBinary),
)
Index("samples_source_latest", samples.c.source_id, samples.c.id.desc())
Index("samples_source_minute_unique", samples.c.source_id, samples.c.minute_slot, unique=True)
sample_claims = Table(
    "sample_claims",
    metadata,
    Column("source_id", Text, primary_key=True),
    Column("minute_slot", Integer, primary_key=True),
    Column("owner_token", Text),
    Column("completed", Integer, nullable=False, server_default="1"),
)
users = Table(
    "users",
    metadata,
    Column("username_index", LargeBinary, primary_key=True),
    Column("sealed_record", LargeBinary, nullable=False),
)
sessions = Table(
    "sessions",
    metadata,
    Column("token_index", LargeBinary, primary_key=True),
    Column("sealed_record", LargeBinary, nullable=False),
    Column("expires_at", Integer, nullable=False),
)
TABLES = {
    "samples": [samples, sample_claims],
    "locations": [sources, registry],
    "admins": [users, sessions],
}
