from __future__ import annotations

import logging
from contextlib import closing

from sqlalchemy.exc import IntegrityError

from rse.db import DatabaseConnection, connect_database
from rse.security.auth import AuthError

LOG = logging.getLogger("rse.web")


class SourceAdminService:
    def __init__(self, paths, auth, geocoder):
        self.paths, self.auth, self.geocoder = paths, auth, geocoder

    def auth_store(self):
        if not self.paths.admin_key.is_file():
            raise AuthError("Admin not initialized; run python run_web.py init-admin")
        return self.auth

    def location_connection(self) -> DatabaseConnection:
        return connect_database(self.paths.locations, "locations")

    def list_sources(self) -> list[dict]:
        with closing(self.location_connection()) as conn:
            rows = conn.execute(
                "SELECT source_id, source_type, location_name, postal_code,\n            latitude, longitude, admin_override, sealed_location FROM sources ORDER BY source_id"
            ).fetchall()
        store = self.auth_store() if any((row[7] is not None for row in rows)) else None
        items = []
        for row in rows:
            item = dict(
                zip(
                    (
                        "source_id",
                        "source_type",
                        "location_name",
                        "postal_code",
                        "latitude",
                        "longitude",
                        "admin_override",
                    ),
                    row[:7],
                )
            )
            if row[7] is not None:
                item.update(store.open_location(row[0], row[7]))
            items.append(item)
        samples_db = self.paths.samples
        latest: dict[str, tuple[str, int]] = {}
        if samples_db.is_file():
            with closing(connect_database(samples_db, readonly=True)) as conn:
                if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='samples'"
                ).fetchone():
                    from datetime import datetime, timedelta, timezone

                    cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
                    latest = {
                        source_id: (captured_at, recent or 0)
                        for source_id, captured_at, recent in conn.execute(
                            "\n                    SELECT source_id, MAX(captured_at),\n                           SUM(julianday(captured_at) >= julianday(?))\n                    FROM samples GROUP BY source_id",
                            (cutoff,),
                        )
                    }
        for item in items:
            captured_at, recent = latest.get(item["source_id"], (None, 0))
            item["latest_sample_at"] = captured_at
            item["samples_last_hour"] = recent
        return items

    def encrypt_legacy_admin_locations(self) -> int:
        """Move existing admin overrides into encrypted payloads on server startup."""
        store = self.auth_store()
        with closing(self.location_connection()) as conn:
            conn.execute("PRAGMA secure_delete=ON")
            rows = conn.execute(
                "SELECT source_id, location_name, postal_code, latitude, longitude\n            FROM sources WHERE admin_override=1 AND sealed_location IS NULL"
            ).fetchall()
            with conn:
                for source_id, name, postal, lat, lon in rows:
                    sealed = store.seal_location(
                        source_id,
                        {
                            "location_name": name,
                            "postal_code": postal,
                            "latitude": lat,
                            "longitude": lon,
                        },
                    )
                    conn.execute(
                        "UPDATE sources SET location_name=NULL, postal_code=NULL,\n                    latitude=NULL, longitude=NULL, sealed_location=? WHERE source_id=?",
                        (sealed, source_id),
                    )
        return len(rows)

    def save_source(self, data: dict) -> dict:
        from .schemas import source_adapter

        values = source_adapter.validate_python(data)
        source_id, source_type = values.source_id, values.source_type
        name, postal, mode = values.location_name, values.postal_code, values.mode
        youtube_url = values.youtube_url
        lat, lon = values.latitude, values.longitude
        if postal and lat is None:
            coordinates = self.geocoder.postal_coordinates(postal)
            if coordinates:
                lat, lon = coordinates
        elif lat is not None and (not postal):
            postal = self.geocoder.coordinates_postal(lat, lon)
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat()
        location = {
            "location_name": (name or "").strip() or None,
            "postal_code": postal,
            "latitude": lat,
            "longitude": lon,
            "youtube_url": youtube_url or None,
        }
        sealed = self.auth_store().seal_location(source_id, location)
        with closing(self.location_connection()) as conn:
            with conn:
                if mode == "add":
                    try:
                        conn.execute(
                            "INSERT INTO sources (source_id, source_type, location_name,\n                        postal_code, latitude, longitude, updated_at, admin_override, sealed_location)\n                        VALUES (?, ?, NULL, NULL, NULL, NULL, ?, 1, ?)",
                            (source_id, source_type, now, sealed),
                        )
                    except IntegrityError as exc:
                        raise ValueError("source_id already exists") from exc
                else:
                    cur = conn.execute(
                        "UPDATE sources SET source_type=?, location_name=NULL,\n                    postal_code=NULL, latitude=NULL, longitude=NULL, updated_at=?,\n                    admin_override=1, sealed_location=? WHERE source_id=?",
                        (source_type, now, sealed, source_id),
                    )
                    if cur.rowcount != 1:
                        raise ValueError("Source not found")
        return {
            "source_id": source_id,
            "source_type": source_type,
            **location,
            "admin_override": 1,
        }
