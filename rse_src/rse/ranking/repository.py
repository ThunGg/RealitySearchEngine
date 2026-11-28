from __future__ import annotations

import base64
import json
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rse.db import connect_database
from rse.time_slots import minute_slot


def parse_capture_time(value: str) -> datetime:
    """The capture backend writes timezone-aware UTC ISO timestamps."""
    captured = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if captured.tzinfo is None:
        raise ValueError(f"Capture timestamp must contain a timezone: {value}")
    return captured.astimezone(timezone.utc)


class CameraReadRepository:
    def __init__(self, samples: Path, locations: Path, key_file: Path | None = None):
        self.samples, self.locations, self.key_file = samples, locations, key_file

    def samples_in_scope(
        self, start: int, end: int, *, reference_time: datetime
    ) -> list[dict[str, Any]]:
        """UTC minute slots: 0..29 present, 30..59 past, 0..59 both."""
        if not 0 <= start <= end <= 59:
            raise ValueError(f"Invalid temporal scope: start={start}, end={end}")
        if reference_time.tzinfo is None:
            raise ValueError("reference_time must have a timezone")
        reference_time = reference_time.astimezone(timezone.utc)
        database = Path(self.samples).expanduser().resolve()
        if not database.is_file():
            raise FileNotFoundError(f"Capture database not found: {database}")
        current_slot = minute_slot(reference_time)
        newest_possible = min(reference_time.timestamp(), (current_slot - start + 1) * 60)
        oldest_possible = (current_slot - end) * 60
        with closing(connect_database(database, readonly=True)) as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(samples)")}
            required = {
                "id",
                "source_id",
                "source_type",
                "captured_at",
                "detected_objects",
            }
            if not required <= columns:
                raise ValueError(f"Capture DB lacks columns: {sorted(required - columns)}")
            weather_column = "weather_objects" if "weather_objects" in columns else "'{}'"
            image_column = "image_jpeg" if "image_jpeg" in columns else "NULL"
            sql = f"SELECT id, source_id, source_type, captured_at, detected_objects, {weather_column}, {image_column} FROM samples WHERE julianday(captured_at) >= julianday(?) AND julianday(captured_at) <= julianday(?) ORDER BY id ASC"
            lower = datetime.fromtimestamp(oldest_possible, timezone.utc).isoformat()
            upper = datetime.fromtimestamp(newest_possible, timezone.utc).isoformat()
            rows = conn.execute(sql, (lower, upper)).fetchall()
        selected: list[dict[str, Any]] = []
        seen = set()
        for (
            sample_id,
            source_id,
            source_type,
            captured_at,
            objects_json,
            weather_json,
            jpeg,
        ) in rows:
            try:
                captured = parse_capture_time(captured_at)
                age_minute = current_slot - minute_slot(captured)
            except (TypeError, ValueError):
                continue
            if captured > reference_time:
                continue
            if not start <= age_minute <= end:
                continue
            key = (source_id, age_minute)
            if key in seen:
                continue
            seen.add(key)
            objects = json.loads(objects_json)
            weather = json.loads(weather_json)
            selected.append(
                {
                    "sample_id": sample_id,
                    "source_id": source_id,
                    "source_type": source_type,
                    "captured_at": captured_at,
                    "age_minute": age_minute,
                    "image_available": jpeg is not None,
                    "image_data_url": "data:image/jpeg;base64,"
                    + base64.b64encode(jpeg).decode("ascii")
                    if jpeg is not None
                    else None,
                    "detected_objects": objects,
                    "weather_objects": weather,
                    "yolo_objects": {**objects, **weather},
                }
            )
        return selected

    def source_locations(self) -> dict[str, dict[str, Any]]:
        """Read metadata once per ranking call; tolerate older capture databases."""
        database = Path(self.locations).expanduser().resolve()
        if not database.is_file():
            return {}
        with closing(connect_database(database, readonly=True)) as conn:
            table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sources'"
            ).fetchone()
            if not table:
                return {}
            columns = {row[1] for row in conn.execute("PRAGMA table_info(sources)")}
            sealed_column = "sealed_location" if "sealed_location" in columns else "NULL"
            rows = conn.execute(
                f"SELECT source_id, location_name, postal_code,\n                              latitude, longitude, {sealed_column} FROM sources"
            ).fetchall()
        locations = {}
        for source_id, name, postal, latitude, longitude, sealed in rows:
            location = {
                "location_name": name,
                "postal_code": postal,
                "latitude": latitude,
                "longitude": longitude,
            }
            if sealed is not None:
                if self.key_file is None:
                    raise ValueError("Encrypted source locations require location_key_file")
                from cryptography.hazmat.primitives.ciphers.aead import AESGCM

                key = Path(self.key_file).expanduser().read_bytes()
                if len(key) != 32:
                    raise ValueError("Location AES-256 key must be exactly 32 bytes")
                location = json.loads(
                    AESGCM(key).decrypt(sealed[:12], sealed[12:], b"location:" + source_id.encode())
                )
            locations[source_id] = {
                key: location.get(key)
                for key in ("location_name", "postal_code", "latitude", "longitude")
            }
        return locations
