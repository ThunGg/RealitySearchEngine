from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from rse.db import DatabaseConnection, connect_database

from .defaults import camera_descriptions
from .models import Frame

LOG = logging.getLogger("rse.capture")


def locations_db_path(samples_db: str | Path) -> Path:
    return Path(samples_db).expanduser().resolve().with_name("camera_locations.sqlite3")


def valid_postal_code(value: Any) -> str | None:
    code = str(value).strip() if value is not None else ""
    return code if len(code) == 6 and code.isascii() and code.isdigit() else None


def valid_coordinate(value: Any, lower: float, upper: float) -> float | None:
    try:
        coordinate = float(value)
    except (TypeError, ValueError):
        return None
    return coordinate if math.isfinite(coordinate) and lower <= coordinate <= upper else None


def open_locations_database(path: str | Path) -> DatabaseConnection:
    return connect_database(path, "locations")


def source_key(key_path: str | Path, *, create: bool = False) -> bytes:
    """Use the same 32-byte key and AES-GCM envelope as the admin backend."""
    path = Path(key_path).expanduser()
    if create and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "wb") as stream:
                stream.write(os.urandom(32))
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError(f"Source key must contain 32 bytes: {path}")
    return key


def seal_source(source_id: str, data: dict[str, Any], key: bytes) -> bytes:
    nonce = os.urandom(12)
    payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
    return nonce + AESGCM(key).encrypt(nonce, payload, b"location:" + source_id.encode())


def open_source(source_id: str, payload: bytes, key: bytes) -> dict[str, Any]:
    value = json.loads(
        AESGCM(key).decrypt(payload[:12], payload[12:], b"location:" + source_id.encode())
    )
    if not isinstance(value, dict):
        raise ValueError(f"Invalid source metadata for {source_id}")
    return value


def seed_source_registry(
    db_path: str | Path,
    key_path: str | Path,
    youtube_urls: list[str],
    lta_limit: int,
    youtube_places: dict[str, dict[str, Any]],
) -> None:
    """Initialize a missing DB; migrate known legacy YouTube rows without replacing admin edits."""
    with closing(open_locations_database(db_path)) as conn:
        initialized = conn.execute("""SELECT value FROM capture_registry_meta
            WHERE name='initialized'""").fetchone()
        has_rows = conn.execute("SELECT 1 FROM sources LIMIT 1").fetchone() is not None
        seed_defaults = initialized is None and not has_rows
        key_file = Path(key_path).expanduser()
        if (
            not key_file.exists()
            and conn.execute(
                "SELECT 1 FROM sources WHERE sealed_location IS NOT NULL LIMIT 1"
            ).fetchone()
        ):
            raise FileNotFoundError(
                f"Source key is missing; cannot decrypt existing admin sources: {key_file}"
            )
        key = source_key(key_path, create=True)
        with conn:
            if seed_defaults:
                # These are the initial LTA IDs; later admin changes to this DB are authoritative.
                for camera_id, name in list(camera_descriptions().items())[:lta_limit]:
                    conn.execute(
                        """INSERT INTO sources
                        (source_id, source_type, location_name, updated_at)
                        VALUES (?, 'lta', ?, ?)""",
                        (f"lta:{camera_id}", name, utc_now()),
                    )
            for url in dict.fromkeys(youtube_urls):
                source_id = "youtube:" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
                place = youtube_places.get(url, {})
                row = conn.execute(
                    """SELECT admin_override, sealed_location,
                    location_name, postal_code, latitude, longitude
                    FROM sources WHERE source_id=?""",
                    (source_id,),
                ).fetchone()
                if not seed_defaults and row is None:
                    continue
                if row is not None and (row[0] or row[1] is not None):
                    continue  # An admin-owned record is never overwritten by defaults.
                metadata = {
                    "location_name": (row[2] if row and row[2] else place.get("location_name")),
                    "postal_code": (row[3] if row and row[3] else place.get("postal_code")),
                    "latitude": (row[4] if row and row[4] is not None else place.get("latitude")),
                    "longitude": (row[5] if row and row[5] is not None else place.get("longitude")),
                    "youtube_url": url,
                }
                sealed = seal_source(source_id, metadata, key)
                conn.execute(
                    """INSERT INTO sources
                    (source_id, source_type, location_name, postal_code, latitude,
                     longitude, updated_at, admin_override, sealed_location)
                    VALUES (?, 'youtube', NULL, NULL, NULL, NULL, ?, 1, ?)
                    ON CONFLICT(source_id) DO UPDATE SET
                    location_name=NULL, postal_code=NULL, latitude=NULL, longitude=NULL,
                    admin_override=1, sealed_location=excluded.sealed_location,
                    updated_at=excluded.updated_at""",
                    (source_id, utc_now(), sealed),
                )
            conn.execute("""INSERT OR IGNORE INTO capture_registry_meta (name, value)
                VALUES ('initialized', '1')""")


def load_capture_sources(
    db_path: str | Path, key_path: str | Path
) -> tuple[set[str], dict[str, tuple[str, dict[str, Any]]]]:
    """Read a fresh SQLite snapshot, including encrypted admin YouTube URLs."""
    key = source_key(key_path)
    with closing(open_locations_database(db_path)) as conn:
        rows = conn.execute("""SELECT source_id, source_type, sealed_location,
            location_name, postal_code, latitude, longitude FROM sources""").fetchall()
    lta_ids: set[str] = set()
    youtube: dict[str, tuple[str, dict[str, Any]]] = {}
    for source_id, source_type, sealed, name, postal, lat, lon in rows:
        if source_type == "lta":
            lta_ids.add(source_id)
        elif source_type == "youtube":
            metadata = open_source(source_id, sealed, key) if sealed is not None else {}
            url = metadata.get("youtube_url")
            if isinstance(url, str) and url:
                place = {
                    field: metadata.get(field)
                    for field in (
                        "location_name",
                        "postal_code",
                        "latitude",
                        "longitude",
                    )
                }
                youtube[source_id] = (url, place)
            else:
                LOG.warning("YouTube source %s has no saved URL; edit it in admin", source_id)
    return lta_ids, youtube


def store_source_location(conn: DatabaseConnection, frame: Frame) -> None:
    """Keep source metadata independently from the rolling samples database."""
    with conn:
        conn.execute(
            """INSERT INTO sources
            (source_id, source_type, location_name, postal_code, latitude, longitude, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                source_type=excluded.source_type,
                location_name=CASE WHEN excluded.source_type = 'lta'
                    THEN excluded.location_name
                    WHEN excluded.latitude IS NOT sources.latitude
                    OR excluded.longitude IS NOT sources.longitude
                    THEN excluded.location_name
                    ELSE COALESCE(excluded.location_name, sources.location_name) END,
                postal_code=CASE WHEN excluded.source_type = 'lta' THEN NULL
                    WHEN excluded.latitude IS NOT sources.latitude
                    OR excluded.longitude IS NOT sources.longitude
                    THEN excluded.postal_code
                    ELSE COALESCE(excluded.postal_code, sources.postal_code) END,
                latitude=COALESCE(excluded.latitude, sources.latitude),
                longitude=COALESCE(excluded.longitude, sources.longitude),
                updated_at=excluded.updated_at
            WHERE sources.admin_override = 0""",
            (
                frame.source_id,
                frame.source_type,
                frame.location_name,
                valid_postal_code(frame.postal_code) if frame.source_type != "lta" else None,
                frame.latitude,
                frame.longitude,
                utc_now(),
            ),
        )


def set_source_location_override(
    db_path: str | Path,
    source_id: str,
    *,
    location_name: str | None,
    postal_code: str | None,
    latitude: float | None,
    longitude: float | None,
) -> None:
    """Entry point for a future admin client; capture will preserve this edit."""
    if postal_code is not None and valid_postal_code(postal_code) is None:
        raise ValueError("postal_code must contain exactly six digits or be None")
    lat = valid_coordinate(latitude, -90, 90)
    lon = valid_coordinate(longitude, -180, 180)
    if (
        (lat is None) != (lon is None)
        or (latitude is not None and lat is None)
        or (longitude is not None and lon is None)
    ):
        raise ValueError("latitude and longitude must both be valid or both be None")
    with closing(open_locations_database(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """UPDATE sources SET location_name=?, postal_code=?,
                latitude=?, longitude=?, admin_override=1, updated_at=? WHERE source_id=?""",
                (
                    (location_name or "").strip() or None,
                    valid_postal_code(postal_code),
                    lat,
                    lon,
                    utc_now(),
                    source_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown source_id: {source_id}")


def clear_source_location_override(db_path: str | Path, source_id: str) -> None:
    """Allow the next capture update to restore the source's automatic metadata."""
    with closing(open_locations_database(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                "UPDATE sources SET admin_override=0 WHERE source_id=?", (source_id,)
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown source_id: {source_id}")


def print_source_location(row: tuple[Any, ...]) -> None:
    source_id, source_type, name, postal, latitude, longitude, overridden = row
    print(
        "Source location: "
        + json.dumps(
            {
                "source_id": source_id,
                "source_type": source_type,
                "location_name": name,
                "postal_code": postal,
                "latitude": latitude,
                "longitude": longitude,
                "admin_override": bool(overridden),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def load_youtube_locations(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """JSON object indexed by the full stream URL; locations must be supplied."""
    if path is None:
        return {}
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("YouTube locations must be a JSON object keyed by URL")
    parsed = {}
    for url, place in data.items():
        if not isinstance(url, str) or not isinstance(place, dict):
            raise ValueError("Each YouTube location needs a URL and an object")
        postal = place.get("postal_code")
        if postal is not None and valid_postal_code(postal) is None:
            raise ValueError(f"Invalid 6-digit Singapore postal code for {url}")
        latitude = valid_coordinate(place.get("latitude"), -90, 90)
        longitude = valid_coordinate(place.get("longitude"), -180, 180)
        if (latitude is None) != (longitude is None):
            raise ValueError(f"Provide both latitude and longitude for {url}")
        if (
            place.get("latitude") is not None
            and latitude is None
            or place.get("longitude") is not None
            and longitude is None
        ):
            raise ValueError(f"Invalid coordinates for {url}")
        parsed[url] = {
            "location_name": str(place["location_name"]).strip()
            if place.get("location_name")
            else None,
            "postal_code": valid_postal_code(postal),
            "latitude": latitude,
            "longitude": longitude,
        }
    return parsed


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def open_database(path: str | Path) -> DatabaseConnection:
    return connect_database(path, "samples")


def store_sample(
    conn: DatabaseConnection,
    frame: Frame,
    detected_objects: dict[str, int],
    detections: list[dict[str, Any]],
    thumbnail: bytes | None,
    retention: int = 60,
    weather_objects: dict[str, str] | None = None,
    *,
    claim_token: str | None = None,
) -> bool:
    """Store the captured JPEG with its YOLO result and trim old samples."""
    if retention < 1:
        raise ValueError("retention must be >= 1")
    from sqlalchemy import delete, select
    from sqlalchemy.dialects.sqlite import insert

    from rse.db.schema import samples
    from rse.time_slots import minute_slot

    slot = minute_slot(frame.captured_at)
    with conn:
        # This write obtains SQLite's writer lock BEFORE checking ownership;
        # no read-to-write transaction upgrade or check/commit race.
        if claim_token is not None:
            from datetime import datetime, timezone

            current = minute_slot(datetime.now(timezone.utc))
            owned = conn.execute(
                "UPDATE sample_claims SET completed=1 WHERE source_id=? AND minute_slot=? "
                "AND owner_token=? AND completed=0 AND minute_slot BETWEEN ? AND ?",
                (frame.source_id, slot, claim_token, current - 59, current),
            )
            if owned.rowcount != 1:
                return False
        else:
            # Legacy/import writes may fill an unreserved slot, never bypass
            # an active reservation or refill a retained completion tombstone.
            reserved = conn.execute(
                "INSERT OR IGNORE INTO sample_claims "
                "(source_id,minute_slot,owner_token,completed) VALUES (?,?,NULL,1)",
                (frame.source_id, slot),
            )
            if reserved.rowcount != 1:
                return False
        inserted = conn.execute(
            insert(samples)
            .values(
                source_id=frame.source_id,
                source_type=frame.source_type,
                captured_at=frame.captured_at,
                minute_slot=slot,
                detected_objects=json.dumps(detected_objects, ensure_ascii=False),
                weather_objects=json.dumps(weather_objects or {}, ensure_ascii=False),
                detections=json.dumps(detections, ensure_ascii=False),
                image_jpeg=frame.jpeg,
                thumbnail_jpeg=thumbnail,
            )
            .on_conflict_do_nothing(index_elements=["source_id", "minute_slot"])
        )
        conn.execute(
            "DELETE FROM samples WHERE source_id=? AND minute_slot < (SELECT MAX(minute_slot)-59 FROM samples WHERE source_id=?)",
            (frame.source_id, frame.source_id),
        )
        expired = (
            select(samples.c.id)
            .where(samples.c.source_id == frame.source_id)
            .order_by(samples.c.minute_slot.desc(), samples.c.id.desc())
            .offset(retention)
        )
        conn.execute(delete(samples).where(samples.c.id.in_(expired)))
        return inserted.rowcount == 1


def load_recent_features(
    db_path: str | Path,
    source_id: str | None = None,
    limit: int | None = None,
    *,
    include_images: bool = True,
) -> list[dict[str, Any]]:
    """Return each YOLO feature dictionary with its captured JPEG bytes."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0 or None")
    with closing(connect_database(db_path, readonly=True)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(samples)")}
        image_column = "image_jpeg" if include_images and "image_jpeg" in columns else "NULL"
        sql = (
            "SELECT id, source_id, source_type, captured_at, detected_objects, "
            f"weather_objects, {image_column} FROM samples"
        )
        params: list[Any] = []
        if source_id is not None:
            sql += " WHERE source_id = ?"
            params.append(source_id)
        sql += " ORDER BY id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = conn.execute(sql, params).fetchall()
    features = []
    for (
        sample_id,
        source,
        source_type,
        timestamp,
        objects_json,
        weather_json,
        jpeg,
    ) in rows:
        detected_objects = json.loads(objects_json)
        weather_objects = json.loads(weather_json)
        features.append(
            {
                "sample_id": sample_id,
                "path": f"camera://{source}/{sample_id}",
                "source_id": source,
                "source_type": source_type,
                "captured_at": timestamp,
                "detected_objects": detected_objects,
                "weather_objects": weather_objects,
                "yolo_objects": {**detected_objects, **weather_objects},
                "image_jpeg": jpeg if include_images else None,
            }
        )
    return features


def get_image(db_path: str | Path, sample_id: int) -> bytes | None:
    """Read the full image stored with a sample; old samples can return None."""
    with closing(connect_database(db_path, readonly=True)) as conn:
        if "image_jpeg" not in {row[1] for row in conn.execute("PRAGMA table_info(samples)")}:
            return None
        row = conn.execute("SELECT image_jpeg FROM samples WHERE id=?", (sample_id,)).fetchone()
    return row[0] if row else None


def get_thumbnail(db_path: str | Path, sample_id: int) -> bytes | None:
    """Return the optional JPEG preview of one sample, or None."""
    with closing(connect_database(db_path, readonly=True)) as conn:
        row = conn.execute("SELECT thumbnail_jpeg FROM samples WHERE id=?", (sample_id,)).fetchone()
    return row[0] if row else None


def get_detections(db_path: str | Path, sample_id: int) -> list[dict[str, Any]] | None:
    """Return YOLO boxes, labels and confidences; None if sample is absent."""
    with closing(connect_database(db_path, readonly=True)) as conn:
        row = conn.execute("SELECT detections FROM samples WHERE id=?", (sample_id,)).fetchone()
    return json.loads(row[0]) if row else None


def reconcile_initial_lta_sources(
    db_path: str | Path, cameras: list[dict[str, Any]], limit: int
) -> set[str] | None:
    """Replace the provisional hardcoded IDs with the API's original first N IDs once.

    Earlier capture versions selected cameras[:limit]. Only untouched automatic
    rows may be replaced; an admin's source selection remains authoritative.
    """
    selected = [cam for cam in cameras[:limit] if cam.get("camera_id") is not None]
    if not selected:
        return None  # Retry after the API provides a usable list.
    api_ids = {f"lta:{cam['camera_id']}" for cam in selected}
    provisional = {f"lta:{camera_id}" for camera_id in list(camera_descriptions())[:limit]}
    with closing(open_locations_database(db_path)) as conn:
        with conn:
            if conn.execute("""SELECT 1 FROM capture_registry_meta
                    WHERE name='lta_api_synced'""").fetchone():
                return None
            rows = conn.execute("""SELECT source_id, admin_override FROM sources
                WHERE source_type='lta'""").fetchall()
            existing = {source_id for source_id, _ in rows}
            automatic = {source_id for source_id, overridden in rows if not overridden}
            admin_selected = any(overridden for _, overridden in rows)
            # Empty legacy DBs and the incorrect first-N description seed are
            # safe to repair. Preserve admin rows even when they coexist with
            # automatically seeded rows. Also repair stale automatic IDs.
            replace = (
                not existing
                or bool(automatic)
                and automatic <= provisional
                or not admin_selected
                and not existing.intersection({f"lta:{cam['camera_id']}" for cam in cameras})
            )
            if replace:
                conn.execute("DELETE FROM sources WHERE source_type='lta' AND admin_override=0")
                for cam in selected:
                    camera_id = str(cam["camera_id"])
                    conn.execute(
                        """INSERT OR IGNORE INTO sources
                        (source_id, source_type, location_name, updated_at)
                        VALUES (?, 'lta', ?, ?)""",
                        (
                            f"lta:{camera_id}",
                            camera_descriptions().get(camera_id),
                            utc_now(),
                        ),
                    )
                LOG.info("Synced initial LTA selection with API: %s", sorted(api_ids))
            conn.execute("""INSERT OR IGNORE INTO capture_registry_meta (name, value)
                VALUES ('lta_api_synced', '1')""")
            if replace:
                return {
                    row[0]
                    for row in conn.execute("SELECT source_id FROM sources WHERE source_type='lta'")
                }
    return None
