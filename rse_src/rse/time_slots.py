"""UTC minute slots shared by capture, migration and search."""

from datetime import datetime, timezone


def capture_time(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Capture timestamp requires a timezone")
    return dt.astimezone(timezone.utc)


def minute_slot(value: str | datetime) -> int:
    dt = capture_time(value) if isinstance(value, str) else value
    if dt.tzinfo is None:
        raise ValueError("Timestamp requires a timezone")
    return int(dt.timestamp() // 60)
