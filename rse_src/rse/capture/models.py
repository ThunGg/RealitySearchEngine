from dataclasses import dataclass


@dataclass(slots=True)
class Frame:
    source_id: str
    source_type: str
    captured_at: str
    jpeg: bytes
    latitude: float | None = None
    longitude: float | None = None
    location_name: str | None = None
    postal_code: str | None = None
    capture_url: str | None = None
