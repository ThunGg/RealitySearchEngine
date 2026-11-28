"""Small structural interfaces: services depend on behavior, not model libraries."""

from __future__ import annotations

from typing import Any, Protocol


class TemporalPredictor(Protocol):
    def __call__(self, query: str) -> dict[str, Any]: ...


class SimilarityScorer(Protocol):
    def __call__(self, query: str | dict, objects: dict) -> dict[str, Any]: ...


class FrameDetector(Protocol):
    def detect(self, frame: Any) -> tuple[dict, list[dict], dict, bytes | None]: ...
