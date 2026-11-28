from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Quantity:
    normalized_label: str
    phrase: str
    min_count: int | None
    max_count: int | None
    representative_count: int | None
    confidence: str
    range_type: str = "unknown"
    mode: str = "range"
    require_presence: bool = False


@dataclass(frozen=True)
class Feature:
    object_hint: str
    quantity: str
    description: str
    weight: float
    explicit: bool
    family: str = "other"
    inferred_quantity_range: dict[str, int | None] | None = None
    source_parts: list[dict[str, str]] | None = None
    quantity_spec: dict | None = None


@dataclass(frozen=True)
class Candidate:
    label_id: int
    label: str
    feature_index: int
    quantity: Quantity
    object_similarity: float
    phrase_similarity: float
    relevance: float
    output_phrase: str
    comparison_group: str = ""
