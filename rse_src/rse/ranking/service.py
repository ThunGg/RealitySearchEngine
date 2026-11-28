from __future__ import annotations

import logging
import math
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from rse.contracts import SimilarityScorer, TemporalPredictor

from .repository import CameraReadRepository

LOG = logging.getLogger("rse.rank")


class RankingService:
    def __init__(
        self,
        repository: CameraReadRepository,
        predictor: TemporalPredictor,
        scorer: SimilarityScorer,
    ):
        self.repository = repository
        self.predictor = predictor
        self.scorer = scorer

    def rank(self, query: str, *, reference_time: datetime | None = None) -> dict[str, Any]:
        """Score selected images individually; average scores within each source."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query must not be empty")
        started = time.perf_counter()
        LOG.info("rank.start query=%r", clean_query)
        LOG.info("temporal.predict.start")
        stage = time.perf_counter()
        warnings = []
        try:
            temporal = self.predictor(clean_query)
            start, end = int(temporal["start"]), int(temporal["end"])
            if not 0 <= start <= end <= 59:
                raise ValueError(f"Invalid temporal range: {start}..{end}")
        except Exception as exc:
            LOG.warning("temporal.predict.fallback query=%r error=%s", clean_query, exc)
            start, end = 0, 29
            temporal = {"start": start, "end": end}
            warnings.append("Time filtering unavailable; showing the last 30 minute slots.")
        LOG.info(
            "temporal.predict.done output=%s elapsed=%.3fs", temporal, time.perf_counter() - stage
        )
        anchor = reference_time or datetime.now(timezone.utc)
        stage = time.perf_counter()
        samples = self.repository.samples_in_scope(start, end, reference_time=anchor)
        LOG.info(
            "samples.loaded range=%d..%d count=%d sources=%d elapsed=%.3fs",
            start,
            end,
            len(samples),
            len({s["source_id"] for s in samples}),
            time.perf_counter() - stage,
        )
        if not samples:
            LOG.warning(
                "samples.empty db=%s range=%d..%d; scorer/Qwen will not run",
                self.repository.samples,
                start,
                end,
            )
        locations_db = self.repository.locations
        locations = self.repository.source_locations()
        LOG.info("locations.loaded count=%d db=%s", len(locations), locations_db)
        interpretation = None
        parsed_query: dict[str, Any] | None = None
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        types: dict[str, str] = {}
        skipped_samples = 0
        for sample in samples:
            stage = time.perf_counter()
            LOG.info(
                "score.start sample=%s source=%s query_mode=%s detections=%s weather=%s",
                sample["sample_id"],
                sample["source_id"],
                "string" if parsed_query is None else "cached_DNew",
                sample["detected_objects"],
                sample["weather_objects"],
            )
            try:
                result = self.scorer(
                    clean_query if parsed_query is None else parsed_query,
                    sample["yolo_objects"],
                )
                if result.get("scene_inference"):
                    interpretation = result["scene_inference"].get("interpretation")
                score = float(result["similarity_score"])
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite similarity score: {score}")
                if parsed_query is None:
                    value = result["DNew"]
                    if not isinstance(value, dict):
                        raise TypeError("Scorer must return a reusable DNew dictionary")
                    parsed_query = value
                    LOG.info("query.parsed DNew=%s", value)
                LOG.info(
                    "score.done sample=%s score=%.6f fallback=%s cache_hit=%s used=%s qwen_objects=%s error=%s elapsed=%.3fs",
                    sample["sample_id"],
                    score,
                    result.get("scene_inference") is not None,
                    result.get("scene_selector_cache_hit"),
                    result.get("scene_selection_used_for_scoring"),
                    result.get("qwen_inferred_objects"),
                    result.get("scene_fallback_error"),
                    time.perf_counter() - stage,
                )
            except Exception:
                LOG.exception(
                    "score.failed sample=%s source=%s elapsed=%.3fs",
                    sample["sample_id"],
                    sample["source_id"],
                    time.perf_counter() - stage,
                )
                skipped_samples += 1
                continue
            source_id = sample["source_id"]
            types[source_id] = sample["source_type"]
            grouped[source_id].append(
                {
                    "sample_id": sample["sample_id"],
                    "captured_at": sample["captured_at"],
                    "age_minute": sample["age_minute"],
                    "similarity_score": score,
                    "image_available": sample["image_available"],
                    "image_data_url": sample["image_data_url"],
                }
            )
        if skipped_samples:
            warnings.append(f"{skipped_samples} image(s) could not be scored and were skipped.")
        if samples and not grouped:
            warnings.append("No images could be scored; please try again later.")
        sources = [
            {
                "source_id": source_id,
                "source_type": types[source_id],
                "location": locations.get(
                    source_id,
                    {
                        "location_name": None,
                        "postal_code": None,
                        "latitude": None,
                        "longitude": None,
                    },
                ),
                "sample_count": len(per_image),
                "observed_slots": sorted(item["age_minute"] for item in per_image),
                "missing_slots": sorted(
                    set(range(start, end + 1)) - {item["age_minute"] for item in per_image}
                ),
                "slot_coverage": len(per_image) / (end - start + 1),
                "mean_score": statistics.fmean((item["similarity_score"] for item in per_image)),
                "images": per_image,
            }
            for source_id, per_image in grouped.items()
        ]
        sources.sort(key=lambda item: (-item["mean_score"], item["source_id"]))
        LOG.info(
            "rank.done sources=%s samples=%d elapsed=%.3fs",
            [(s["source_id"], s["sample_count"], s["mean_score"]) for s in sources],
            len(samples),
            time.perf_counter() - started,
        )
        return {
            "interpretation": interpretation,
            "warnings": warnings,
            "query": clean_query,
            "time_scope": {
                "start": start,
                "end": end,
                "selected_ages": list(range(start, end + 1)),
            },
            "reference_time": anchor.astimezone(timezone.utc).isoformat(),
            "sources": sources,
        }
