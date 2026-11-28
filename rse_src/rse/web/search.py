from __future__ import annotations

import logging
import threading
import time

from rse.time_slots import capture_time

LOG = logging.getLogger("rse.web")


class SearchService:
    def __init__(self, ranking, enricher, paths, limit=30, lock=None):
        self.ranking, self.enricher, self.paths, self.limit = (
            ranking,
            enricher,
            paths,
            limit,
        )
        self.lock = lock or threading.RLock()

    def search(self, query: str) -> dict:
        started = time.perf_counter()
        LOG.info("search.start query=%r", query)
        with self.lock:
            service = self.ranking
            LOG.info("search.rank.start")
            stage = time.perf_counter()
            result = service.rank(query)
            LOG.info(
                "search.rank.done sources=%d elapsed=%.3fs",
                len(result.get("sources", [])),
                time.perf_counter() - stage,
            )
        stage = time.perf_counter()
        self.enricher.fill(result)
        LOG.info("search.locations.done elapsed=%.3fs", time.perf_counter() - stage)
        for source in result.get("sources", []):
            # Sort before limiting: retain the newest images even when capped.
            images = sorted(
                source.get("images", []),
                key=lambda image: capture_time(image["captured_at"]),
                reverse=True,
            )
            source["images"] = images[: self.limit]
        LOG.info(
            "search.done sources=%d elapsed=%.3fs",
            len(result.get("sources", [])),
            time.perf_counter() - started,
        )
        return result
