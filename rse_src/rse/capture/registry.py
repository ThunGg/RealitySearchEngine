from __future__ import annotations

import argparse
import logging
import queue
import threading
from pathlib import Path

from .defaults import DEFAULT_YOUTUBE_URLS
from .models import Frame
from .storage import load_youtube_locations, seed_source_registry

LOG = logging.getLogger("rse.capture")


class SourceMonitor:
    def __init__(self, controller, youtube, registry, interval=15.0):
        self.controller, self.youtube, self.interval = controller, youtube, interval
        self.registry = registry
        self.active = {"snapshot": {"lta_ids": set(), "youtube_urls": {}, "source_ids": set()}}
        self.running = {}

    def refresh(
        self,
        db_path: str | Path,
        key_path: str | Path,
        args: argparse.Namespace,
        frames: queue.Queue[Frame],
        locations: queue.Queue[Frame],
    ) -> None:
        """Apply one committed source snapshot; restart streams whose URL or place changed."""
        if not Path(db_path).expanduser().exists():
            seed_source_registry(
                db_path,
                key_path,
                args.youtube or DEFAULT_YOUTUBE_URLS,
                args.lta_limit,
                load_youtube_locations(args.youtube_locations),
            )
        lta_ids, youtube = self.registry.snapshot()
        if args.no_lta:
            lta_ids.clear()
        if args.no_youtube:
            youtube.clear()
        for source_id, (url, place, source_stop, worker) in list(self.running.items()):
            if (
                source_id not in youtube
                or youtube[source_id] != (url, place)
                or (not worker.is_alive())
            ):
                source_stop.set()
                del self.running[source_id]
                LOG.info("Stopped YouTube source %s", source_id)
        self.active["snapshot"] = {
            "lta_ids": lta_ids,
            "youtube_urls": {source_id: url for source_id, (url, _) in youtube.items()},
            "source_ids": lta_ids | youtube.keys(),
        }
        for source_id, (url, place) in youtube.items():
            if source_id in self.running:
                continue
            source_stop = threading.Event()
            worker = threading.Thread(
                target=self.youtube.run,
                args=(
                    frames,
                    locations,
                    source_stop,
                    url,
                    args.interval,
                    args.youtube_timeout,
                    place,
                    args.youtube_cookies,
                    source_id,
                ),
                daemon=True,
                name=f"youtube-{source_id}",
            )
            self.running[source_id] = (url, place, source_stop, worker)
            worker.start()
            LOG.info("Started YouTube source %s", source_id)

    def run(
        self,
        db_path: str | Path,
        key_path: str | Path,
        args: argparse.Namespace,
        frames: queue.Queue[Frame],
        locations: queue.Queue[Frame],
        stop: threading.Event,
    ) -> None:
        while not stop.wait(self.interval):
            with self.controller.unit(stop) as admitted:
                if not admitted:
                    break
                try:
                    self.refresh(db_path, key_path, args, frames, locations)
                except Exception:
                    LOG.exception("Source refresh failed; retaining previous source list")
