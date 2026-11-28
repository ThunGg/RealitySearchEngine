from __future__ import annotations

import logging
import math
import queue
import threading
from pathlib import Path

from .control import ConsolePauseKey, PauseController, defer_capture_interrupt
from .defaults import DEFAULT_YOUTUBE_URLS, SOURCE_REFRESH_SECONDS
from .inference import YoloWeatherDetector
from .models import Frame
from .registry import SourceMonitor
from .repository import SampleRepository, SourceRegistry
from .sources import LocationWriter, LtaCaptureSource, YoutubeCaptureSource
from .storage import (
    load_capture_sources,
    load_youtube_locations,
    locations_db_path,
    seed_source_registry,
)

LOG = logging.getLogger("rse.capture")


class CaptureApplication:
    def __init__(self, options, detector=None, controller=None, refresh_interval=15.0):
        self._fast_capture_done = set()
        self.options = options
        self.detector = detector
        self.controller = controller or PauseController()
        self.samples = SampleRepository(Path(options.db))
        self.lta = LtaCaptureSource(self.controller)
        self.youtube = YoutubeCaptureSource(self.controller)
        self.location_writer = LocationWriter(self.controller)
        self.registry = SourceRegistry(
            Path(options.locations_db or locations_db_path(options.db)), Path(options.source_key)
        )
        self.monitor = SourceMonitor(self.controller, self.youtube, self.registry, refresh_interval)

    def process_frame(self, conn, frame, detector, still_active=lambda: True):
        # A changed YouTube URL is a new capture identity, even with the same ID.
        identity = (frame.source_id, frame.capture_url)
        if getattr(self.options, "fast_capture", False) and identity not in self._fast_capture_done:
            filled = self.samples.fast_fill(conn, frame, detector, still_active)
            LOG.info("Fast capture: %s filled %d minute slots", frame.source_id, filled)
            if still_active() and self.samples.has_full_window(conn, frame.source_id):
                self._fast_capture_done.add(identity)
                LOG.info("Fast capture complete: %s; resuming normal capture", frame.source_id)
            return filled > 0
        stored = self.samples.process(conn, frame, detector, self.options.retention, still_active)
        if stored:
            LOG.info("Stored first minute sample: %s %s", frame.source_id, frame.captured_at)
        return stored

    def run(self) -> None:
        stop = threading.Event()
        with defer_capture_interrupt(stop):
            self._run(stop)

    def _run(self, stop) -> None:
        args = self.options
        fast_capture = getattr(args, "fast_capture", False)
        if fast_capture:
            LOG.info(
                "Fast capture enabled once per source; normal capture resumes after 60 slots are filled"
            )
        if not math.isfinite(args.weather_threshold) or not 0 <= args.weather_threshold <= 1:
            raise ValueError("weather-threshold must be finite and in [0, 1]")
        if args.interval < 1 or args.retention < 1 or args.youtube_timeout <= 0:
            raise ValueError("interval >= 1, retention >= 1, youtube-timeout > 0 required")
        if args.lta_limit < 0 or args.queue_size < 1:
            raise ValueError("lta-limit >= 0 and queue-size >= 1 required")
        if not args.no_lta and args.lta_limit == 0 and args.no_youtube:
            raise ValueError("No cameras enabled")
        if args.youtube_cookies:
            cookies_path = Path(args.youtube_cookies).expanduser().resolve()
            if not cookies_path.is_file():
                raise FileNotFoundError(f"YouTube cookies file not found: {cookies_path}")
            args.youtube_cookies = str(cookies_path)

        locations_db = args.locations_db or locations_db_path(args.db)
        LOG.info(
            "Capture samples DB: %s; source registry DB: %s",
            Path(args.db).expanduser().resolve(),
            Path(locations_db).expanduser().resolve(),
        )
        youtube_places = load_youtube_locations(args.youtube_locations)
        seed_source_registry(
            locations_db,
            args.source_key,
            args.youtube or DEFAULT_YOUTUBE_URLS,
            args.lta_limit,
            youtube_places,
        )
        initial_lta, initial_youtube = load_capture_sources(locations_db, args.source_key)
        LOG.info(
            "Loaded source registry: %d LTA, %d YouTube (refresh every %.0fs)",
            len(initial_lta),
            len(initial_youtube),
            SOURCE_REFRESH_SECONDS,
        )
        detector = self.detector or YoloWeatherDetector.load(args)
        conn = self.samples.connect()
        frames: queue.Queue[Frame] = queue.Queue(maxsize=args.queue_size)
        locations: queue.Queue[Frame] = queue.Queue(maxsize=max(32, args.queue_size * 4))
        active = self.monitor.active
        running = self.monitor.running
        workers: list[threading.Thread] = [
            threading.Thread(
                target=self.location_writer.run,
                args=(locations, stop, locations_db),
                daemon=True,
                name="source-locations",
            )
        ]
        if not args.no_lta and args.lta_limit:
            workers.append(
                threading.Thread(
                    target=self.lta.run,
                    args=(
                        frames,
                        locations,
                        stop,
                        args.lta_limit,
                        args.interval,
                        active,
                        locations_db,
                    ),
                    daemon=True,
                    name="lta-capture",
                )
            )
        if len(workers) == 1 and args.no_youtube:
            raise ValueError("No cameras enabled")
        refresh_worker = threading.Thread(
            target=self.monitor.run,
            args=(locations_db, args.source_key, args, frames, locations, stop),
            daemon=True,
            name="source-refresh",
        )
        console = ConsolePauseKey(self.controller)
        try:
            console.start()
            for worker in workers:
                worker.start()
            with self.controller.unit(stop) as admitted:
                if admitted:
                    self.monitor.refresh(locations_db, args.source_key, args, frames, locations)
            refresh_worker.start()
            LOG.info(
                "Recording sources to %s (max %s samples per camera)",
                args.db,
                args.retention,
            )
            while True:
                with self.controller.unit(stop) as admitted:
                    if not admitted:
                        break
                    try:
                        frame = frames.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    snapshot = active["snapshot"]
                    if frame.source_id not in snapshot["source_ids"] or (
                        frame.source_type == "youtube"
                        and snapshot["youtube_urls"].get(frame.source_id) != frame.capture_url
                    ):
                        continue
                    try:

                        def still_active():
                            current = active["snapshot"]
                            return frame.source_id in current["source_ids"] and (
                                frame.source_type != "youtube"
                                or current["youtube_urls"].get(frame.source_id) == frame.capture_url
                            )

                        self.process_frame(conn, frame, detector, still_active)
                    except Exception:
                        LOG.exception("Inference/store failed for %s", frame.source_id)
        except KeyboardInterrupt:
            LOG.info("Stopping capture")
        finally:
            stop.set()
            self.controller.close()
            console.close()
            if refresh_worker.is_alive():
                refresh_worker.join(timeout=6)
            for _, _, source_stop, _ in list(running.values()):
                source_stop.set()
            for worker in [
                *workers,
                refresh_worker,
                *(entry[3] for entry in list(running.values())),
            ]:
                if worker.is_alive():
                    worker.join(timeout=0.2)
            conn.close()
