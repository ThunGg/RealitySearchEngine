from __future__ import annotations

import hashlib
import logging
import queue
import random
import selectors
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rse.time_slots import capture_time

from .defaults import MAX_IMAGE_BYTES, camera_descriptions
from .models import Frame
from .storage import (
    open_locations_database,
    print_source_location,
    reconcile_initial_lta_sources,
    store_source_location,
    utc_now,
    valid_coordinate,
)
from .transport import (
    LtaHttpClient,
    _read_youtube_bytes,
    enqueue,
)

LOG = logging.getLogger("rse.capture")


class LtaCaptureSource:
    def __init__(self, controller):
        self.controller = controller
        self.http = LtaHttpClient()

    def run(
        self,
        frames: queue.Queue[Frame],
        locations: queue.Queue[Frame],
        stop: threading.Event,
        limit: int,
        interval: float,
        active: dict[str, Any],
        locations_db: str | Path,
    ) -> None:
        """Skip ineligible cameras; fetch eligible images without blocking the scan."""
        last_timestamp: dict[str, str] = {}
        last_started: dict[str, float] = {}
        in_flight: dict[str, tuple[Future[bytes], str | None, float | None, float | None]] = {}
        cameras: list[dict[str, Any]] = []
        metadata_future: Future[list[dict[str, Any]]] | None = None
        next_metadata_at = 0.0
        executor = ThreadPoolExecutor(max_workers=limit + 1, thread_name_prefix="lta")
        try:
            while not stop.is_set():
                with self.controller.unit(stop) as admitted:
                    if not admitted:
                        break
                    if metadata_future is not None and metadata_future.done():
                        try:
                            cameras = metadata_future.result()
                            updated_ids = reconcile_initial_lta_sources(
                                locations_db, cameras, limit
                            )
                            if updated_ids is not None:
                                snapshot = active["snapshot"]
                                active["snapshot"] = {
                                    **snapshot,
                                    "lta_ids": updated_ids,
                                    "source_ids": updated_ids | snapshot["youtube_urls"].keys(),
                                }
                        except Exception as exc:
                            LOG.warning("LTA metadata: %s", exc)
                        metadata_future = None
                    for source_id, (future, timestamp, latitude, longitude) in list(
                        in_flight.items()
                    ):
                        if not future.done():
                            continue
                        del in_flight[source_id]
                        if source_id not in active["snapshot"]["lta_ids"]:
                            continue
                        try:
                            jpeg = future.result()
                            accepted = enqueue(
                                frames,
                                Frame(
                                    source_id,
                                    "lta",
                                    timestamp,
                                    jpeg,
                                    latitude,
                                    longitude,
                                    camera_descriptions().get(source_id.removeprefix("lta:")),
                                ),
                            )
                            if accepted and timestamp:
                                last_timestamp[source_id] = timestamp
                        except Exception as exc:
                            LOG.warning("LTA camera %s: %s", source_id, exc)
                    now = time.monotonic()
                    if metadata_future is None and now >= next_metadata_at:
                        metadata_future = executor.submit(
                            self.controller.call, self.http.fetch_cameras
                        )
                        next_metadata_at = now + min(interval, 30.0)
                    for cam in cameras:
                        source_id = f"lta:{cam['camera_id']}"
                        if source_id not in active["snapshot"]["lta_ids"]:
                            continue
                        location = cam.get("location") or {}
                        latitude = valid_coordinate(location.get("latitude"), -90, 90)
                        longitude = valid_coordinate(location.get("longitude"), -180, 180)
                        try:
                            timestamp = capture_time(cam["timestamp"]).isoformat()
                        except (KeyError, TypeError, ValueError, AttributeError):
                            LOG.warning(
                                "LTA camera %s: missing/invalid image timestamp; skipped", source_id
                            )
                            continue
                        if source_id in in_flight:
                            continue
                        if now - last_started.get(source_id, float("-inf")) < interval:
                            continue
                        if timestamp and last_timestamp.get(source_id) == timestamp:
                            continue
                        in_flight[source_id] = (
                            executor.submit(
                                self.controller.call, self.http.download_image, cam["image"]
                            ),
                            timestamp,
                            latitude,
                            longitude,
                        )
                        enqueue(
                            locations,
                            Frame(
                                source_id,
                                "lta",
                                utc_now(),
                                b"",
                                latitude,
                                longitude,
                                camera_descriptions().get(str(cam["camera_id"])),
                            ),
                        )
                        last_started[source_id] = now
                    stop.wait(0.05)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            self.http.close()


class YoutubeCaptureSource:
    def __init__(self, controller):
        self.controller = controller

    def run(
        self,
        frames: queue.Queue[Frame],
        locations: queue.Queue[Frame],
        stop: threading.Event,
        url: str,
        interval: float,
        timeout: float,
        place: dict[str, Any],
        cookies_file: str | None,
        source_id: str | None = None,
    ) -> None:
        source_id = source_id or "youtube:" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        with self.controller.unit(stop) as admitted:
            if not admitted:
                return
            enqueue(
                locations,
                Frame(
                    source_id,
                    "youtube",
                    utc_now(),
                    b"",
                    place.get("latitude"),
                    place.get("longitude"),
                    place.get("location_name"),
                    place.get("postal_code"),
                ),
            )
        failures = 0
        if stop.wait(random.uniform(0.0, min(5.0, interval))):
            return
        while not stop.is_set():
            with self.controller.unit(stop) as admitted:
                if not admitted:
                    break
            process = None
            auth_error = False
            try:
                with self.controller.unit(stop) as admitted:
                    if not admitted:
                        break
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).resolve().parents[2] / "run_capture.py"),
                            "_grab",
                            url,
                            str(interval),
                            cookies_file or "",
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    self.controller.register_child(process)
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while not stop.is_set():
                        with self.controller.unit(stop, child=process) as admitted:
                            if not admitted:
                                break
                            size = struct.unpack(
                                "!I",
                                _read_youtube_bytes(process, selector, 4, stop, timeout),
                            )[0]
                            if size == 0:
                                self.controller.acknowledged(process)
                                continue
                            if size < 1 or size > MAX_IMAGE_BYTES:
                                raise ValueError(f"Invalid YouTube JPEG length: {size}")
                            jpeg = _read_youtube_bytes(process, selector, size, stop, timeout)
                            enqueue(
                                frames,
                                Frame(
                                    source_id,
                                    "youtube",
                                    utc_now(),
                                    jpeg,
                                    capture_url=url,
                                ),
                            )
                            failures = 0
            except (EOFError, TimeoutError, ValueError, OSError) as exc:
                if not stop.is_set():
                    LOG.warning("YouTube %s: %s", source_id, exc)
            except Exception as exc:
                if not stop.is_set():
                    LOG.warning("YouTube %s: %s", source_id, exc)
            finally:
                if process is not None:
                    if process.poll() is None:
                        process.terminate()
                    try:
                        _, errors = process.communicate(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        _, errors = process.communicate()
                    self.controller.unregister_child(process)
                    if errors and (not stop.is_set()):
                        message = errors.decode("utf-8", "replace")
                        auth_error = "LOGIN_REQUIRED" in message or "Sign in to confirm" in message
                        LOG.warning("YouTube %s: %s", source_id, message[-500:])
            if not stop.is_set():
                failures += 1
                delay = min(300.0, 10.0 * 2 ** min(failures - 1, 5))
                if auth_error:
                    delay = max(900.0, delay)
                LOG.info("YouTube %s: retry in %.0fs", source_id, delay)
                stop.wait(delay + random.uniform(0.0, min(5.0, delay * 0.1)))


class LocationWriter:
    def __init__(self, controller):
        self.controller = controller

    def run(self, frames: queue.Queue[Frame], stop: threading.Event, db_path: str | Path) -> None:
        """Store LTA metadata or user-supplied YouTube metadata without lookups."""
        conn = open_locations_database(db_path)
        displayed: set[str] = set()
        try:
            for row in conn.execute(
                "SELECT source_id, source_type, location_name,\n                postal_code, latitude, longitude, admin_override\n                FROM sources ORDER BY source_id"
            ):
                print_source_location(row)
                displayed.add(row[0])
            if not displayed:
                print(
                    f"No saved source locations yet in {db_path}; new sources will print on discovery.",
                    flush=True,
                )
            while not stop.is_set() or not frames.empty():
                with self.controller.unit(stop) as admitted:
                    if not admitted:
                        break
                    try:
                        frame = frames.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    try:
                        store_source_location(conn, frame)
                        if frame.source_id not in displayed:
                            row = conn.execute(
                                "SELECT source_id, source_type, location_name,\n                            postal_code, latitude, longitude, admin_override\n                            FROM sources WHERE source_id=?",
                                (frame.source_id,),
                            ).fetchone()
                            print_source_location(row)
                            displayed.add(frame.source_id)
                    except Exception:
                        LOG.exception("Location write failed for %s", frame.source_id)
        finally:
            conn.close()
