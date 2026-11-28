from __future__ import annotations

import argparse
import logging

from rse.config import AppConfig
from rse.logging_setup import configure_logging

from .defaults import YOUTUBE_COOKIES_FILE

LOG = logging.getLogger("rse.capture")


def build_parser(config) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(config.paths.samples))
    parser.add_argument(
        "--locations-db",
        default=str(config.paths.locations),
        help="Separate location DB (default: camera_locations.sqlite3 beside --db)",
    )
    parser.add_argument(
        "--source-key",
        default=str(config.paths.admin_key),
        help="32-byte AES-256 key shared with the admin backend",
    )
    parser.add_argument(
        "--youtube-locations",
        default=None,
        help="JSON mapping full YouTube URLs to location_name, postal_code, latitude, longitude",
    )
    parser.add_argument("--model", default=str(config.paths.yolo_model))
    parser.add_argument(
        "--yolo-classes",
        default=str(config.paths.yolo_classes),
        help="JSON allowlist with original IDs for the 4585-class prompt-free checkpoint",
    )
    parser.add_argument("--weather-model", default=config.capture.weather_model)
    parser.add_argument(
        "--weather-threshold",
        type=float,
        default=config.capture.weather_threshold,
        help="Top weather softmax probability must strictly exceed this [0, 1] threshold",
    )
    parser.add_argument(
        "--weather-device",
        default=config.capture.weather_device,
        help="auto, or specify mps/cpu/cuda",
    )
    parser.add_argument("--no-weather", action="store_true", help="Disable weather classification")
    parser.add_argument(
        "--device",
        default=config.capture.device,
        help="mps, cpu, 0, etc. (Ultralytics device)",
    )
    parser.add_argument("--conf", type=float, default=config.capture.conf)
    parser.add_argument("--imgsz", type=int, default=config.capture.imgsz)
    parser.set_defaults(fast_capture=config.capture.fast_capture)
    parser.add_argument("--retention", type=int, default=config.capture.retention)
    parser.add_argument(
        "--interval",
        type=float,
        default=config.capture.interval,
        help="Minimum seconds between captures per source",
    )
    parser.add_argument("--lta-limit", type=int, default=config.capture.lta_limit)
    parser.add_argument("--no-lta", action="store_true")
    parser.add_argument(
        "--youtube",
        action="append",
        metavar="URL",
        help="Initial streams only when the source DB is missing; defaults to four URLs",
    )
    parser.add_argument(
        "--youtube-cookies",
        default=YOUTUBE_COOKIES_FILE,
        help="Netscape cookies.txt for yt-dlp (optional; can set YOUTUBE_COOKIES_FILE)",
    )
    parser.add_argument("--no-youtube", action="store_true")
    parser.add_argument("--youtube-timeout", type=float, default=config.capture.youtube_timeout)
    parser.add_argument("--queue-size", type=int, default=config.capture.queue_size)
    parser.add_argument(
        "--thumbnails",
        action="store_true",
        help="Also store 640px JPEG previews in SQLite",
    )
    return parser


def main(argv=None):
    config = AppConfig.load()
    parser = build_parser(config)
    args = parser.parse_args(argv)
    from rse.runtime import local_path

    for name in (
        "db",
        "locations_db",
        "source_key",
        "youtube_locations",
        "model",
        "yolo_classes",
        "youtube_cookies",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, str(local_path(value, config.paths.root)))
    from .application import CaptureApplication

    config.paths.ensure_runtime()
    configure_logging(config.paths.log)
    CaptureApplication(args, refresh_interval=config.capture.source_refresh_seconds).run()
