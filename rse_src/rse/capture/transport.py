from __future__ import annotations

import logging
import os
import queue
import selectors
import subprocess
import threading
import time
from typing import Any

from .defaults import LTA_API, MAX_IMAGE_BYTES
from .models import Frame

LOG = logging.getLogger("rse.capture")


def enqueue(frames: queue.Queue[Frame], frame: Frame) -> bool:
    try:
        frames.put_nowait(frame)
        return True
    except queue.Full:
        # Preserve earlier admitted samples; a later frame must not evict them.
        LOG.warning("Queue full; rejected incoming frame from %s", frame.source_id)
        return False


class LtaHttpClient:
    """One HTTPX pool per capture source, reused across metadata/images."""

    def __init__(self, http_client=None):
        from rse.http import HttpPool

        self._pool = HttpPool()
        self._http_client = http_client

    @property
    def client(self):
        return self._http_client if self._http_client is not None else self._pool.client

    def close(self):
        self._pool.close()

    def download_image(self, url: str) -> bytes:
        import httpx

        with self.client.stream(
            "GET", url, timeout=httpx.Timeout(8, connect=3), follow_redirects=True
        ) as response:
            response.raise_for_status()
            data = bytearray()
            for part in response.iter_bytes(chunk_size=65536):
                if len(data) + len(part) > MAX_IMAGE_BYTES:
                    raise ValueError("LTA image exceeds size limit")
                data.extend(part)
        return bytes(data)

    def fetch_cameras(self) -> list[dict[str, Any]]:
        response = self.client.get(LTA_API, follow_redirects=True)
        response.raise_for_status()
        items = response.json().get("items", [])
        return items[0].get("cameras", []) if items else []


def _youtube_stream_url(url: str, cookies_file: str | None) -> str:
    """Resolve a live, OpenCV-readable media URL using yt-dlp."""
    import yt_dlp

    options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "live_from_start": False,
        "cachedir": False,
    }
    if cookies_file:
        options["cookiefile"] = cookies_file
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)
    if not isinstance(info, dict):
        raise RuntimeError("yt-dlp did not return video information")
    if info.get("_type") in ("playlist", "multi_video"):
        raise RuntimeError("YouTube URL resolved to a playlist, not a single live video")
    if info.get("live_status") in ("is_upcoming", "was_live", "not_live", "post_live"):
        raise RuntimeError(f"YouTube source is not live: {info['live_status']}")
    formats = info.get("formats") or [info]
    candidates = [
        fmt
        for fmt in formats
        if isinstance(fmt, dict)
        and isinstance(fmt.get("url"), str)
        and fmt.get("vcodec") not in (None, "none")
    ]
    # Prefer a live HLS rendition. Direct video-only DASH URLs are usually
    # finite segments and cannot be held open as a live camera feed.
    hls = [
        fmt
        for fmt in candidates
        if "m3u8" in str(fmt.get("protocol", "")) or ".m3u8" in fmt["url"].split("?", 1)[0]
    ]
    if not hls:
        raise RuntimeError("yt-dlp found no live HLS stream readable by OpenCV")
    selection = max(hls, key=lambda fmt: (fmt.get("height") or 0, fmt.get("tbr") or 0))
    return selection["url"]


def _read_youtube_bytes(
    process: subprocess.Popen[bytes],
    selector: selectors.BaseSelector,
    length: int,
    stop: threading.Event,
    timeout: float,
) -> bytes:
    """Read one frame field while bounding waits and allowing shutdown."""
    data = bytearray()
    deadline = time.monotonic() + timeout
    while len(data) < length:
        if stop.is_set():
            raise InterruptedError("Capture stopped")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("No complete YouTube frame arrived")
        if not selector.select(min(0.25, remaining)):
            continue
        chunk = os.read(process.stdout.fileno(), min(65536, length - len(data)))
        if not chunk:
            raise EOFError("YouTube stream ended")
        data.extend(chunk)
    return bytes(data)
