from __future__ import annotations

import logging
import struct
import sys
import time

from .control import youtube_child_checkpoint
from .defaults import MAX_IMAGE_BYTES
from .transport import _youtube_stream_url

LOG = logging.getLogger("rse.capture")


class YoutubeStreamWorker:
    def __init__(self, checkpoint=youtube_child_checkpoint, resolve_stream=_youtube_stream_url):
        self.checkpoint = checkpoint
        self.resolve_stream = resolve_stream

    def run(self, url: str, interval: float, cookies_file: str | None = None) -> int:
        """Keep one live video connection open; write length-prefixed JPEG frames."""
        import cv2

        self.checkpoint()
        media_url = self.resolve_stream(url, cookies_file)
        cap = cv2.VideoCapture(media_url)
        try:
            if not cap.isOpened():
                raise RuntimeError("OpenCV could not open stream")
            next_frame_at = 0.0
            while True:
                self.checkpoint()
                ok, image = cap.read()
                if not ok or image is None:
                    raise RuntimeError("OpenCV could not read a frame")
                now = time.monotonic()
                if now < next_frame_at:
                    continue
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                jpeg = encoded.tobytes()
                if len(jpeg) > MAX_IMAGE_BYTES:
                    raise RuntimeError("YouTube frame exceeds size limit")
                sys.stdout.buffer.write(struct.pack("!I", len(jpeg)))
                sys.stdout.buffer.write(jpeg)
                sys.stdout.buffer.flush()
                next_frame_at = now + interval
            return 0
        finally:
            cap.release()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--check-import"]:
        print("youtube-worker-import-ok")
        return 0
    if len(argv) < 2:
        raise SystemExit("Expected URL INTERVAL [COOKIES]")
    try:
        return YoutubeStreamWorker().run(
            argv[0], float(argv[1]), argv[2] or None if len(argv) > 2 else None
        )
    except Exception as exc:
        print(f"Capture failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
