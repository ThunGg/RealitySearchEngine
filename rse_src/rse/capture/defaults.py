import json
import logging
from functools import lru_cache
from pathlib import Path

LTA_API = "https://api.data.gov.sg/v1/transport/traffic-images"
WEATHER_MODEL_ID = "prithivMLmods/Weather-Image-Classification"
WEATHER_CONFIDENCE_THRESHOLD = 0.80  # Winner must strictly exceed this probability.
DEFAULT_YOUTUBE_URLS = [
    "https://www.youtube.com/watch?v=p39VVXzGdwI",
    "https://www.youtube.com/watch?v=AKpEtEcmClA",
    "https://www.youtube.com/watch?v=4vzAAjq1AN8",
    "https://www.youtube.com/watch?v=0mCvOcMW82w",
]
YOUTUBE_COOKIES_FILE = None
LOG = logging.getLogger("camera_yolo_backend")
MAX_IMAGE_BYTES = 12 * 1024 * 1024
SOURCE_REFRESH_SECONDS = 15.0


@lru_cache(maxsize=1)
def camera_descriptions():
    """Read packaged reference data on first use, never during import."""
    path = Path(__file__).resolve().parents[2] / "data/reference/lta_camera_descriptions.json"
    return json.loads(path.read_text(encoding="utf-8"))
