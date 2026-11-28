from __future__ import annotations

import json
import logging
import math
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

from rse.runtime import (
    configure_ultralytics,
    huggingface_cache,
    local_path,
    prepare_runtime,
    project_root,
)

from .models import Frame

LOG = logging.getLogger("rse.capture")


def load_yolo_classes(path: str | Path) -> dict[int, str]:
    """Load manually reviewed labels with their original prompt-free class IDs."""
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("schema_version") != 1 or data.get("original_class_count") != 4585:
        raise ValueError("Expected a YOLOE prompt-free 4585-class vocabulary manifest")
    raw = data.get("classes")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("YOLO classes manifest must contain a nonempty classes mapping")
    labels = {}
    for key, value in raw.items():
        class_id = int(key)
        if str(class_id) != key or not 0 <= class_id < 4585:
            raise ValueError(f"Invalid original YOLO class ID: {key!r}")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid YOLO label at ID {key}")
        labels[class_id] = value
    if len(labels) != data.get("allowed_class_count"):
        raise ValueError("YOLO classes manifest count does not match its entries")
    LOG.info(
        "yolo.classes loaded=%d removed=%d file=%s",
        len(labels),
        4585 - len(labels),
        Path(path).resolve(),
    )
    return labels


class WeatherClassifier:
    def __init__(self, processor, model, device, threshold=0.80):
        self.processor, self.model, self.device, self.threshold = (
            processor,
            model,
            device,
            threshold,
        )

    @classmethod
    def load(cls, model_id, device=None, threshold=0.80):
        prepare_runtime()
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        processor = AutoImageProcessor.from_pretrained(model_id, cache_dir=huggingface_cache())
        model = (
            AutoModelForImageClassification.from_pretrained(model_id, cache_dir=huggingface_cache())
            .to(device)
            .eval()
        )
        return cls(processor, model, device, threshold)

    def classify(self, image: Any) -> dict[str, str]:
        """Only accept the top softmax class when its probability exceeds threshold."""
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("Weather confidence threshold must be finite and in [0, 1]")
        prepare_runtime()
        import torch

        labels_by_id = self.model.config.id2label
        labels = [str(labels_by_id[i]) for i in range(len(labels_by_id))]
        if len(labels) != len(set(labels)):
            raise ValueError("Weather model has duplicate class names")
        inputs = self.processor(images=[image], return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            if logits.shape != (1, len(labels)):
                raise RuntimeError("Weather model returned unexpected output shape")
            probabilities = torch.softmax(logits.float(), dim=-1)
            winner = int(probabilities.argmax(dim=-1).item())
            confidence = float(probabilities[0, winner].item())
        accepted = math.isfinite(confidence) and confidence > self.threshold
        LOG.info(
            "weather.predict winner=%s confidence=%.6f threshold=%.6f accepted=%s",
            labels[winner],
            confidence,
            self.threshold,
            accepted,
        )
        weather_objects = {}
        for i, label in enumerate(labels):
            output_label = "rain/storm" if label.strip().casefold() == "rain/strom" else label
            value = "$Any$Yes" if accepted and i == winner else "$Any$No"
            if weather_objects.get(output_label) != "$Any$Yes":
                weather_objects[output_label] = value
        return weather_objects


class YoloWeatherDetector:
    def __init__(self, model, labels, options, weather=None):
        self.model, self.labels, self.options, self.weather = (
            model,
            labels,
            options,
            weather,
        )

    @classmethod
    def load(cls, options):
        from functools import partial

        prepare_runtime()
        from ultralytics import YOLOE
        from ultralytics.utils import nms

        # The upstream predictor exposes NMS at module scope. Patch once per process;
        # avoid nested partials on repeated detector construction.
        if not getattr(nms.non_max_suppression, "_rse_unlimited", False):
            unlimited = partial(nms.non_max_suppression, max_time_img=float("inf"))
            unlimited._rse_unlimited = True
            nms.non_max_suppression = unlimited
        labels = load_yolo_classes(options.yolo_classes)
        configure_ultralytics()
        model = YOLOE(str(local_path(options.model)))
        weather = (
            None
            if options.no_weather
            else WeatherClassifier.load(
                options.weather_model, options.weather_device, options.weather_threshold
            )
        )
        return cls(model, labels, options, weather)

    def detect(
        self, frame: Frame
    ) -> tuple[dict[str, int], list[dict[str, Any]], dict[str, str], bytes | None]:
        from PIL import Image

        with Image.open(BytesIO(frame.jpeg)) as raw:
            image = raw.convert("RGB")
        kwargs: dict[str, Any] = {
            "conf": self.options.conf,
            "imgsz": self.options.imgsz,
            "verbose": False,
            "save": False,
            "project": str(project_root() / "data/runtime/ultralytics"),
            "classes": sorted(self.labels),
        }
        if self.options.device is not None:
            kwargs["device"] = self.options.device
        result = self.model.predict(source=[image], **kwargs)
        if len(result) != 1:
            raise RuntimeError(f"Expected one YOLO result, got {len(result)}")
        prediction = result[0]
        detections: list[dict[str, Any]] = []
        if prediction.boxes is not None:
            for box in prediction.boxes:
                class_id = int(box.cls.item())
                label = self.labels[class_id]
                detections.append(
                    {
                        "label": label,
                        "class_id": class_id,
                        "confidence": float(box.conf.item()),
                        "xyxy": [float(v) for v in box.xyxy[0].tolist()],
                    }
                )
        counts = dict(sorted(Counter((row["label"] for row in detections)).items()))
        weather_objects = self.weather.classify(image) if self.weather else {}
        thumbnail = None
        if self.options.thumbnails:
            image.thumbnail((640, 640))
            output = BytesIO()
            image.save(output, "JPEG", quality=75, optimize=True)
            thumbnail = output.getvalue()
        return (counts, detections, weather_objects, thumbnail)
