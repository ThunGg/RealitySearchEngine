"""Immutable application configuration. Relative paths are rooted at the project."""

from __future__ import annotations

import json
import os
from dataclasses import field
from pathlib import Path
from typing import Annotated

from pydantic import BeforeValidator, ConfigDict, Field
from pydantic.dataclasses import dataclass
from pydantic_settings import BaseSettings, SettingsConfigDict

from .runtime import local_path, prepare_runtime


@dataclass(frozen=True, config=ConfigDict(extra="forbid", allow_inf_nan=False))
class ProjectPaths:
    root: Path
    samples: Path
    locations: Path
    admins: Path
    admin_key: Path
    quantities: Path
    relations: Path
    yolo_classes: Path
    yolo_model: Path
    temporal_model: Path
    scene_cache: Path
    onemap_token: Path
    onemap_credentials: Path
    log: Path
    client: Path

    @classmethod
    def from_root(cls, root: Path, overrides: dict | None = None) -> ProjectPaths:
        root = root.expanduser().resolve()
        values = dict(
            samples="data/runtime/camera_samples.sqlite3",
            locations="data/runtime/camera_locations.sqlite3",
            admins="data/runtime/rse_admin.sqlite3",
            admin_key="config/rse_admin.key",
            quantities="data/reference/english_quantity_ranges.jsonl",
            relations="data/reference/yoloe26_object_relations.jsonl",
            yolo_classes="data/reference/yoloe26_classes_no_weather.json",
            yolo_model="models/yolo/yoloe-26x-seg-pf.pt",
            temporal_model="models/temporal",
            scene_cache="data/cache/yoloe26_label_embeddings.npz",
            onemap_token="config/AT.txt",
            onemap_credentials="config/onemap_credentials.txt",
            log="logs/rse_debug.log",
            client="web/client.html",
        )
        overrides = overrides or {}
        unknown = set(overrides) - set(values)
        if unknown:
            raise ValueError(f"Unknown path settings: {sorted(unknown)}")
        values.update(overrides)
        resolved = {}
        for name, value in values.items():
            path = Path(value).expanduser()
            resolved[name] = local_path(path, root)
        return cls(root=root, **resolved)

    def ensure_runtime(self) -> None:
        prepare_runtime(self.root)
        for path in (
            self.samples,
            self.locations,
            self.admins,
            self.scene_cache,
            self.log,
        ):
            path.parent.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True, config=ConfigDict(extra="forbid", allow_inf_nan=False))
class CaptureSettings:
    # Fill missing minute slots using repeated images and synthetic timestamps.
    fast_capture: bool = True
    interval: Annotated[float, Field(ge=1)] = 240.0
    retention: Annotated[int, Field(ge=1)] = 60
    lta_limit: Annotated[int, Field(ge=0)] = 10
    queue_size: Annotated[int, Field(ge=1)] = 32
    device: str | None = None
    conf: Annotated[float, Field(ge=0, le=1)] = 0.01
    imgsz: Annotated[int, Field(gt=0)] = 1280
    weather_model: str = "prithivMLmods/Weather-Image-Classification"
    weather_threshold: Annotated[float, Field(ge=0, le=1)] = 0.80
    weather_device: str | None = None
    youtube_timeout: Annotated[float, Field(gt=0)] = 20.0
    source_refresh_seconds: Annotated[float, Field(gt=0)] = 15.0


@dataclass(frozen=True, config=ConfigDict(extra="forbid", allow_inf_nan=False))
class QueryThresholds:
    """Acceptance cutoffs for NLP mapping and Qwen label retrieval."""

    object_match: Annotated[float, Field(ge=0, le=1)] = 0.62
    quantity_modifier_match: Annotated[float, Field(ge=0, le=1)] = 0.84
    object_expansion: Annotated[float, Field(ge=0, le=1)] = 0.62
    concept_match: Annotated[float, Field(ge=0, le=1)] = 0.48
    zero_concept_match: Annotated[float, Field(ge=0, le=1)] = 0.62
    zero_object_expansion: Annotated[float, Field(ge=0, le=1)] = 0.78
    scene_container_match: Annotated[float, Field(ge=0, le=1)] = 0.55
    scene_rule_lexical_match: Annotated[float, Field(ge=0, le=1)] = 0.78
    scene_rule_semantic_match: Annotated[float, Field(ge=0, le=1)] = 0.62
    any_match: Annotated[float, Field(ge=0, le=1)] = 0.7
    scene_candidate_cosine: Annotated[float, Field(ge=0, le=1)] = 0.16
    scene_evidence_cosine: Annotated[float, Field(ge=0, le=1)] = 0.55
    scene_evidence_margin: Annotated[float, Field(ge=0, le=1)] = 0.2
    satisfied_score: Annotated[float, Field(ge=0, le=1)] = 0.995
    # Half-score count for monotonic Qwen more/less preferences; never sent to the LLM.
    # Deprecated compatibility setting: one-shot Qwen never uses repair calls.
    qwen_max_repairs: Annotated[
        int,
        Field(ge=0, le=10, strict=True),
        BeforeValidator(lambda v: int(v) if isinstance(v, str) and v.isdecimal() else v),
    ] = 10
    qwen_alternative_cosine: Annotated[float, Field(ge=0, le=1)] = 0.55
    qwen_nearest_cosine: Annotated[float, Field(ge=0, le=1)] = 0.45
    qwen_image_match: Annotated[float, Field(ge=0, le=1)] = 0.62
    qwen_image_match_negative: Annotated[float, Field(ge=0, le=1)] = 0.78
    qwen_count_scale: Annotated[float, Field(gt=0)] = 10.0


@dataclass(frozen=True, config=ConfigDict(extra="forbid", allow_inf_nan=False))
class SearchSettings:
    thresholds: QueryThresholds = field(default_factory=QueryThresholds)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_mapping: bool = True
    force_temporal_cpu: bool = False
    scene_k: Annotated[int, Field(gt=0)] = 8
    scene_seed: int = 42
    scene_temperature: Annotated[float, Field(ge=0)] = 0.12
    scene_deterministic: bool = True
    scene_fallback: bool = True
    qwen_on_unhandled_requirements: bool = True


@dataclass(frozen=True, config=ConfigDict(extra="forbid", allow_inf_nan=False))
class WebSettings:
    host: str = "127.0.0.1"
    port: Annotated[int, Field(ge=0, le=65535)] = 8000
    # Absolute login lifetime in seconds, shared by admin levels 1 and 2.
    admin_session_max_duration_seconds: Annotated[
        int,
        Field(gt=0, strict=True),
        BeforeValidator(lambda v: int(v) if isinstance(v, str) and v.isdecimal() else v),
    ] = 8 * 60 * 60
    max_images_per_source: Annotated[int, Field(gt=0)] = 30
    max_query_characters: Annotated[int, Field(gt=0, le=4000)] = 500
    geocode_debug: bool = True
    onemap_ca_bundle: str | None = None
    geocode_cache_size: Annotated[int, Field(gt=0)] = 2048
    geocode_cache_ttl_seconds: Annotated[float, Field(gt=0)] = 86400.0


class EnvironmentSettings(BaseSettings):
    """Environment overrides JSON; unknown JSON keys fail instead of being ignored."""

    model_config = SettingsConfigDict(
        env_prefix="RSE_", env_nested_delimiter="__", extra="forbid", allow_inf_nan=False
    )
    paths: dict[str, str] = Field(default_factory=dict)
    capture: CaptureSettings = Field(default_factory=CaptureSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    web: WebSettings = Field(default_factory=WebSettings)

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        return env_settings, init_settings, file_secret_settings


@dataclass(frozen=True, config=ConfigDict(extra="forbid", allow_inf_nan=False))
class AppConfig:
    paths: ProjectPaths
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    search: SearchSettings = field(default_factory=SearchSettings)
    web: WebSettings = field(default_factory=WebSettings)

    @classmethod
    def load(cls, path: str | Path | None = None, *, root: Path | None = None) -> AppConfig:
        root = Path(root or os.environ.get("RSE_HOME") or Path(__file__).resolve().parents[1])
        root = root.expanduser().resolve()
        filename = Path(
            path or os.environ.get("RSE_CONFIG") or root / "config/settings.json"
        ).expanduser()
        filename = local_path(filename, root)
        if (path or os.environ.get("RSE_CONFIG")) and not filename.is_file():
            raise FileNotFoundError(f"Configuration not found: {filename}")
        raw = json.loads(filename.read_text(encoding="utf-8")) if filename.is_file() else {}
        if not isinstance(raw, dict) or set(raw) - {
            "paths",
            "capture",
            "search",
            "web",
        }:
            raise ValueError("Configuration supports only paths, capture, search and web objects")
        settings = EnvironmentSettings(**raw)
        paths = ProjectPaths.from_root(root, settings.paths)
        from dataclasses import replace

        web = settings.web
        if web.onemap_ca_bundle:
            web = replace(web, onemap_ca_bundle=str(local_path(web.onemap_ca_bundle, root)))
        return cls(paths, settings.capture, settings.search, web)
