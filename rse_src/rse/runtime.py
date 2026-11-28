"""Keep application resources and supported ML caches inside one project root."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def project_root() -> Path:
    return (
        Path(os.environ.get("RSE_HOME") or Path(__file__).resolve().parents[1])
        .expanduser()
        .resolve()
    )


def local_path(value: str | Path, root: Path | None = None) -> Path:
    root = (root or project_root()).resolve()
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"File must be inside project directory: {root}; received {path}")
    return path


def configure_environment(root: Path | None = None) -> dict[str, str]:
    root = (root or project_root()).resolve()
    cache = root / "data/cache"
    values = {
        "HF_HOME": str(cache / "huggingface"),
        "HF_HUB_CACHE": str(cache / "huggingface/hub"),
        "HUGGINGFACE_HUB_CACHE": str(cache / "huggingface/hub"),
        "HF_ASSETS_CACHE": str(cache / "huggingface/assets"),
        "HF_XET_CACHE": str(cache / "huggingface/xet"),
        "HF_DATASETS_CACHE": str(cache / "huggingface/datasets"),
        "HF_TOKEN_PATH": str(root / "config/huggingface.token"),
        "SENTENCE_TRANSFORMERS_HOME": str(cache / "sentence_transformers"),
        "TORCH_HOME": str(cache / "torch"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torch/inductor"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "YOLO_CONFIG_DIR": str(root / "config/ultralytics"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "XDG_CONFIG_HOME": str(root / "config/xdg"),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "TMPDIR": str(cache / "tmp"),
        "TEMP": str(cache / "tmp"),
        "TMP": str(cache / "tmp"),
        "PYTHONPYCACHEPREFIX": str(cache / "python"),
    }
    # Override inherited external cache paths deliberately for portable-project mode.
    os.environ.update(values)
    sys.pycache_prefix = values["PYTHONPYCACHEPREFIX"]
    return values


def prepare_runtime(root: Path | None = None) -> None:
    root = (root or project_root()).resolve()
    values = configure_environment(root)
    for key, value in values.items():
        if key != "HF_TOKEN_PATH":
            Path(value).mkdir(parents=True, exist_ok=True)
    import tempfile

    tempfile.tempdir = values["TMPDIR"]


def huggingface_cache() -> str:
    prepare_runtime()
    return os.environ["HF_HUB_CACHE"]


def configure_ultralytics() -> None:
    prepare_runtime()
    from ultralytics import settings

    root = project_root()
    settings.update(
        {
            "datasets_dir": str(root / "data/training"),
            "weights_dir": str(root / "models/yolo"),
            "runs_dir": str(root / "data/runtime/ultralytics"),
            "sync": False,
        }
    )
