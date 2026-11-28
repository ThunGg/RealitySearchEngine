from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import torch
from transformers import AutoTokenizer

from rse.runtime import huggingface_cache

from .data import ModelConfig
from .model import TemporalScopeSelector

NUM_MINUTES = 60
DEFAULT_BACKBONE = "intfloat/multilingual-e5-small"


def save_model(
    model: TemporalScopeSelector,
    tokenizer,
    output_dir: str,
    metrics: Dict[str, float],
) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(destination / "encoder")
    tokenizer.save_pretrained(destination / "tokenizer")
    torch.save(
        {
            "start_head": model.start_head.state_dict(),
            "end_head": model.end_head.state_dict(),
        },
        destination / "heads.pt",
    )
    with open(destination / "temporal_config.json", "w", encoding="utf-8") as handle:
        json.dump(asdict(model.config), handle, ensure_ascii=False, indent=2)
    with open(destination / "best_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)


def load_model(model_dir: str, device: torch.device):
    source = Path(model_dir)
    with open(source / "temporal_config.json", "r", encoding="utf-8") as handle:
        config_dict = json.load(handle)
    # Load the locally saved encoder rather than downloading the original again.
    config_dict["backbone"] = str(source / "encoder")
    config = ModelConfig(**config_dict)
    model = TemporalScopeSelector(config)
    states = torch.load(source / "heads.pt", map_location="cpu", weights_only=True)
    model.start_head.load_state_dict(states["start_head"])
    model.end_head.load_state_dict(states["end_head"])
    tokenizer = AutoTokenizer.from_pretrained(source / "tokenizer", cache_dir=huggingface_cache())
    model.to(device).eval()
    return model, tokenizer, config
