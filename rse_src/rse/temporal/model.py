from __future__ import annotations

import os
import random
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from rse.runtime import huggingface_cache

from .data import ModelConfig

NUM_MINUTES = 60
DEFAULT_BACKBONE = "intfloat/multilingual-e5-small"


class TemporalScopeSelector(nn.Module):
    """A pretrained multilingual encoder with exactly two output heads."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = AutoModel.from_pretrained(config.backbone, cache_dir=huggingface_cache())
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(config.dropout)
        self.start_head = nn.Linear(hidden_size, config.num_minutes)
        self.end_head = nn.Linear(hidden_size, config.num_minutes)

    @staticmethod
    def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = (last_hidden_state * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1e-9)
        return summed / count

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        output = self.encoder(**kwargs)
        pooled = self.mean_pool(output.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)
        return self.start_head(pooled), self.end_head(pooled)


def joint_decode(
    start_logits: torch.Tensor, end_logits: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the highest-probability valid pair satisfying start <= end."""
    start_log_probs = F.log_softmax(start_logits, dim=-1)
    end_log_probs = F.log_softmax(end_logits, dim=-1)
    joint = start_log_probs.unsqueeze(2) + end_log_probs.unsqueeze(1)
    invalid = torch.tril(
        torch.ones(
            NUM_MINUTES,
            NUM_MINUTES,
            dtype=torch.bool,
            device=joint.device,
        ),
        diagonal=-1,
    )
    joint = joint.masked_fill(invalid.unsqueeze(0), float("-inf"))
    flat_index = joint.flatten(1).argmax(dim=1)
    return flat_index // NUM_MINUTES, flat_index % NUM_MINUTES


def compute_loss(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    start_labels: torch.Tensor,
    end_labels: torch.Tensor,
    label_smoothing: float,
    order_penalty_weight: float,
) -> torch.Tensor:
    start_loss = F.cross_entropy(start_logits, start_labels, label_smoothing=label_smoothing)
    end_loss = F.cross_entropy(end_logits, end_labels, label_smoothing=label_smoothing)

    # Softly discourage E[start] > E[end] during training. This introduces no
    # additional output head; joint_decode enforces the constraint at inference.
    positions = torch.arange(NUM_MINUTES, device=start_logits.device).float()
    expected_start = (F.softmax(start_logits, dim=-1) * positions).sum(dim=-1)
    expected_end = (F.softmax(end_logits, dim=-1) * positions).sum(dim=-1)
    order_penalty = F.relu(expected_start - expected_end).mean() / NUM_MINUTES
    return start_loss + end_loss + order_penalty_weight * order_penalty


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device):
    return {key: value.to(device) for key, value in batch.items()}


def get_device(force_cpu: bool = False) -> torch.device:
    """Select CUDA, Apple MPS, or CPU in that order."""
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
