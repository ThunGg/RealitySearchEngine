from __future__ import annotations

import json
from typing import Dict

import torch
import torch.nn.functional as F

from .data import ModelConfig
from .model import TemporalScopeSelector, joint_decode, move_batch

NUM_MINUTES = 60
DEFAULT_BACKBONE = "intfloat/multilingual-e5-small"


@torch.no_grad()
def predict_query(
    model: TemporalScopeSelector,
    tokenizer,
    config: ModelConfig,
    device: torch.device,
    query: str,
) -> Dict[str, object]:
    """Predict one query using an already-loaded model."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Query must not be empty")

    encoded = tokenizer(
        [config.query_prefix + clean_query],
        padding=True,
        truncation=True,
        max_length=config.max_length,
        return_tensors="pt",
    )
    encoded = move_batch(encoded, device)
    start_logits, end_logits = model(**encoded)
    start_pred, end_pred = joint_decode(start_logits, end_logits)
    start = int(start_pred.item())
    end = int(end_pred.item())
    selected_ages = list(range(start, end + 1))
    mask = [1 if start <= age <= end else 0 for age in range(NUM_MINUTES)]

    # Marginal head confidence is diagnostic only; the pair is joint-decoded.
    start_confidence = float(F.softmax(start_logits, dim=-1)[0, start].item())
    end_confidence = float(F.softmax(end_logits, dim=-1)[0, end].item())
    return {
        "query": clean_query,
        "start": start,
        "end": end,
        "selected_ages": selected_ages,
        "mask": mask,
        "start_confidence": round(start_confidence, 6),
        "end_confidence": round(end_confidence, 6),
    }


def run_interactive_loop(
    model: TemporalScopeSelector,
    tokenizer,
    config: ModelConfig,
    device: torch.device,
) -> None:
    """Read queries until the user exits, without reloading the model."""
    print("\nInteractive temporal query mode")
    print(f"Device: {device}")
    print("Enter a query, or type 'exit', 'quit', or 'q' to stop.\n")

    while True:
        try:
            query = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStopped interactive mode.")
            break

        if query.lower() in {"exit", "quit", "q"}:
            print("Stopped interactive mode.")
            break
        if not query:
            continue

        result = predict_query(model, tokenizer, config, device, query)
        print(json.dumps(result, ensure_ascii=False, indent=2))
