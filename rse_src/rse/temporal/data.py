from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

NUM_MINUTES = 60
DEFAULT_BACKBONE = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class Example:
    query: str
    start: int
    end: int


@dataclass
class ModelConfig:
    backbone: str = DEFAULT_BACKBONE
    num_minutes: int = NUM_MINUTES
    dropout: float = 0.1
    query_prefix: str = "query: "
    max_length: int = 96


def validate_example(example: Example, source: str, line_number: int) -> None:
    if not example.query.strip():
        raise ValueError(f"{source}:{line_number}: query must not be empty")
    if not (0 <= example.start < NUM_MINUTES):
        raise ValueError(f"{source}:{line_number}: start={example.start} is outside 0..59")
    if not (0 <= example.end < NUM_MINUTES):
        raise ValueError(f"{source}:{line_number}: end={example.end} is outside 0..59")
    if example.start > example.end:
        raise ValueError(
            f"{source}:{line_number}: start must be <= end; got {example.start}>{example.end}"
        )


def load_examples(path: str) -> List[Example]:
    source = str(path)
    suffix = Path(path).suffix.lower()
    rows: List[Dict[str, object]] = []

    if suffix == ".csv":
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    elif suffix in {".jsonl", ".ndjson"}:
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{source}:{line_number}: invalid JSON: {exc}") from exc
    else:
        raise ValueError("Data file must have .csv, .jsonl, or .ndjson extension")

    examples: List[Example] = []
    for line_number, row in enumerate(rows, start=2 if suffix == ".csv" else 1):
        missing = {"query", "start", "end"} - set(row)
        if missing:
            raise ValueError(f"{source}:{line_number}: missing fields {sorted(missing)}")
        try:
            example = Example(
                query=str(row["query"]).strip(),
                start=int(row["start"]),
                end=int(row["end"]),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}:{line_number}: start and end must be integers") from exc
        validate_example(example, source, line_number)
        examples.append(example)

    if not examples:
        raise ValueError(f"{source}: dataset is empty")
    return examples


class TemporalDataset(Dataset):
    def __init__(
        self,
        examples: Sequence[Example],
        tokenizer,
        max_length: int,
        query_prefix: str,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.query_prefix = query_prefix

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        example = self.examples[index]
        return {
            "text": self.query_prefix + example.query,
            "start": example.start,
            "end": example.end,
        }

    def collate(self, batch: Sequence[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            [str(item["text"]) for item in batch],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["start_labels"] = torch.tensor(
            [int(item["start"]) for item in batch], dtype=torch.long
        )
        encoded["end_labels"] = torch.tensor([int(item["end"]) for item in batch], dtype=torch.long)
        return encoded


def split_examples(
    examples: Sequence[Example], val_ratio: float, seed: int
) -> Tuple[List[Example], List[Example]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("--val-ratio must be strictly between 0 and 1")
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    val_size = max(1, round(len(shuffled) * val_ratio))
    if val_size >= len(shuffled):
        raise ValueError("Dataset is too small for the requested validation ratio")
    return shuffled[val_size:], shuffled[:val_size]
