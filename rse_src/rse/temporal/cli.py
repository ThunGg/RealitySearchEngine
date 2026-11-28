from __future__ import annotations

import argparse
import json

import torch

from .checkpoint import load_model
from .inference import predict_query, run_interactive_loop
from .model import get_device
from .training import TemporalTrainer

NUM_MINUTES = 60
DEFAULT_BACKBONE = "intfloat/multilingual-e5-small"


@torch.no_grad()
def predict(args: argparse.Namespace) -> None:
    device = get_device(args.cpu)
    model, tokenizer, config = load_model(args.model_dir, device)
    result = predict_query(model, tokenizer, config, device, args.query)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def interactive(args: argparse.Namespace) -> None:
    device = get_device(args.cpu)
    model, tokenizer, config = load_model(args.model_dir, device)
    run_interactive_loop(model, tokenizer, config, device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("--train-file", required=True)
    train_parser.add_argument("--val-file")
    train_parser.add_argument(
        "--test-file",
        required=True,
        help="Held-out test CSV/JSONL, evaluated once after training",
    )
    train_parser.add_argument("--val-ratio", type=float, default=0.1)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    train_parser.add_argument("--query-prefix", default="query: ")
    train_parser.add_argument("--max-length", type=int, default=96)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--eval-batch-size", type=int, default=64)
    train_parser.add_argument("--learning-rate", type=float, default=2e-5)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--warmup-ratio", type=float, default=0.1)
    train_parser.add_argument("--label-smoothing", type=float, default=0.05)
    train_parser.add_argument("--order-penalty", type=float, default=0.2)
    train_parser.add_argument("--gradient-accumulation", type=int, default=1)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--num-workers", type=int, default=0)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--monitor",
        choices=["mask_iou", "exact_range_accuracy", "loss"],
        default="mask_iou",
        help="Validation metric used to select the best checkpoint",
    )
    train_parser.add_argument("--freeze-encoder", action="store_true")
    train_parser.add_argument(
        "--interactive-after-train",
        action="store_true",
        help="Enter an interactive query loop after best-checkpoint testing",
    )
    train_parser.add_argument("--cpu", action="store_true")
    train_parser.set_defaults(func=lambda args: TemporalTrainer(args).run())

    predict_parser = subparsers.add_parser("predict", help="Run one query")
    predict_parser.add_argument("--model-dir", required=True)
    predict_parser.add_argument("--query", required=True)
    predict_parser.add_argument("--cpu", action="store_true")
    predict_parser.set_defaults(func=predict)

    interactive_parser = subparsers.add_parser(
        "interactive", help="Repeatedly query one loaded checkpoint"
    )
    interactive_parser.add_argument("--model-dir", required=True)
    interactive_parser.add_argument("--cpu", action="store_true")
    interactive_parser.set_defaults(func=interactive)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    from rse.runtime import local_path, prepare_runtime

    prepare_runtime()
    for name in ("train_file", "val_file", "test_file", "output_dir", "model_dir"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, str(local_path(value)))
    args.func(args)
