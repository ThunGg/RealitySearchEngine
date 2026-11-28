from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from rse.runtime import huggingface_cache

from .checkpoint import load_model, save_model
from .data import ModelConfig, TemporalDataset, load_examples, split_examples
from .inference import run_interactive_loop
from .model import (
    TemporalScopeSelector,
    compute_loss,
    get_device,
    joint_decode,
    move_batch,
    set_seed,
)

NUM_MINUTES = 60
DEFAULT_BACKBONE = "intfloat/multilingual-e5-small"


@torch.no_grad()
def evaluate(
    model: TemporalScopeSelector,
    loader: DataLoader,
    device: torch.device,
    label_smoothing: float,
    order_penalty_weight: float,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    start_correct = 0
    end_correct = 0
    exact_correct = 0
    absolute_error = 0.0
    iou_sum = 0.0

    for batch in loader:
        batch = move_batch(batch, device)
        start_labels = batch.pop("start_labels")
        end_labels = batch.pop("end_labels")
        start_logits, end_logits = model(**batch)
        loss = compute_loss(
            start_logits,
            end_logits,
            start_labels,
            end_labels,
            label_smoothing,
            order_penalty_weight,
        )
        start_pred, end_pred = joint_decode(start_logits, end_logits)
        batch_size = start_labels.size(0)
        total_loss += loss.item() * batch_size
        total += batch_size
        start_correct += (start_pred == start_labels).sum().item()
        end_correct += (end_pred == end_labels).sum().item()
        exact_correct += ((start_pred == start_labels) & (end_pred == end_labels)).sum().item()
        absolute_error += (start_pred - start_labels).abs().sum().item() + (
            end_pred - end_labels
        ).abs().sum().item()
        for sp, ep, st, et in zip(
            start_pred.tolist(),
            end_pred.tolist(),
            start_labels.tolist(),
            end_labels.tolist(),
        ):
            iou_sum += mask_iou(sp, ep, st, et)

    return {
        "loss": total_loss / total,
        "start_accuracy": start_correct / total,
        "end_accuracy": end_correct / total,
        "exact_range_accuracy": exact_correct / total,
        "boundary_mae": absolute_error / (2 * total),
        "mask_iou": iou_sum / total,
    }


def build_optimizer(model: nn.Module, learning_rate: float, weight_decay: float):
    decay_parameters = []
    no_decay_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith("bias") or "LayerNorm.weight" in name:
            no_decay_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": weight_decay},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )


class TemporalTrainer:
    def __init__(self, args):
        self.args = args

    def run(self) -> None:
        args = self.args
        set_seed(args.seed)
        device = get_device(args.cpu)
        train_examples = load_examples(args.train_file)
        test_examples = load_examples(args.test_file)
        if args.val_file:
            val_examples = load_examples(args.val_file)
        else:
            train_examples, val_examples = split_examples(train_examples, args.val_ratio, args.seed)
        config = ModelConfig(
            backbone=args.backbone,
            dropout=args.dropout,
            query_prefix=args.query_prefix,
            max_length=args.max_length,
        )
        tokenizer = AutoTokenizer.from_pretrained(config.backbone, cache_dir=huggingface_cache())
        model = TemporalScopeSelector(config).to(device)
        if args.freeze_encoder:
            for parameter in model.encoder.parameters():
                parameter.requires_grad = False
        train_dataset = TemporalDataset(
            train_examples, tokenizer, config.max_length, config.query_prefix
        )
        val_dataset = TemporalDataset(
            val_examples, tokenizer, config.max_length, config.query_prefix
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=train_dataset.collate,
            pin_memory=device.type == "cuda",
        )
        train_eval_loader = DataLoader(
            train_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=train_dataset.collate,
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=val_dataset.collate,
            pin_memory=device.type == "cuda",
        )
        optimizer = build_optimizer(model, args.learning_rate, args.weight_decay)
        updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation)
        total_steps = updates_per_epoch * args.epochs
        warmup_steps = round(total_steps * args.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        print(
            json.dumps(
                {
                    "device": str(device),
                    "train_examples": len(train_examples),
                    "val_examples": len(val_examples),
                    "test_examples": len(test_examples),
                    "selection_metric": args.monitor,
                    "trainable_parameters": sum(
                        (p.numel() for p in model.parameters() if p.requires_grad)
                    ),
                },
                indent=2,
            )
        )
        minimize_metric = args.monitor == "loss"
        best_value = float("inf") if minimize_metric else float("-inf")
        best_epoch = -1
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        history_path = output_path / "epoch_metrics.jsonl"
        history_path.write_text("", encoding="utf-8")
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(1, args.epochs + 1):
            epoch_started_at = time.perf_counter()
            model.train()
            running_loss = 0.0
            for step, batch in enumerate(train_loader, start=1):
                batch = move_batch(batch, device)
                start_labels = batch.pop("start_labels")
                end_labels = batch.pop("end_labels")
                with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    start_logits, end_logits = model(**batch)
                    loss = compute_loss(
                        start_logits,
                        end_logits,
                        start_labels,
                        end_labels,
                        args.label_smoothing,
                        args.order_penalty,
                    )
                    scaled_loss = loss / args.gradient_accumulation
                scaler.scale(scaled_loss).backward()
                running_loss += loss.item()
                should_update = step % args.gradient_accumulation == 0 or step == len(train_loader)
                if should_update:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            optimization_loss = running_loss / len(train_loader)
            train_metrics = evaluate(
                model,
                train_eval_loader,
                device,
                args.label_smoothing,
                args.order_penalty,
            )
            val_metrics = evaluate(
                model, val_loader, device, args.label_smoothing, args.order_penalty
            )
            current_value = val_metrics[args.monitor]
            is_better = (
                current_value < best_value if minimize_metric else current_value > best_value
            )
            if is_better:
                best_value = current_value
                best_epoch = epoch
            epoch_report = {
                "epoch": epoch,
                "epochs_total": args.epochs,
                "learning_rate": scheduler.get_last_lr()[0],
                "epoch_seconds": round(time.perf_counter() - epoch_started_at, 3),
                "optimization_loss": optimization_loss,
                "train_loss": train_metrics["loss"],
                "train_start_acc": train_metrics["start_accuracy"],
                "train_end_acc": train_metrics["end_accuracy"],
                "train_acc": train_metrics["exact_range_accuracy"],
                "train_boundary_mae": train_metrics["boundary_mae"],
                "train_mask_iou": train_metrics["mask_iou"],
                "val_loss": val_metrics["loss"],
                "val_start_acc": val_metrics["start_accuracy"],
                "val_end_acc": val_metrics["end_accuracy"],
                "val_acc": val_metrics["exact_range_accuracy"],
                "val_boundary_mae": val_metrics["boundary_mae"],
                "val_mask_iou": val_metrics["mask_iou"],
                "monitor": args.monitor,
                "monitor_value": current_value,
                "is_best": is_better,
                "best_epoch_so_far": best_epoch,
                "best_value_so_far": best_value,
            }
            print(f"\nEpoch {epoch}/{args.epochs} metrics:")
            print(json.dumps(epoch_report, ensure_ascii=False, indent=2))
            with open(history_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(epoch_report, ensure_ascii=False) + "\n")
            if is_better:
                save_model(model, tokenizer, args.output_dir, epoch_report)
                print(
                    f"Saved new best model to {args.output_dir} (val_{args.monitor}={current_value:.6f})"
                )
        del optimizer, scheduler, scaler, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        best_model, best_tokenizer, best_config = load_model(args.output_dir, device)
        test_dataset = TemporalDataset(
            test_examples,
            best_tokenizer,
            best_config.max_length,
            best_config.query_prefix,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=test_dataset.collate,
            pin_memory=device.type == "cuda",
        )
        test_metrics = evaluate(
            best_model, test_loader, device, args.label_smoothing, args.order_penalty
        )
        test_report = {
            "checkpoint": "best_validation_checkpoint",
            "monitor": args.monitor,
            "best_validation_value": best_value,
            "best_epoch": best_epoch,
            "test_examples": len(test_examples),
            **test_metrics,
        }
        test_metrics_path = Path(args.output_dir) / "test_metrics.json"
        with open(test_metrics_path, "w", encoding="utf-8") as handle:
            json.dump(test_report, handle, ensure_ascii=False, indent=2)
        print("Final test results:")
        print(json.dumps(test_report, ensure_ascii=False, indent=2))
        print(f"Saved test metrics to {test_metrics_path}")
        if args.interactive_after_train:
            run_interactive_loop(best_model, best_tokenizer, best_config, device)


def mask_iou(start_pred: int, end_pred: int, start_true: int, end_true: int) -> float:
    intersection = max(0, min(end_pred, end_true) - max(start_pred, start_true) + 1)
    union = max(end_pred, end_true) - min(start_pred, start_true) + 1
    return intersection / union
