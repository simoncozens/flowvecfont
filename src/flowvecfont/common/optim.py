"""Shared optimizer and learning-rate scheduler builders for Flow models."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

if TYPE_CHECKING:
    from lightning.pytorch.utilities.types import OptimizerLRScheduler
    from torch import nn

type LRSchedule = Literal["constant", "cosine"]


def build_flow_optimizer(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.0,
) -> AdamW:
    """Build fused AdamW with weight decay excluded from biases and 1D params."""
    if weight_decay < 0.0:
        msg = f"weight_decay must be non-negative, got {weight_decay}"
        raise ValueError(msg)
    if weight_decay == 0.0:
        return AdamW(model.parameters(), lr=lr, weight_decay=0.0, fused=True)

    decay_params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and p.ndim > 1 and not name.endswith(".bias")
    ]
    nodecay_params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and (p.ndim <= 1 or name.endswith(".bias"))
    ]
    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if nodecay_params:
        param_groups.append({"params": nodecay_params, "weight_decay": 0.0})
    return AdamW(param_groups, lr=lr, fused=True)


def validate_optim_hparams(
    *,
    dropout: float,
    weight_decay: float,
    lr_schedule: str,
    lr_warmup_steps: int,
    lr_min_ratio: float,
) -> None:
    """Validate Flow regularisation and LR-schedule hyperparameters."""
    if not 0.0 <= dropout < 1.0:
        msg = f"dropout must be in [0, 1), got {dropout}"
        raise ValueError(msg)
    if weight_decay < 0.0:
        msg = f"weight_decay must be non-negative, got {weight_decay}"
        raise ValueError(msg)
    if lr_schedule not in {"constant", "cosine"}:
        msg = f"Unsupported lr_schedule: {lr_schedule!r}"
        raise ValueError(msg)
    if lr_warmup_steps < 0:
        msg = f"lr_warmup_steps must be non-negative, got {lr_warmup_steps}"
        raise ValueError(msg)
    if not 0.0 <= lr_min_ratio <= 1.0:
        msg = f"lr_min_ratio must be in [0, 1], got {lr_min_ratio}"
        raise ValueError(msg)


def resolve_total_steps(trainer: Any, *, default: int = 100_000) -> int:  # noqa: ANN401
    """Infer total training optimizer steps from a Lightning Trainer."""
    if trainer is None:
        return default
    max_steps = getattr(trainer, "max_steps", -1)
    if isinstance(max_steps, int) and max_steps > 0:
        return max_steps
    estimated = getattr(trainer, "estimated_stepping_batches", None)
    if (
        isinstance(estimated, (int, float))
        and math.isfinite(estimated)
        and estimated > 0
    ):
        return int(estimated)
    return default


def uses_compiled_grad_accumulation(
    *,
    compile_model: bool,
    trainer: Any,  # noqa: ANN401
) -> bool:
    """Return True when compiled training accumulates gradients across micro-batches."""
    return (
        compile_model
        and trainer is not None
        and int(getattr(trainer, "accumulate_grad_batches", 1)) > 1
    )


def preallocate_grad_buffers(model: nn.Module) -> None:
    """Allocate stable zeroed ``.grad`` tensors outside CUDAGraph capture."""
    for param in model.parameters():
        if param.requires_grad and param.grad is None:
            param.grad = torch.zeros_like(param)


def build_lr_scheduler(
    optimizer: AdamW,
    *,
    lr_schedule: LRSchedule = "constant",
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """Build step-level linear-warmup + constant/cosine decay LR scheduler."""
    if lr_schedule not in {"constant", "cosine"}:
        msg = f"Unsupported lr_schedule: {lr_schedule!r}"
        raise ValueError(msg)
    if warmup_steps < 0:
        msg = f"lr_warmup_steps must be non-negative, got {warmup_steps}"
        raise ValueError(msg)
    if not 0.0 <= min_lr_ratio <= 1.0:
        msg = f"lr_min_ratio must be in [0, 1], got {min_lr_ratio}"
        raise ValueError(msg)

    decay_steps = max(1, total_steps - warmup_steps)

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        if lr_schedule == "constant":
            return 1.0
        progress = min(1.0, max(0.0, (current_step - warmup_steps) / decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


def configure_flow_optimizers(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.0,
    lr_schedule: LRSchedule = "constant",
    lr_warmup_steps: int = 0,
    lr_min_ratio: float = 0.01,
    total_steps: int = 100_000,
) -> OptimizerLRScheduler:
    """Configure AdamW and optional step-interval LR scheduler for Lightning."""
    optimizer = build_flow_optimizer(model, lr=lr, weight_decay=weight_decay)
    if lr_schedule == "constant" and lr_warmup_steps == 0:
        return optimizer
    scheduler = build_lr_scheduler(
        optimizer,
        lr_schedule=lr_schedule,
        total_steps=total_steps,
        warmup_steps=lr_warmup_steps,
        min_lr_ratio=lr_min_ratio,
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,
        },
    }


__all__ = [
    "LRSchedule",
    "build_flow_optimizer",
    "build_lr_scheduler",
    "configure_flow_optimizers",
    "preallocate_grad_buffers",
    "resolve_total_steps",
    "uses_compiled_grad_accumulation",
    "validate_optim_hparams",
]
