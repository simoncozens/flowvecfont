from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ATTN_TARGET_SUFFIXES = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
)
FF_TARGET_SUFFIXES = (
    "ff.net.0.proj",
    "ff.net.2",
)


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            msg = f"LoRA rank must be positive, got {rank}"
            raise ValueError(msg)
        self.base = base
        self.base.requires_grad_(requires_grad=False)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.enabled = True
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        self.lora_a = nn.Parameter(
            torch.empty((rank, base.in_features), device=device, dtype=torch.float32)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base.out_features, rank), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        out = self.base(x)
        if not self.enabled:
            return out
        dropped = self.dropout(x).to(dtype=self.lora_a.dtype)
        delta = torch.nn.functional.linear(
            torch.nn.functional.linear(dropped, self.lora_a),
            self.lora_b,
        )
        return out + (delta * self.scaling).to(dtype=out.dtype)


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def inject_lora(
    model: nn.Module,
    *,
    target_suffixes: Iterable[str] = ATTN_TARGET_SUFFIXES,
    rank: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> list[str]:
    model.requires_grad_(requires_grad=False)
    suffixes = tuple(target_suffixes)
    matched: list[tuple[str, nn.Linear]] = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and any(name == s or name.endswith(f".{s}") for s in suffixes)
    ]
    replaced: list[str] = []
    for name, linear in matched:
        wrapper = LoRALinear(linear, rank=rank, alpha=alpha, dropout=dropout)
        _set_submodule(model, name, wrapper)
        replaced.append(name)
    return replaced


def iter_lora_modules(model: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, module in iter_lora_modules(model):
        params.extend((module.lora_a, module.lora_b))
    return params


def set_lora_enabled(model: nn.Module, *, enabled: bool) -> None:
    for _, module in iter_lora_modules(model):
        module.enabled = enabled


def lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    state: dict[str, Tensor] = {}
    for name, module in iter_lora_modules(model):
        state[f"{name}.lora_a"] = module.lora_a.detach().cpu().clone()
        state[f"{name}.lora_b"] = module.lora_b.detach().cpu().clone()
    return state


def load_lora_state_dict(model: nn.Module, state: dict[str, Tensor]) -> None:
    expected: set[str] = set()
    for name, module in iter_lora_modules(model):
        key_a = f"{name}.lora_a"
        key_b = f"{name}.lora_b"
        expected.add(key_a)
        expected.add(key_b)
        if key_a not in state or key_b not in state:
            msg = f"Missing LoRA weights for {name}"
            raise KeyError(msg)
        with torch.no_grad():
            module.lora_a.copy_(state[key_a].to(device=module.lora_a.device))
            module.lora_b.copy_(state[key_b].to(device=module.lora_b.device))
    unexpected = set(state) - expected
    if unexpected:
        msg = f"Unexpected LoRA keys: {sorted(unexpected)[:5]}"
        raise KeyError(msg)
