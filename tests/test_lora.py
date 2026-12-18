from __future__ import annotations

import unittest

import torch
from torch import nn

from flowvecfont.lora import (
    ATTN_TARGET_SUFFIXES,
    inject_lora,
    load_lora_state_dict,
    lora_parameters,
    lora_state_dict,
    set_lora_enabled,
)
from flowvecfont.str_lora import _swap_params, _update_ema


class _ToyAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])


class _ToyModel(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.character_embedding = nn.Embedding(10, dim)
        self.attn1 = _ToyAttn(dim)
        self.head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cid: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-mutable-override]
        h = x + self.character_embedding(cid)
        q = self.attn1.to_q(h)
        k = self.attn1.to_k(h)
        v = self.attn1.to_v(h)
        out = self.attn1.to_out[0](q + k + v)
        return self.head(out)


class TestLoRA(unittest.TestCase):
    def test_zero_init_and_grad_isolation(self) -> None:
        torch.manual_seed(0)
        model = _ToyModel(16)
        x = torch.randn(4, 16)
        cid = torch.tensor([0, 1, 2, 3])
        with torch.no_grad():
            base_out = model(x, cid)

        replaced = inject_lora(
            model, target_suffixes=ATTN_TARGET_SUFFIXES, rank=4, alpha=8.0
        )
        self.assertEqual(len(replaced), 4)
        with torch.no_grad():
            init_out = model(x, cid)
        self.assertTrue(torch.allclose(base_out, init_out, atol=1e-6))

        # Backprop: only LoRA parameters receive gradients
        out = model(x, cid)
        out.pow(2).mean().backward()
        self.assertIsNone(model.character_embedding.weight.grad)
        self.assertIsNone(model.head.weight.grad)
        params = lora_parameters(model)
        self.assertEqual(len(params), 8)
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)
        )

        # Update lora_b so output diverges, then toggle enabled flag
        with torch.no_grad():
            for p in params:
                p.add_(0.1)
            adapted_out = model(x, cid)
        self.assertFalse(torch.allclose(base_out, adapted_out, atol=1e-4))

        set_lora_enabled(model, enabled=False)
        with torch.no_grad():
            disabled_out = model(x, cid)
        self.assertTrue(torch.allclose(base_out, disabled_out, atol=1e-6))
        set_lora_enabled(model, enabled=True)

        # State dict round-trip
        saved = lora_state_dict(model)
        model2 = _ToyModel(16)
        model2.load_state_dict(
            {
                k.replace(".base.", "."): v
                for k, v in model.state_dict().items()
                if ".lora_" not in k
            }
        )
        inject_lora(model2, target_suffixes=ATTN_TARGET_SUFFIXES, rank=4, alpha=8.0)
        load_lora_state_dict(model2, saved)
        with torch.no_grad():
            reloaded_out = model2(x, cid)
        self.assertTrue(torch.allclose(adapted_out, reloaded_out, atol=1e-6))

    def test_ema_update_and_swap(self) -> None:
        p = nn.Parameter(torch.ones(4))
        ema = [torch.zeros(4)]
        _update_ema(ema, [p], decay=0.98, step=1)
        self.assertGreater(float(ema[0].mean()), 0.0)
        self.assertLess(float(ema[0].mean()), 1.0)

        ema_val = ema[0].clone()
        _swap_params([p], ema)
        self.assertTrue(torch.allclose(p, ema_val))
        self.assertTrue(torch.allclose(ema[0], torch.ones(4)))
        _swap_params([p], ema)
        self.assertTrue(torch.allclose(p, torch.ones(4)))
        self.assertTrue(torch.allclose(ema[0], ema_val))


if __name__ == "__main__":
    unittest.main()
