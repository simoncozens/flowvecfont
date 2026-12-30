from __future__ import annotations

import types
import unittest
from pathlib import Path
from typing import Any, cast

import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torchfont import CodepointData, ElementType, FontRef, GlyphRef, Outline

from flowvecfont.common.alignment import (
    alignment_loss,
    encode_alignment_groups,
    extract_node_alignment_groups,
)
from flowvecfont.common.nodes import outline_to_nodes
from flowvecfont.common.optim import (
    build_flow_optimizer,
    build_lr_scheduler,
    preallocate_grad_buffers,
    resolve_total_steps,
    uses_compiled_grad_accumulation,
)
from flowvecfont.flow.cls.cli import (
    _FIT_RESUME_OVERRIDE_KEYS as CLS_RESUME_KEYS,
)
from flowvecfont.flow.cls.data import get_collate_fn
from flowvecfont.flow.cls.lit_module import LitFlow as ClsLitFlow
from flowvecfont.flow.style_ref.cli import (
    _FIT_RESUME_OVERRIDE_KEYS as STR_RESUME_KEYS,
)
from flowvecfont.flow.style_ref.lit_module import LitFlow as StrLitFlow


def _make_rect_outline(
    x0: float = 0.1,
    y0: float = 0.0,
    x1: float = 0.5,
    y1: float = 0.7,
    *,
    slant_tan: float = 0.0,
) -> Outline:
    corners = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
    slanted = [(x + y * slant_tan, y) for x, y in corners]
    elems = [
        (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, slanted[0][0], slanted[0][1])),
        (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, slanted[1][0], slanted[1][1])),
        (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, slanted[2][0], slanted[2][1])),
        (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, slanted[3][0], slanted[3][1])),
        (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, slanted[0][0], slanted[0][1])),
        (ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        (ElementType.END, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
    ]
    return Outline(
        torch.tensor([e.value for e, _ in elems], dtype=torch.long),
        torch.tensor([list(c) for _, c in elems], dtype=torch.float32),
    )


def _tiny_cls_model(
    *,
    representation: str = "node",
    align_loss_weight: float = 0.5,
    align_min_t: float = 0.0,
) -> ClsLitFlow:
    vae_cfg: dict[str, object] = {
        "d_model": 32,
        "nhead": 2,
        "dim_feedforward": 64,
        "num_layers": 2,
        "max_len": 16,
        "num_latent_tokens": 4,
        "latent_dim": 8,
    }
    if representation != "legacy_svg":
        vae_cfg["representation"] = representation
    return ClsLitFlow(
        vae_checkpoint=vae_cfg,
        d_model=32,
        nhead=2,
        dim_feedforward=64,
        num_layers=2,
        num_fonts=5,
        num_characters=7,
        compile_model=False,
        align_loss_weight=align_loss_weight,
        align_min_t=align_min_t,
    )


class TestClsNodeAndAlignment(unittest.TestCase):
    def test_extract_node_alignment_groups_upright_and_italic(self) -> None:
        # Slanted italic rectangle (-12 deg -> tan(theta) > 0)
        slant_deg = -12.0
        tan_t = float(torch.tan(torch.deg2rad(torch.tensor(-slant_deg))).item())
        nodes = outline_to_nodes(_make_rect_outline(slant_tan=tan_t))
        groups = extract_node_alignment_groups(nodes, slant_deg=slant_deg)
        # 4 corners: 2 X' groups ([0, 1] and [2, 3]), 2 Y groups ([0, 3] and [1, 2])
        self.assertEqual(groups.x_groups, [[0, 1], [2, 3]])
        self.assertEqual(groups.y_groups, [[0, 3], [1, 2]])

        xg, yg = encode_alignment_groups(groups, 16)
        coords = torch.zeros((1, 16, 6), dtype=torch.float32)
        coords[0, : nodes.num_elements] = nodes.coords
        tan_tensor = torch.tensor([groups.tan_theta], dtype=torch.float32)
        zero_loss = alignment_loss(
            coords, xg.unsqueeze(0), yg.unsqueeze(0), tan_tensor, xy_offset=0
        )
        self.assertAlmostEqual(float(zero_loss.item()), 0.0, places=6)

        # Perturbing handle channels (2:6) must not affect node on-curve alignment loss
        coords_h = coords.clone()
        coords_h[:, :, 2:6] += 0.5
        still_zero = alignment_loss(
            coords_h, xg.unsqueeze(0), yg.unsqueeze(0), tan_tensor, xy_offset=0
        )
        self.assertAlmostEqual(float(still_zero.item()), 0.0, places=6)

        # Perturbing an on-curve X coordinate produces positive loss
        coords_bad = coords.clone()
        coords_bad[0, 1, 0] += 0.05
        pos_loss = alignment_loss(
            coords_bad, xg.unsqueeze(0), yg.unsqueeze(0), tan_tensor, xy_offset=0
        )
        self.assertGreater(float(pos_loss.item()), 0.0)

    def test_cls_node_collate_and_train_val_steps(self) -> None:
        rect = _make_rect_outline()
        ref = GlyphRef(FontRef("fake.ttf", 0), 1)
        s_cond = CodepointData(
            ref=ref,
            location={},
            codepoint=ord("A"),
            font_idx=1,
            character_idx=2,
            weight=400.0,
            width=100.0,
            slant=0.0,
            italic=0.0,
            optical_size=None,
            data=rect,
        )
        s_uncond = CodepointData(
            ref=ref,
            location={},
            codepoint=ord("A"),
            font_idx=-1,
            character_idx=-1,
            weight=400.0,
            width=100.0,
            slant=0.0,
            italic=0.0,
            optical_size=None,
            data=rect,
        )
        collate = get_collate_fn(max_len=16, representation="node")
        batch = collate([s_cond, s_uncond])
        self.assertEqual(len(batch), 7)
        types_b, coords_b, font_ids, char_ids, xg, yg, _tan = batch
        self.assertEqual(tuple(types_b.shape), (2, 16))
        self.assertEqual(tuple(coords_b.shape), (2, 16, 6))
        self.assertEqual(font_ids.tolist(), [1, -1])
        self.assertEqual(char_ids.tolist(), [2, -1])
        # Conditioned sample has alignment groups; uncond sample has none
        self.assertGreater(int(xg[0].max().item()), 0)
        self.assertGreater(int(yg[0].max().item()), 0)
        self.assertEqual(int(xg[1].max().item()), 0)
        self.assertEqual(int(yg[1].max().item()), 0)

        model = _tiny_cls_model(representation="node", align_loss_weight=0.5)
        self.assertEqual(model.representation, "node")
        loss = model.training_step(batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        # Flow model gets gradients; frozen VAE does not
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.model.parameters()
            )
        )
        self.assertTrue(all(p.grad is None for p in model.vae.parameters()))

        model.eval()
        val_batch = collate([s_cond, s_cond])
        with torch.no_grad():
            val_out = model.validation_step(val_batch, 0)
        self.assertIsNotNone(val_out)
        assert val_out is not None  # noqa: S101
        self.assertIn("logits", val_out)

    def test_cls_legacy_svg_and_cfg_min_sigma_and_mismatch_guard(self) -> None:
        legacy = _tiny_cls_model(representation="legacy_svg", align_loss_weight=0.0)
        self.assertEqual(legacy.representation, "svg")

        # cfg_min_sigma=1.0 disables CFG completely -> matches guidance_scale=1.0
        fids = torch.tensor([0, 1], dtype=torch.long)
        cids = torch.tensor([2, 3], dtype=torch.long)
        g1 = torch.Generator().manual_seed(99)
        g2 = torch.Generator().manual_seed(99)
        z_no_cfg = legacy.sample_latents(
            fids, cids, num_inference_steps=4, guidance_scale=1.0, generator=g1
        )
        z_min1 = legacy.sample_latents(
            fids,
            cids,
            num_inference_steps=4,
            guidance_scale=3.0,
            cfg_min_sigma=1.0,
            generator=g2,
        )
        self.assertTrue(torch.allclose(z_no_cfg, z_min1, atol=1e-5))

        # Representation mismatch guard between VAE and DataModule
        node_model = _tiny_cls_model(representation="node")
        fake_trainer = types.SimpleNamespace(
            datamodule=types.SimpleNamespace(representation="svg")
        )
        node_model._trainer = cast("Any", fake_trainer)  # noqa: SLF001
        with self.assertRaises(ValueError):
            node_model.on_fit_start()

    def test_optimizer_weight_decay_and_lr_scheduler(self) -> None:
        net = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8), nn.Linear(8, 4))
        opt_zero = build_flow_optimizer(net, lr=1e-4, weight_decay=0.0)
        self.assertEqual(len(opt_zero.param_groups), 1)
        self.assertEqual(opt_zero.param_groups[0]["weight_decay"], 0.0)

        opt_wd = build_flow_optimizer(net, lr=1e-4, weight_decay=0.02)
        self.assertEqual(len(opt_wd.param_groups), 2)
        decay_group, nodecay_group = opt_wd.param_groups
        self.assertAlmostEqual(decay_group["weight_decay"], 0.02)
        self.assertEqual(nodecay_group["weight_decay"], 0.0)
        # Two Linear weights (2D) decay; LayerNorm weight + 3 biases (1D) do not
        self.assertEqual(len(decay_group["params"]), 2)
        self.assertEqual(len(nodecay_group["params"]), 4)
        self.assertTrue(all(p.ndim > 1 for p in decay_group["params"]))

        sched = build_lr_scheduler(
            opt_wd,
            lr_schedule="cosine",
            total_steps=100,
            warmup_steps=10,
            min_lr_ratio=0.1,
        )
        self.assertAlmostEqual(float(sched.get_last_lr()[0]), 1e-4 * 0.1, places=9)
        for _ in range(9):
            opt_wd.step()
            sched.step()
        self.assertAlmostEqual(float(sched.get_last_lr()[0]), 1e-4, places=9)
        opt_wd.step()
        sched.step()  # step 10: start of cosine decay
        self.assertAlmostEqual(float(sched.get_last_lr()[0]), 1e-4, places=9)
        for _ in range(45):  # step 55: midpoint of 90-step decay
            opt_wd.step()
            sched.step()
        self.assertAlmostEqual(float(sched.get_last_lr()[0]), 1e-4 * 0.55, places=8)
        for _ in range(45):  # step 100: end of decay
            opt_wd.step()
            sched.step()
        self.assertAlmostEqual(float(sched.get_last_lr()[0]), 1e-4 * 0.1, places=9)
        for _ in range(20):  # beyond total_steps stays clamped
            opt_wd.step()
            sched.step()
        self.assertAlmostEqual(float(sched.get_last_lr()[0]), 1e-4 * 0.1, places=9)

        opt_const = build_flow_optimizer(net, lr=2e-4, weight_decay=0.0)
        sched_const = build_lr_scheduler(
            opt_const,
            lr_schedule="constant",
            total_steps=50,
            warmup_steps=4,
        )
        self.assertAlmostEqual(
            float(sched_const.get_last_lr()[0]), 2e-4 * 0.25, places=9
        )
        for _ in range(10):
            opt_const.step()
            sched_const.step()
        self.assertAlmostEqual(float(sched_const.get_last_lr()[0]), 2e-4, places=9)

        self.assertEqual(resolve_total_steps(None, default=123), 123)
        self.assertEqual(
            resolve_total_steps(types.SimpleNamespace(max_steps=400_000)),
            400_000,
        )
        self.assertEqual(
            resolve_total_steps(
                types.SimpleNamespace(max_steps=-1, estimated_stepping_batches=5_000)
            ),
            5_000,
        )
        self.assertEqual(
            resolve_total_steps(
                types.SimpleNamespace(
                    max_steps=-1, estimated_stepping_batches=float("inf")
                ),
                default=999,
            ),
            999,
        )

    def test_cls_and_str_regularization_and_cosine_config(self) -> None:
        vae_cfg: dict[str, object] = {
            "d_model": 32,
            "nhead": 2,
            "dim_feedforward": 64,
            "num_layers": 2,
            "max_len": 16,
            "num_latent_tokens": 4,
            "latent_dim": 8,
            "representation": "node",
        }
        cls_default = ClsLitFlow(
            vae_checkpoint=vae_cfg,
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=2,
            num_fonts=5,
            num_characters=7,
            compile_model=False,
        )
        self.assertIsInstance(cls_default.configure_optimizers(), AdamW)

        cls_dropout = 0.1
        cls_reg = ClsLitFlow(
            vae_checkpoint=vae_cfg,
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=2,
            num_fonts=5,
            num_characters=7,
            dropout=cls_dropout,
            lr=1e-4,
            weight_decay=0.01,
            lr_schedule="cosine",
            lr_warmup_steps=10,
            lr_min_ratio=0.05,
            compile_model=False,
        )
        cls_reg._trainer = cast("Any", types.SimpleNamespace(max_steps=100))  # noqa: SLF001
        self.assertTrue(
            any(
                isinstance(m, nn.Dropout) and m.p == cls_dropout
                for m in cls_reg.model.modules()
            )
        )
        cls_opt_cfg = cls_reg.configure_optimizers()
        self.assertIsInstance(cls_opt_cfg, dict)
        cls_opt_dict = cast("dict[str, Any]", cls_opt_cfg)
        self.assertIsInstance(cls_opt_dict["optimizer"], AdamW)
        self.assertEqual(len(cls_opt_dict["optimizer"].param_groups), 2)
        self.assertIsInstance(cls_opt_dict["lr_scheduler"]["scheduler"], LambdaLR)
        self.assertEqual(cls_opt_dict["lr_scheduler"]["interval"], "step")

        str_dropout = 0.15
        str_reg = StrLitFlow(
            vae_checkpoint=vae_cfg,
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=2,
            num_references=2,
            num_characters=7,
            dropout=str_dropout,
            lr=1e-4,
            weight_decay=0.01,
            lr_schedule="cosine",
            lr_warmup_steps=10,
            lr_min_ratio=0.05,
            compile_model=False,
        )
        str_reg._trainer = cast("Any", types.SimpleNamespace(max_steps=100))  # noqa: SLF001
        self.assertTrue(
            any(
                isinstance(m, nn.Dropout) and m.p == str_dropout
                for m in str_reg.model.modules()
            )
        )
        str_opt_cfg = str_reg.configure_optimizers()
        self.assertIsInstance(str_opt_cfg, dict)

        with self.assertRaises(ValueError):
            ClsLitFlow(
                vae_checkpoint=vae_cfg,
                d_model=32,
                nhead=3,
                dim_feedforward=64,
                num_layers=2,
                num_fonts=5,
                num_characters=7,
                compile_model=False,
            )
        with self.assertRaises(ValueError):
            ClsLitFlow(
                vae_checkpoint=vae_cfg,
                d_model=32,
                nhead=2,
                dim_feedforward=64,
                num_layers=2,
                num_fonts=5,
                num_characters=7,
                dropout=1.0,
                compile_model=False,
            )

    def test_lgc_large_config_and_resume_keys(self) -> None:
        cfg_path = (
            Path(__file__).resolve().parents[1] / "configs" / "cls_node_lgc_large.yaml"
        )
        cfg = yaml.safe_load(cfg_path.read_text())
        model_cfg = cfg["model"]
        self.assertEqual(model_cfg["d_model"], 1024)
        self.assertEqual(model_cfg["nhead"], 16)
        self.assertEqual(model_cfg["dim_feedforward"], 4096)
        self.assertEqual(model_cfg["num_layers"], 24)
        self.assertEqual(model_cfg["d_model"] % model_cfg["nhead"], 0)
        self.assertEqual(model_cfg["dropout"], 0.1)
        self.assertEqual(model_cfg["weight_decay"], 0.01)
        self.assertEqual(model_cfg["lr_schedule"], "cosine")
        self.assertEqual(cfg["data"]["codepoints"], "LGC_ALL")
        self.assertEqual(cfg["data"]["representation"], "node")

        for key in (
            "dropout",
            "weight_decay",
            "lr_schedule",
            "lr_warmup_steps",
            "lr_min_ratio",
        ):
            self.assertIn(key, CLS_RESUME_KEYS)
            self.assertIn(key, STR_RESUME_KEYS)

    def test_compiled_grad_accumulation_buffers_and_zero_grad(self) -> None:
        model = _tiny_cls_model(representation="node")
        model.compile_model = True
        model._trainer = cast(  # noqa: SLF001
            "Any", types.SimpleNamespace(accumulate_grad_batches=2)
        )
        self.assertTrue(
            uses_compiled_grad_accumulation(
                compile_model=True, trainer=model._trainer  # noqa: SLF001
            )
        )
        self.assertFalse(
            uses_compiled_grad_accumulation(
                compile_model=False, trainer=model._trainer  # noqa: SLF001
            )
        )
        self.assertFalse(
            uses_compiled_grad_accumulation(
                compile_model=True,
                trainer=types.SimpleNamespace(accumulate_grad_batches=1),
            )
        )

        # Preallocates stable .grad buffers for trainable model params only
        self.assertTrue(all(p.grad is None for p in model.model.parameters()))
        model.on_train_start()
        grad_ptrs = {
            name: p.grad.data_ptr()
            for name, p in model.model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        self.assertEqual(
            len(grad_ptrs),
            sum(1 for p in model.model.parameters() if p.requires_grad),
        )
        self.assertTrue(all(p.grad is None for p in model.vae.parameters()))

        # Calling optimizer_zero_grad preserves buffer identity (set_to_none=False)
        opt = cast("AdamW", model.configure_optimizers())
        for p in model.model.parameters():
            if p.grad is not None:
                p.grad.fill_(1.0)
        model.optimizer_zero_grad(0, 0, opt)
        for name, p in model.model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad)
                assert p.grad is not None  # noqa: S101
                self.assertEqual(p.grad.data_ptr(), grad_ptrs[name])
                self.assertEqual(float(p.grad.abs().sum().item()), 0.0)

        # With accumulate_grad_batches=1, optimizer_zero_grad uses set_to_none=True
        model._trainer = cast(  # noqa: SLF001
            "Any", types.SimpleNamespace(accumulate_grad_batches=1)
        )
        model.optimizer_zero_grad(0, 0, opt)
        self.assertTrue(all(p.grad is None for p in model.model.parameters()))

        # preallocate_grad_buffers is idempotent
        preallocate_grad_buffers(model.model)
        first_ptrs = [
            p.grad.data_ptr()
            for p in model.model.parameters()
            if p.grad is not None
        ]
        preallocate_grad_buffers(model.model)
        second_ptrs = [
            p.grad.data_ptr()
            for p in model.model.parameters()
            if p.grad is not None
        ]
        self.assertEqual(first_ptrs, second_ptrs)


if __name__ == "__main__":
    unittest.main()
