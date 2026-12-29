from __future__ import annotations

import types
import unittest
from typing import Any, cast

import torch
from torchfont import CodepointData, ElementType, FontRef, GlyphRef, Outline

from flowvecfont.common.alignment import (
    alignment_loss,
    encode_alignment_groups,
    extract_node_alignment_groups,
)
from flowvecfont.common.nodes import outline_to_nodes
from flowvecfont.flow.cls.data import get_collate_fn
from flowvecfont.flow.cls.lit_module import LitFlow as ClsLitFlow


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


if __name__ == "__main__":
    unittest.main()
