from __future__ import annotations

import math
import unittest

import torch
from torchfont import ElementType, Outline
from torchfont.nn import OutlineLoss

from flowvecfont.common.evaluation import outlines_from_tensors
from flowvecfont.common.geometry import (
    contour_signed_areas,
    measure_contour_closure,
    measure_g1_continuity,
)
from flowvecfont.common.nodes import (
    NodeOutline,
    NodeOutlineEmbedding,
    NodeOutlineLoss,
    NodeType,
    active_node_coord_mask,
    nodes_to_outline,
    outline_to_nodes,
)
from flowvecfont.vae.data import get_collate_fn, get_transform
from flowvecfont.vae.lit_module import LitVAE


def _make_outline(
    elements: list[tuple[ElementType, tuple[float, float, float, float, float, float]]],
) -> Outline:
    types = torch.tensor(
        [e.value for e, _ in elements] + [ElementType.END.value], dtype=torch.long
    )
    coords = torch.tensor(
        [list(c) for _, c in elements] + [[0.0] * 6], dtype=torch.float32
    )
    return Outline(types, coords)


def _d_shape_outline() -> Outline:
    """Capital D-like outer contour: straight left stem + smooth top/bottom bowls."""
    # (0,0) -> (0,1) [LINE] -> (0.4,1) [LINE] -> cubic bow to (0.4,0) -> (0,0) [LINE]
    return _make_outline(
        [
            (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
            (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 0.4, 1.0)),
            (ElementType.CURVE_TO, (0.7, 1.0, 0.9, 0.8, 0.9, 0.5)),
            (ElementType.CURVE_TO, (0.9, 0.2, 0.7, 0.0, 0.4, 0.0)),
            (ElementType.LINE_TO, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            (ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        ]
    )


def _circle_outline(r: float = 0.4) -> Outline:
    k = 0.5522847498 * r
    cx, cy = 0.5, 0.5
    pts = [(cx - r, cy), (cx, cy + r), (cx + r, cy), (cx, cy - r)]
    handles = [
        ((cx - r, cy + k), (cx - k, cy + r)),
        ((cx + k, cy + r), (cx + r, cy + k)),
        ((cx + r, cy - k), (cx + k, cy - r)),
        ((cx - k, cy - r), (cx - r, cy - k)),
    ]
    elems: list[tuple[ElementType, tuple[float, float, float, float, float, float]]] = [
        (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, pts[0][0], pts[0][1]))
    ]
    for i in range(4):
        c1, c2 = handles[i]
        end = pts[(i + 1) % 4]
        elems.append(
            (ElementType.CURVE_TO, (c1[0], c1[1], c2[0], c2[1], end[0], end[1]))
        )
    elems.append((ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    return _make_outline(elems)


class NodeCodecTests(unittest.TestCase):
    def test_d_shape_types_and_lossless_roundtrip(self) -> None:
        gt = _d_shape_outline()
        nodes = outline_to_nodes(gt)
        # 5 nodes + CLOSE + END = 7 tokens (vs 8 in SVG)
        self.assertEqual(nodes.num_elements, 7)
        expected_types = [
            NodeType.CORNER_LINE.value,  # (0,0): line-in, line-out
            NodeType.CORNER_LINE.value,  # (0,1): line-in, line-out
            NodeType.SMOOTH_CURVE.value,  # (0.4,1): horiz line-in -> curve-out
            NodeType.SMOOTH_CURVE.value,  # (0.9,0.5): curve-in -> curve-out smooth
            NodeType.SMOOTH_LINE.value,  # (0.4,0): horiz curve-in -> horiz line-out
            NodeType.CLOSE.value,
            NodeType.END.value,
        ]
        self.assertEqual(nodes.types.tolist(), expected_types)

        rebuilt = nodes_to_outline(nodes, enforce_g1=False)
        self.assertEqual(rebuilt.types.tolist(), gt.types.tolist())
        self.assertTrue(torch.allclose(rebuilt.coords, gt.coords, atol=1e-6))

        closure = measure_contour_closure(rebuilt)
        self.assertAlmostEqual(closure.max_gap_em or 0.0, 0.0, places=7)

    def test_g1_projection_heals_noisy_smooth_joins(self) -> None:
        # Perturb all handle coordinates on both a circle (CC) and D-shape (LC/CC/CL)
        for gt in (_circle_outline(), _d_shape_outline()):
            nodes = outline_to_nodes(gt)
            noisy_coords = nodes.coords.clone()
            gen = torch.Generator().manual_seed(42)
            # Add significant 20-unit noise to handle channels (2:6)
            noisy_coords[:, 2:6] += 0.02 * torch.randn(
                noisy_coords[:, 2:6].shape, generator=gen
            )
            noisy = NodeOutline(nodes.types, noisy_coords)

            raw_out = nodes_to_outline(noisy, enforce_g1=False)
            proj_out = nodes_to_outline(noisy, enforce_g1=True)

            raw_g1 = measure_g1_continuity(raw_out)
            proj_g1 = measure_g1_continuity(proj_out)
            self.assertGreater(raw_g1.kink_frac or 0.0, 0.0)
            self.assertAlmostEqual(proj_g1.kink_frac or 0.0, 0.0, places=6)
            self.assertAlmostEqual(proj_g1.near_smooth_max_deg or 0.0, 0.0, places=4)
            # Closure is exact even under arbitrary coordinate noise
            self.assertAlmostEqual(
                measure_contour_closure(proj_out).max_gap_em or 0.0, 0.0, places=7
            )

    def test_single_node_teardrop_and_multi_contour_roundtrip(self) -> None:
        teardrop = _make_outline(
            [
                (ElementType.MOVE_TO, (0.0, 0.0, 0.0, 0.0, 0.5, 0.0)),
                (ElementType.CURVE_TO, (0.9, 0.4, 0.1, 0.4, 0.5, 0.0)),
                (ElementType.CLOSE, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            ]
        )
        nodes = outline_to_nodes(teardrop)
        self.assertEqual(nodes.num_elements, 3)  # 1 node + CLOSE + END
        rebuilt = nodes_to_outline(nodes, enforce_g1=False)
        self.assertTrue(torch.allclose(rebuilt.coords, teardrop.coords, atol=1e-6))
        self.assertAlmostEqual(
            contour_signed_areas(rebuilt)[0],
            contour_signed_areas(teardrop)[0],
            places=6,
        )

    def test_active_coord_mask_wrap_around_and_loss_isolation(self) -> None:
        # Contour 1: [CORNER_LINE, CORNER_CURVE, CLOSE]
        #   - node 0 has prev=node 1 (CURVE) -> h_in ACTIVE, h_out INACTIVE
        #   - node 1 has prev=node 0 (LINE)  -> h_in INACTIVE, h_out ACTIVE
        # Contour 2: [CORNER_LINE, CORNER_LINE, CLOSE, END, PAD]
        types = torch.tensor(
            [
                [
                    NodeType.CORNER_LINE.value,
                    NodeType.CORNER_CURVE.value,
                    NodeType.CLOSE.value,
                    NodeType.CORNER_LINE.value,
                    NodeType.CORNER_LINE.value,
                    NodeType.CLOSE.value,
                    NodeType.END.value,
                    NodeType.PAD.value,
                ]
            ],
            dtype=torch.long,
        )
        mask = active_node_coord_mask(types)[0]
        # Node 0: xy=T, h_in=T (wrapped from node 1!), h_out=F
        self.assertEqual(mask[0].tolist(), [True, True, True, True, False, False])
        # Node 1: xy=T, h_in=F, h_out=T
        self.assertEqual(mask[1].tolist(), [True, True, False, False, True, True])
        # CLOSE: all False
        self.assertEqual(mask[2].tolist(), [False] * 6)
        # Contour 2 nodes: xy=T, handles=F
        self.assertEqual(mask[3].tolist(), [True, True, False, False, False, False])
        self.assertEqual(mask[4].tolist(), [True, True, False, False, False, False])
        # CLOSE, END, PAD: all False
        self.assertEqual(mask[5].tolist(), [False] * 6)
        self.assertEqual(mask[6].tolist(), [False] * 6)
        self.assertEqual(mask[7].tolist(), [False] * 6)

        # Verify embedding zeros out PAD tokens and inactive coordinates
        emb = NodeOutlineEmbedding(16)
        coords = torch.randn(1, 8, 6)
        out = emb(types, coords)
        self.assertTrue(torch.allclose(out[0, 7], torch.zeros(16)))
        coords_mod = coords.clone()
        coords_mod[0, 0, 4:6] += 100.0  # inactive h_out on node 0
        self.assertTrue(torch.allclose(emb(types, coords), emb(types, coords_mod)))

        # Verify loss assigns zero gradient to inactive coordinate slots
        loss_fn = NodeOutlineLoss(coordinate_loss="l1")
        logits = torch.zeros(1, 8, len(NodeType), requires_grad=True)
        pred = torch.zeros(1, 8, 6, requires_grad=True)
        loss = loss_fn(logits, pred, types, coords).mean()
        loss.backward()
        assert pred.grad is not None  # noqa: S101
        self.assertAlmostEqual(float(pred.grad[0, 0, 4:6].abs().max()), 0.0)
        self.assertGreater(float(pred.grad[0, 0, 2:4].abs().sum()), 0.0)
        self.assertAlmostEqual(float(pred.grad[0, 7].abs().max()), 0.0)

    def test_max_len_truncates_on_contour_boundary(self) -> None:
        two_circles = _make_outline(
            [
                (ElementType(t), tuple(c))
                for t, c in zip(
                    _circle_outline().types.tolist()[:-1],
                    _circle_outline().coords.tolist()[:-1],
                    strict=True,
                )
            ]
            * 2
        )
        # One circle needs 4 nodes + CLOSE = 5 tokens; + END = 6.
        # Two circles need 10 + END = 11. max_len=8 should keep exactly 1 contour.
        nodes = outline_to_nodes(two_circles, max_len=8)
        self.assertEqual(nodes.num_elements, 6)
        self.assertEqual(nodes.types[-2].item(), NodeType.CLOSE.value)
        self.assertEqual(nodes.types[-1].item(), NodeType.END.value)
        self.assertEqual(math.isfinite(float(nodes.coords.sum())), True)

    def test_lit_vae_node_train_and_val_step(self) -> None:
        lit = LitVAE(
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=2,
            max_len=16,
            num_latent_tokens=4,
            latent_dim=8,
            representation="node",
            compile_model=False,
        )
        gt_d = _d_shape_outline()
        gt_c = _circle_outline()
        node_d = outline_to_nodes(gt_d, max_len=16)
        node_c = outline_to_nodes(gt_c, max_len=16)

        types = torch.full((2, 16), NodeType.PAD.value, dtype=torch.long)
        coords = torch.zeros((2, 16, 6), dtype=torch.float32)
        types[0, : node_d.num_elements] = node_d.types
        coords[0, : node_d.num_elements] = node_d.coords
        types[1, : node_c.num_elements] = node_c.types
        coords[1, : node_c.num_elements] = node_c.coords

        loss = lit.training_step((types, coords), 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        lit.eval()
        with torch.no_grad():
            val_out = lit.validation_step((types, coords), 0)
        self.assertIn("logits", val_out)
        decoded = outlines_from_tensors(
            val_out["types"], val_out["coords"], representation="node"
        )
        self.assertEqual(len(decoded), 2)
        # Ensure node data transform and collate helpers construct cleanly
        _ = get_transform("train", 16, representation="node")
        _ = get_transform("eval", 16, representation="node")
        _ = get_collate_fn(16, representation="node")

    def test_node_outline_loss_matches_torchfont_sum_scale(self) -> None:
        # 4-node all-cubic contour + CLOSE + END + 2 PAD: every node has all 6
        # coord slots active, matching CURVE_TO in torchfont.nn.OutlineLoss.
        node_types = torch.tensor(
            [
                [
                    NodeType.SMOOTH_CURVE.value,
                    NodeType.SMOOTH_CURVE.value,
                    NodeType.SMOOTH_CURVE.value,
                    NodeType.SMOOTH_CURVE.value,
                    NodeType.CLOSE.value,
                    NodeType.END.value,
                    NodeType.PAD.value,
                    NodeType.PAD.value,
                ]
            ],
            dtype=torch.long,
        )
        svg_types = torch.tensor(
            [
                [
                    ElementType.CURVE_TO.value,
                    ElementType.CURVE_TO.value,
                    ElementType.CURVE_TO.value,
                    ElementType.CURVE_TO.value,
                    ElementType.CLOSE.value,
                    ElementType.END.value,
                    ElementType.PAD.value,
                    ElementType.PAD.value,
                ]
            ],
            dtype=torch.long,
        )
        gen = torch.Generator().manual_seed(7)
        target_coords = torch.randn((1, 8, 6), generator=gen)
        pred_coords = torch.randn((1, 8, 6), generator=gen)
        # Uniform zero logits give identical CE = log(7) on every non-PAD token
        logits = torch.zeros((1, 8, 7))

        node_loss = NodeOutlineLoss(
            coordinate_loss="l1",
            type_weight=1.0,
            coordinate_weight=3.0,
            reduction="none",
        )(logits, pred_coords, node_types, target_coords)
        svg_loss = OutlineLoss(
            coordinate_loss="l1",
            type_weight=1.0,
            coordinate_weight=3.0,
            reduction="none",
        )(logits, pred_coords, svg_types, target_coords)

        self.assertTrue(torch.allclose(node_loss, svg_loss, atol=1e-5))
        # Sanity check: 6 non-pad tokens * log(7) + 3 * sum(|err| over 24 scalars) > 20
        self.assertGreater(float(node_loss.item()), 20.0)


if __name__ == "__main__":
    unittest.main()
