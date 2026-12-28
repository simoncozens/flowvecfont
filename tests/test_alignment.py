from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch
import torchfont.transforms as T
from torchfont import CodepointData, ElementType, FontRef, GlyphRef, Outline
from torchfont.datasets import CodepointDataset

from flowvecfont.common.alignment import (
    alignment_loss,
    encode_alignment_groups,
    extract_alignment_groups,
    measure_alignment_gap,
    measure_axis_segment_drift,
    measure_matched_alignment_gap,
    scaled_slant_deg,
    slant_to_tan_theta,
)
from flowvecfont.flow.style_ref.cli import FlowCLI
from flowvecfont.flow.style_ref.data import (
    AlignmentPreservingAffine,
    GoogleFontsDataModule,
)
from flowvecfont.flow.style_ref.lit_module import LitFlow as StrLitFlow

_FONTS_ROOT = Path("third_party/google/fonts")


def _make_e_outline(*, slant_deg: float = 0.0) -> Outline:
    """Build a synthetic capital 'E' outline, optionally slanted by slant_deg.

    Geometry (upright):
      - Outer left stem:  x = 0.1
      - Inner stem wall:  x = 0.2 (top/bottom crossbar joins at y = 0.5, 0.3, 0.6, 0.1)
      - Middle arm tip:   x = 0.5 (y = 0.3..0.5)
      - Top/bottom tips:  x = 0.6 (y = 0.6..0.7 and 0.0..0.1)
    """
    pts = [
        (0.1, 0.0),  # 0: MOVE_TO bottom-left
        (0.1, 0.7),  # 1: LINE_TO top-left
        (0.6, 0.7),  # 2: LINE_TO top-right outer
        (0.6, 0.6),  # 3: LINE_TO top-right inner
        (0.2, 0.6),  # 4: LINE_TO inner stem top-bar join
        (0.2, 0.45),  # 5: LINE_TO inner stem mid-bar top join
        (0.5, 0.45),  # 6: LINE_TO mid-bar top-right
        (0.5, 0.35),  # 7: LINE_TO mid-bar bot-right
        (0.2, 0.35),  # 8: LINE_TO inner stem mid-bar bot join
        (0.2, 0.1),  # 9: LINE_TO inner stem bot-bar join
        (0.6, 0.1),  # 10: LINE_TO bot-right inner
        (0.6, 0.0),  # 11: LINE_TO bot-right outer
        (0.1, 0.0),  # 12: LINE_TO close back to start
    ]
    tan_theta = slant_to_tan_theta(slant_deg)
    types = [ElementType.MOVE_TO.value] + [ElementType.LINE_TO.value] * (len(pts) - 1)
    types.extend([ElementType.CLOSE.value, ElementType.END.value])
    coords = torch.zeros((len(types), 6), dtype=torch.float32)
    for i, (x, y) in enumerate(pts):
        coords[i, 4] = x + y * tan_theta
        coords[i, 5] = y
    return Outline(torch.tensor(types, dtype=torch.long), coords)


class TestAlignmentGroupsAndLoss(unittest.TestCase):
    def test_upright_e_finds_expected_x_and_y_groups(self) -> None:
        outline = _make_e_outline(slant_deg=0.0)
        groups = extract_alignment_groups(outline, slant_deg=0.0, tol=1e-4)

        self.assertEqual(groups.tan_theta, 0.0)
        self.assertEqual(
            groups.x_groups,
            [
                [0, 1, 12],  # left stem edge (x=0.1)
                [4, 5, 8, 9],  # inner stem & crossbar joins (x=0.2)
                [6, 7],  # middle arm tip (x=0.5)
                [2, 3, 10, 11],  # top & bottom arm tips (x=0.6)
            ],
        )
        self.assertEqual(
            groups.y_groups,
            [
                [0, 11, 12],  # baseline (y=0.0)
                [9, 10],  # bottom bar top (y=0.1)
                [7, 8],  # middle bar bottom (y=0.35)
                [5, 6],  # middle bar top (y=0.45)
                [3, 4],  # top bar bottom (y=0.6)
                [1, 2],  # cap height (y=0.7)
            ],
        )

    def test_italic_e_deslanting_recovers_exact_same_groups(self) -> None:
        slant_deg = -12.0  # OpenType convention: negative = right-leaning italic
        upright = _make_e_outline(slant_deg=0.0)
        italic = _make_e_outline(slant_deg=slant_deg)

        g_upright = extract_alignment_groups(upright, slant_deg=0.0, tol=1e-4)
        g_italic_deslanted = extract_alignment_groups(
            italic, slant_deg=slant_deg, tol=1e-4
        )
        g_italic_raw = extract_alignment_groups(italic, slant_deg=0.0, tol=1e-4)

        self.assertAlmostEqual(
            g_italic_deslanted.tan_theta, math.tan(math.radians(12.0)), places=6
        )
        self.assertEqual(g_italic_deslanted.x_groups, g_upright.x_groups)
        self.assertEqual(g_italic_deslanted.y_groups, g_upright.y_groups)
        # Without deslanting, slanted stems no longer share raw X coordinates
        self.assertEqual(g_italic_raw.x_groups, [[0, 12]])

    def test_off_curve_handles_are_excluded(self) -> None:
        # Two CURVE_TO segments whose off-curve handles share x=0.5,
        # while their on-curve endpoints do NOT share x=0.5.
        types = torch.tensor(
            [
                ElementType.MOVE_TO.value,
                ElementType.CURVE_TO.value,
                ElementType.CURVE_TO.value,
                ElementType.CLOSE.value,
                ElementType.END.value,
            ],
            dtype=torch.long,
        )
        coords = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
                [0.5, 0.2, 0.5, 0.4, 0.3, 0.5],
                [0.5, 0.6, 0.5, 0.8, 0.7, 0.9],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        groups = extract_alignment_groups(Outline(types, coords), tol=1e-4)
        self.assertEqual(groups.x_groups, [])
        self.assertEqual(groups.y_groups, [])

    def test_anisotropic_scale_preserves_italic_alignments(self) -> None:
        slant_deg = -14.0
        italic = _make_e_outline(slant_deg=slant_deg)
        expected = extract_alignment_groups(italic, slant_deg=slant_deg, tol=1e-4)

        dummy_ref = GlyphRef(FontRef("dummy.ttf", 0), 1)
        sample = CodepointData(
            data=italic,
            ref=dummy_ref,
            location={},
            codepoint=ord("E"),
            font_idx=0,
            character_idx=0,
            weight=400.0,
            width=100.0,
            italic=1.0,
            slant=slant_deg,
            optical_size=None,
        )
        scaled = AlignmentPreservingAffine._apply_one(  # noqa: SLF001
            sample, sx=1.15, sy=0.85, tx=0.04, ty=-0.03
        )
        self.assertIsNotNone(scaled.slant)
        self.assertAlmostEqual(
            cast("float", scaled.slant),
            cast("float", scaled_slant_deg(slant_deg, 1.15, 0.85)),
            places=6,
        )
        actual = extract_alignment_groups(scaled.data, slant_deg=scaled.slant, tol=1e-4)
        self.assertEqual(actual.x_groups, expected.x_groups)
        self.assertEqual(actual.y_groups, expected.y_groups)

    def test_real_italic_and_upright_google_fonts(self) -> None:
        if not (_FONTS_ROOT / "ofl/afacad").exists():
            self.skipTest("Google Fonts submodule not present")
        pipe = T.Compose(
            [
                T.LoadGlyph(location="default"),
                T.RemoveOverlaps(),
                T.QuadToCubic(merge_curves=True),
                T.NormalizeWinding(),
                T.NormalizeSubpathStartPoints(),
                T.NormalizeSubpathOrder(),
            ]
        )
        ds = CodepointDataset(
            root=str(_FONTS_ROOT),
            patterns=("ofl/afacad/*.ttf",),
            codepoints=[ord("H"), ord("E")],
            transform=pipe,
        )
        checked_h = False
        checked_e = False
        for i in range(len(ds)):
            sample = ds[i]
            if "Italic" not in sample.ref.font.path:
                continue
            groups = extract_alignment_groups(sample.data, slant_deg=sample.slant)
            raw = extract_alignment_groups(sample.data, slant_deg=0.0)
            if sample.codepoint == ord("H"):
                # 4 vertical stem edges recovered only with deslanting
                self.assertEqual(len(groups.x_groups), 4)
                self.assertEqual(len(raw.x_groups), 1)
                checked_h = True
            elif sample.codepoint == ord("E"):
                # Inner stem [4,5,8,9] and outer bar ends [2,3,10,11] aligned
                self.assertEqual(len(groups.x_groups), 4)
                self.assertEqual(len(raw.x_groups), 1)
                checked_e = True
        self.assertTrue(checked_h and checked_e)

    def test_alignment_loss_exact_values_translation_and_slant(self) -> None:
        max_len = 16
        slant_deg = -12.0
        outline = _make_e_outline(slant_deg=slant_deg)
        groups = extract_alignment_groups(outline, slant_deg=slant_deg, tol=1e-4)
        xg, yg = encode_alignment_groups(groups, max_len)

        coords = torch.zeros((1, max_len, 6), dtype=torch.float32)
        coords[0, : outline.num_elements] = outline.coords
        tan_t = torch.tensor([groups.tan_theta], dtype=torch.float32)

        # Zero loss on exact aligned outline
        loss_exact = alignment_loss(
            coords, xg.unsqueeze(0), yg.unsqueeze(0), tan_t
        )
        self.assertAlmostEqual(float(loss_exact.item()), 0.0, places=7)

        # Translation invariance
        shifted = coords.clone()
        shifted[:, :, 4] += 0.25
        shifted[:, :, 5] -= 0.15
        loss_shifted = alignment_loss(
            shifted, xg.unsqueeze(0), yg.unsqueeze(0), tan_t
        )
        self.assertAlmostEqual(float(loss_shifted.item()), 0.0, places=7)

        # Analytical value check (per-point normalized SmoothL1, beta=0.02):
        # _make_e_outline has 13 x-memberships + 13 y-memberships = 26 total.
        # 1) Linear Huber regime: perturb index 6 (in 2-point x-group [6, 7])
        #    by +0.2 in x -> residuals are ±0.1 (>= beta=0.02), so each point
        #    contributes 0.1 - 0.02/2 = 0.09 -> mean = (2 * 0.09) / 26.
        perturbed = coords.clone()
        perturbed[0, 6, 4] += 0.2
        loss_p = alignment_loss(
            perturbed, xg.unsqueeze(0), yg.unsqueeze(0), tan_t, huber_beta=0.02
        )
        self.assertAlmostEqual(float(loss_p.item()), (2.0 * 0.09) / 26.0, places=6)

        # 2) Quadratic Huber regime: perturb index 6 by +0.01 in x ->
        #    residuals are ±0.005 (< beta=0.02), each contributes
        #    0.5 * 0.005^2 / 0.02 = 0.000625 -> mean = (2 * 0.000625) / 26.
        perturbed_small = coords.clone()
        perturbed_small[0, 6, 4] += 0.01
        loss_small = alignment_loss(
            perturbed_small,
            xg.unsqueeze(0),
            yg.unsqueeze(0),
            tan_t,
            huber_beta=0.02,
        )
        self.assertAlmostEqual(
            float(loss_small.item()), (2.0 * 0.000625) / 26.0, places=7
        )

        # Moving a point along the italic slope preserves x' (only Y group changes)
        # Verify on a single 2-point x-only group:
        xg_only = torch.zeros((1, 4), dtype=torch.long)
        xg_only[0, 0] = 1
        xg_only[0, 1] = 1
        yg_none = torch.zeros((1, 4), dtype=torch.long)
        c2 = torch.zeros((1, 4, 6), dtype=torch.float32)
        dy = 0.5
        c2[0, 0, 4] = 0.1
        c2[0, 0, 5] = 0.0
        c2[0, 1, 4] = 0.1 + dy * groups.tan_theta
        c2[0, 1, 5] = dy
        self.assertAlmostEqual(
            float(alignment_loss(c2, xg_only, yg_none, tan_t).item()),
            0.0,
            places=7,
        )

    def test_alignment_loss_point_norm_sigma_norm_and_zero_group_exclusion(
        self,
    ) -> None:
        # 1) Point-count invariance: 1 group vs 4 identical groups have equal loss.
        xg_1 = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
        xg_4 = torch.tensor([[1, 1, 2, 2, 3, 3, 4, 4]], dtype=torch.long)
        yg_0 = torch.zeros_like(xg_1)
        coords = torch.zeros((1, 8, 6), dtype=torch.float32)
        for g in range(4):
            coords[0, 2 * g, 4] = 0.10
            coords[0, 2 * g + 1, 4] = 0.12
        tan_t = torch.zeros(1)
        loss_1 = alignment_loss(coords, xg_1, yg_0, tan_t)
        loss_4 = alignment_loss(coords, xg_4, yg_0, tan_t)
        self.assertAlmostEqual(float(loss_1.item()), float(loss_4.item()), places=7)

        # 2) Sigma normalization: doubling both residual and sigma preserves loss,
        #    while sigma < sigma_floor clamps to sigma_floor.
        c_small = coords.clone()
        c_small[0, 1, 4] = 0.11  # delta = 0.01 at sigma = 0.10
        c_large = coords.clone()
        c_large[0, 1, 4] = 0.12  # delta = 0.02 at sigma = 0.20
        l_s1 = alignment_loss(
            c_small, xg_1, yg_0, tan_t, sigma=torch.tensor([0.10]), sigma_floor=0.05
        )
        l_s2 = alignment_loss(
            c_large, xg_1, yg_0, tan_t, sigma=torch.tensor([0.20]), sigma_floor=0.05
        )
        self.assertAlmostEqual(float(l_s1.item()), float(l_s2.item()), places=7)

        l_floor_a = alignment_loss(
            c_small, xg_1, yg_0, tan_t, sigma=torch.tensor([0.01]), sigma_floor=0.05
        )
        l_floor_b = alignment_loss(
            c_small, xg_1, yg_0, tan_t, sigma=torch.tensor([0.05]), sigma_floor=0.05
        )
        self.assertAlmostEqual(
            float(l_floor_a.item()), float(l_floor_b.item()), places=7
        )

        # 3) Zero-group samples do not dilute the batch mean.
        xg_batch = torch.cat([xg_1, torch.zeros_like(xg_1)], dim=0)
        yg_batch = torch.zeros_like(xg_batch)
        coords_batch = coords.expand(2, -1, -1).clone()
        loss_batch = alignment_loss(coords_batch, xg_batch, yg_batch, torch.zeros(2))
        self.assertAlmostEqual(
            float(loss_batch.item()), float(loss_1.item()), places=7
        )

    def test_measure_alignment_gap_exact_shifted_and_perturbed(self) -> None:
        slant_deg = -12.0
        gt = _make_e_outline(slant_deg=slant_deg)

        # Identical outline -> zero span and zero GT error
        exact = measure_alignment_gap(gt, gt, slant_deg=slant_deg, tol=1e-4)
        self.assertEqual(exact.num_x_groups, 4)
        self.assertEqual(exact.num_y_groups, 6)
        self.assertAlmostEqual(cast("float", exact.max_span_em), 0.0, places=6)
        self.assertAlmostEqual(cast("float", exact.max_gt_err_em), 0.0, places=6)

        # Uniform shift in Y by +0.005 EM (5 units @ 1000 UPEM):
        # internal span stays ~0, but GT error catches the drift.
        shifted_coords = gt.coords.clone()
        shifted_coords[:, 5] += 0.005
        shifted_coords[:, 4] += 0.005 * slant_to_tan_theta(slant_deg)
        shifted = measure_alignment_gap(
            gt, Outline(gt.types.clone(), shifted_coords), slant_deg=slant_deg, tol=1e-4
        )
        self.assertAlmostEqual(cast("float", shifted.max_span_em), 0.0, places=6)
        self.assertAlmostEqual(cast("float", shifted.max_gt_err_em), 0.005, places=6)

        # Perturb one point (idx 6, in x-group [6,7] and y-group [5,6])
        pert_coords = gt.coords.clone()
        pert_coords[6, 4] += 0.003  # +3 units @ 1000 UPEM in x'
        pert_coords[6, 5] -= 0.004  # -4 units @ 1000 UPEM in y
        pert = measure_alignment_gap(
            gt, Outline(gt.types.clone(), pert_coords), slant_deg=slant_deg, tol=1e-4
        )
        # Note x' = x - y * tan(theta), so delta_y also shifts x'
        expected_x_span = abs(0.003 - (-0.004) * slant_to_tan_theta(slant_deg))
        self.assertAlmostEqual(
            cast("float", pert.x_max_span_em), expected_x_span, places=6
        )
        self.assertAlmostEqual(cast("float", pert.y_max_span_em), 0.004, places=6)
        self.assertAlmostEqual(
            cast("float", pert.max_span_em), max(expected_x_span, 0.004), places=6
        )

    def test_measure_matched_alignment_gap_handles_extra_points(self) -> None:
        slant_deg = -12.0
        gt = _make_e_outline(slant_deg=slant_deg)
        # Insert an extra LINE_TO point mid-contour so element indices shift,
        # and perturb the former index 6 (now index 7) by +0.004 in x.
        extra_type = torch.tensor([ElementType.LINE_TO.value], dtype=torch.long)
        extra_x = 0.1 + 0.35 * slant_to_tan_theta(slant_deg)
        extra_coord = torch.tensor([[0.0, 0.0, 0.0, 0.0, extra_x, 0.35]])
        pred_types = torch.cat([gt.types[:1], extra_type, gt.types[1:]])
        pred_coords = torch.cat([gt.coords[:1], extra_coord, gt.coords[1:]], dim=0)
        pred_coords[7, 4] += 0.004
        pred = Outline(pred_types, pred_coords)

        matched = measure_matched_alignment_gap(
            gt, pred, slant_deg=slant_deg, tol=1e-4, match_radius=0.05
        )
        self.assertEqual(matched.num_x_groups, 4)
        self.assertEqual(matched.num_y_groups, 6)
        self.assertAlmostEqual(cast("float", matched.x_max_span_em), 0.004, places=6)
        self.assertAlmostEqual(cast("float", matched.y_max_span_em), 0.0, places=6)

    def test_measure_axis_segment_drift_upright_italic_and_perturbed(self) -> None:
        slant_deg = -12.0
        gt_italic = _make_e_outline(slant_deg=slant_deg)
        clean = measure_axis_segment_drift(gt_italic, slant_deg=slant_deg)
        self.assertGreater(clean.num_v_segs, 0)
        self.assertGreater(clean.num_h_segs, 0)
        self.assertAlmostEqual(cast("float", clean.max_drift_em), 0.0, places=6)
        self.assertAlmostEqual(cast("float", clean.exact_frac), 1.0, places=6)

        # Tilt the left stem top point (index 1) by +0.005 em in x
        wobbly_coords = gt_italic.coords.clone()
        wobbly_coords[1, 4] += 0.005
        wobbly = measure_axis_segment_drift(
            Outline(gt_italic.types.clone(), wobbly_coords), slant_deg=slant_deg
        )
        self.assertAlmostEqual(cast("float", wobbly.max_drift_em), 0.005, places=6)
        self.assertLess(cast("float", wobbly.exact_frac), 1.0)

    def test_litflow_accepts_stringified_vae_checkpoint_dict(self) -> None:
        lit = StrLitFlow(
            vae_checkpoint=(
                "{'d_model': 32, 'nhead': 2, 'dim_feedforward': 64, "
                "'num_layers': 1, 'max_len': 16, 'num_latent_tokens': 4, "
                "'latent_dim': 8}"
            ),
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=1,
            num_references=2,
            num_characters=10,
            compile_model=False,
        )
        self.assertEqual(lit.vae.d_model, 32)
        self.assertIsInstance(lit.hparams["vae_checkpoint"], dict)

    def test_sample_mask_and_litflow_gradient_isolation(self) -> None:
        max_len = 16
        lit = StrLitFlow(
            vae_checkpoint={
                "d_model": 32,
                "nhead": 2,
                "dim_feedforward": 64,
                "num_layers": 1,
                "max_len": max_len,
                "num_latent_tokens": 4,
                "latent_dim": 8,
            },
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=1,
            num_references=2,
            num_characters=10,
            compile_model=False,
            align_loss_weight=2.0,
            align_min_t=0.0,  # force alignment loss active on every conditional sample
        )
        outline = _make_e_outline(slant_deg=-10.0)
        groups = extract_alignment_groups(outline, slant_deg=-10.0, tol=1e-4)
        xg, yg = encode_alignment_groups(groups, max_len)

        batch_size = 2
        types = torch.full(
            (batch_size, 3, max_len), ElementType.PAD.value, dtype=torch.long
        )
        coords = torch.zeros((batch_size, 3, max_len, 6), dtype=torch.float32)
        for b in range(batch_size):
            for role in range(3):
                types[b, role, : outline.num_elements] = outline.types
                coords[b, role, : outline.num_elements] = outline.coords
        char_ids = torch.tensor([1, 2], dtype=torch.long)
        x_gids = xg.unsqueeze(0).expand(batch_size, -1).clone()
        y_gids = yg.unsqueeze(0).expand(batch_size, -1).clone()
        tan_t = torch.full((batch_size,), groups.tan_theta, dtype=torch.float32)

        lit.train()
        loss = lit.training_step((types, coords, char_ids, x_gids, y_gids, tan_t), 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        # Flow model gets gradients; frozen VAE receives zero weight gradients
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in lit.model.parameters()
            )
        )
        self.assertTrue(all(p.grad is None for p in lit.vae.parameters()))

        # Validation step: batch_idx=0 samples and returns visualization dict;
        # batch_idx>0 only computes val losses and returns None.
        lit.eval()
        with torch.no_grad():
            val_out_0 = lit.validation_step(
                (types, coords, char_ids, x_gids, y_gids, tan_t), 0
            )
            val_out_1 = lit.validation_step(
                (types, coords, char_ids, x_gids, y_gids, tan_t), 1
            )
        self.assertIsNotNone(val_out_0)
        if val_out_0 is None:
            self.fail("Expected validation_step(batch, 0) to return a dict")
        self.assertEqual(
            set(val_out_0.keys()),
            {"logits", "predicted_coords", "types", "coords"},
        )
        self.assertEqual(val_out_0["types"].shape, (batch_size, max_len))
        self.assertEqual(val_out_0["predicted_coords"].shape, (batch_size, max_len, 6))
        self.assertIsNone(val_out_1)

    def test_type_match_gate_blocks_mismatched_and_matches_compiled_path(self) -> None:
        max_len = 16
        lit = StrLitFlow(
            vae_checkpoint={
                "d_model": 32,
                "nhead": 2,
                "dim_feedforward": 64,
                "num_layers": 1,
                "max_len": max_len,
                "num_latent_tokens": 4,
                "latent_dim": 8,
            },
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=1,
            num_references=2,
            num_characters=10,
            compile_model=False,
            align_loss_weight=0.5,
            align_min_t=0.80,
        )
        outline = _make_e_outline(slant_deg=0.0)
        groups = extract_alignment_groups(outline, slant_deg=0.0, tol=1e-4)
        xg, yg = encode_alignment_groups(groups, max_len)

        batch_size = 2
        target_types = torch.full(
            (batch_size, max_len), ElementType.PAD.value, dtype=torch.long
        )
        target_types[:, : outline.num_elements] = outline.types
        x_gids = xg.unsqueeze(0).expand(batch_size, -1).clone()
        y_gids = yg.unsqueeze(0).expand(batch_size, -1).clone()
        tan_t = torch.zeros(batch_size)
        char_ids = torch.tensor([1, 2], dtype=torch.long)
        sigma = torch.tensor([[[0.10]], [[0.15]]], dtype=torch.float32)
        noisy = torch.zeros((batch_size, 4, 8), dtype=torch.float32)

        # Stub decoder: linear coords from z0_hat, controllable logits
        num_types = len(ElementType)
        stub_logits = torch.zeros((batch_size, max_len, num_types))
        for b in range(batch_size):
            for i in range(max_len):
                stub_logits[b, i, int(target_types[b, i])] = 10.0
        # Corrupt sample 1 at aligned index 6 (LINE_TO -> CLOSE)
        stub_logits[1, 6, :] = 0.0
        stub_logits[1, 6, ElementType.CLOSE.value] = 10.0

        class _StubDecoder(torch.nn.Module):
            def __init__(self, logits_tensor: torch.Tensor) -> None:
                super().__init__()
                self.logits_tensor = logits_tensor

            def forward(
                self, z: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                bsz = z.size(0)
                coords = torch.zeros(
                    (bsz, max_len, 6), device=z.device, dtype=z.dtype
                )
                # Drive x-coord of index 6 from z[:, 0, 0] so grad flows cleanly
                coords[:, 6, 4] = z[:, 0, 0]
                return self.logits_tensor[:bsz].to(z.device), coords

        lit.vae.decoder = _StubDecoder(stub_logits)  # type: ignore[assignment]

        # Sample 0 passes type gate; sample 1 is gated out.
        v_pred = torch.ones((batch_size, 4, 8), requires_grad=True)
        loss_eager = lit._compute_alignment_loss(  # noqa: SLF001
            noisy, sigma, v_pred, target_types, char_ids, x_gids, y_gids, tan_t
        )
        self.assertGreater(float(loss_eager.item()), 0.0)
        grad = torch.autograd.grad(loss_eager, v_pred)[0]
        self.assertGreater(float(grad[0].abs().sum().item()), 0.0)
        self.assertEqual(float(grad[1].abs().sum().item()), 0.0)

        # Compiled fixed-shape path must match eager path identically
        lit.compile_model = True
        loss_compiled = lit._compute_alignment_loss(  # noqa: SLF001
            noisy, sigma, v_pred, target_types, char_ids, x_gids, y_gids, tan_t
        )
        self.assertAlmostEqual(
            float(loss_eager.item()), float(loss_compiled.item()), places=7
        )

        # When ALL samples fail the type gate, loss is 0 and grad is 0
        all_bad_logits = stub_logits.clone()
        all_bad_logits[0, 6, :] = 0.0
        all_bad_logits[0, 6, ElementType.CLOSE.value] = 10.0
        lit.vae.decoder = _StubDecoder(all_bad_logits)  # type: ignore[assignment]
        loss_none = lit._compute_alignment_loss(  # noqa: SLF001
            noisy, sigma, v_pred, target_types, char_ids, x_gids, y_gids, tan_t
        )
        self.assertEqual(float(loss_none.item()), 0.0)
        grad_none = torch.autograd.grad(loss_none, v_pred)[0]
        self.assertEqual(float(grad_none.abs().sum().item()), 0.0)

    def test_sample_latents_cfg_min_sigma(self) -> None:
        torch.manual_seed(0)
        lit = StrLitFlow(
            vae_checkpoint={
                "d_model": 32,
                "nhead": 2,
                "dim_feedforward": 64,
                "num_layers": 1,
                "max_len": 16,
                "num_latent_tokens": 4,
                "latent_dim": 8,
            },
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            num_layers=1,
            num_references=2,
            num_characters=10,
            compile_model=False,
        )
        # Non-zero AdaLN gates & output projection so cond and uncond differ
        with torch.no_grad():
            lit.model.projection.weight.normal_(std=0.1)
            lit.model.norm_out.linear.weight.normal_(std=0.1)
        lit.eval()

        style_refs = torch.randn(2, 2, 4, 8)
        char_ids = torch.tensor([1, 2], dtype=torch.long)

        # cfg_min_sigma=1.0 disables CFG everywhere -> matches guidance_scale=1.0
        no_cfg = lit.sample_latents(
            style_refs,
            char_ids,
            num_inference_steps=5,
            guidance_scale=1.0,
            cfg_min_sigma=0.0,
            generator=torch.Generator().manual_seed(42),
        )
        min_sigma_1 = lit.sample_latents(
            style_refs,
            char_ids,
            num_inference_steps=5,
            guidance_scale=3.0,
            cfg_min_sigma=1.0,
            generator=torch.Generator().manual_seed(42),
        )
        self.assertTrue(torch.allclose(no_cfg, min_sigma_1, atol=1e-5))

        # cfg_min_sigma=0.5 applies CFG only on high-sigma steps (differs from both)
        full_cfg = lit.sample_latents(
            style_refs,
            char_ids,
            num_inference_steps=5,
            guidance_scale=3.0,
            cfg_min_sigma=0.0,
            generator=torch.Generator().manual_seed(42),
        )
        partial_cfg = lit.sample_latents(
            style_refs,
            char_ids,
            num_inference_steps=5,
            guidance_scale=3.0,
            cfg_min_sigma=0.5,
            generator=torch.Generator().manual_seed(42),
        )
        self.assertFalse(torch.allclose(full_cfg, partial_cfg, atol=1e-4))
        self.assertFalse(torch.allclose(no_cfg, partial_cfg, atol=1e-4))

    def test_flow_cli_preserves_align_loss_weight_on_fit_resume(self) -> None:
        captured: dict[str, object] = {}

        class _InspectCLI(FlowCLI):
            def instantiate_classes(self) -> None:
                m = self.config["fit"]["model"]
                captured["align_loss_weight"] = m.align_loss_weight
                captured["align_min_t"] = m.align_min_t
                captured["align_huber_beta"] = m.align_huber_beta
                captured["align_sigma_floor"] = m.align_sigma_floor
                captured["d_model"] = m.d_model
                captured["max_steps"] = self.config["fit"]["trainer"].max_steps

            def after_instantiate_classes(self) -> None:
                return

            def _run_subcommand(self, subcommand: str) -> None:  # noqa: ARG002
                return

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "fake.ckpt"
            # Simulate an older 1M-step checkpoint saved before align_huber_beta /
            # align_sigma_floor existed, with the old weight=25.0 and min_t=0.75.
            torch.save(
                {
                    "hyper_parameters": {
                        "vae_checkpoint": {
                            "d_model": 32,
                            "nhead": 2,
                            "dim_feedforward": 64,
                            "num_layers": 1,
                            "max_len": 16,
                            "num_latent_tokens": 4,
                            "latent_dim": 8,
                        },
                        "d_model": 64,
                        "nhead": 4,
                        "dim_feedforward": 128,
                        "num_layers": 2,
                        "lr": 1e-4,
                        "num_train_timesteps": 1000,
                        "align_loss_weight": 25.0,
                        "align_min_t": 0.75,
                        "num_references": 4,
                        "num_characters": 86,
                    }
                },
                ckpt_path,
            )
            _InspectCLI(
                StrLitFlow,
                GoogleFontsDataModule,
                auto_configure_optimizers=False,
                args=[
                    "fit",
                    "--trainer.max_steps",
                    "2000000",
                    "--model.d_model",
                    "64",
                    "--model.nhead",
                    "4",
                    "--model.dim_feedforward",
                    "128",
                    "--model.num_layers",
                    "2",
                    "--model.align_loss_weight",
                    "0.5",
                    "--model.align_min_t",
                    "0.80",
                    "--model.align_huber_beta",
                    "0.02",
                    "--model.align_sigma_floor",
                    "0.05",
                    "--ckpt_path",
                    str(ckpt_path),
                ],
            )
        self.assertEqual(captured["align_loss_weight"], 0.5)
        self.assertEqual(captured["align_min_t"], 0.80)
        self.assertEqual(captured["align_huber_beta"], 0.02)
        self.assertEqual(captured["align_sigma_floor"], 0.05)
        self.assertEqual(captured["d_model"], 64)
        self.assertEqual(captured["max_steps"], 2_000_000)


if __name__ == "__main__":
    unittest.main()
