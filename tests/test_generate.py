from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import torch
from fontTools.ufoLib.glifLib import readGlyphFromString
from torchfont import ElementType, Outline

from flowvecfont.generate import (
    _choose_style_refs,
    build_font_tasks,
    default_glyph_name,
    outline_to_svg_path,
    parse_codepoint,
    render_clean_svg,
    render_comparison_svg,
    render_glif,
)

if TYPE_CHECKING:
    from torchfont.datasets import CodepointDataset


def _sample_square_and_curve_outline() -> Outline:
    types = torch.tensor(
        [
            ElementType.MOVE_TO.value,
            ElementType.LINE_TO.value,
            ElementType.CURVE_TO.value,
            ElementType.QUAD_TO.value,
            ElementType.CLOSE.value,
            ElementType.END.value,
            ElementType.PAD.value,
        ],
        dtype=torch.long,
    )
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
            [0.6, 0.2, 0.6, 0.5, 0.5, 0.7],
            [0.3, 0.8, 0.0, 0.0, 0.1, 0.7],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    return Outline(types, coords)


class _DummyReadGlyph:
    name: str | None = None
    width: int | None = None
    unicodes: list[int]


class TestGenerate(unittest.TestCase):
    def test_parse_codepoint(self) -> None:
        self.assertEqual(parse_codepoint("U+20B9"), 0x20B9)
        self.assertEqual(parse_codepoint("0x20b9"), 0x20B9)
        self.assertEqual(parse_codepoint("20B9"), 0x20B9)
        self.assertEqual(parse_codepoint("₹"), 0x20B9)
        self.assertEqual(default_glyph_name(0x20B9), "uni20B9")
        self.assertEqual(default_glyph_name(0x1F600), "u1F600")

    def test_svg_and_comparison_export(self) -> None:
        outline = _sample_square_and_curve_outline()
        path_d, stats = outline_to_svg_path(outline, scale=1000.0, flip_y=True)
        self.assertTrue(stats.valid)
        self.assertEqual(stats.num_contours, 1)
        self.assertEqual(stats.num_elements, 5)
        self.assertIn("M 100 0", path_d)
        self.assertIn("L 500 0", path_d)
        self.assertIn("C 600 -200 600 -500 500 -700", path_d)
        self.assertIn("Q 300 -800 100 -700", path_d)
        self.assertTrue(path_d.endswith("Z"))

        svg, _ = render_clean_svg(outline, upem=1000, title="Test & <Font>")
        root = ET.fromstring(svg)  # noqa: S314
        self.assertTrue(root.tag.endswith("svg"))

        comp = render_comparison_svg(outline, outline, upem=1000, title="Comp")
        comp_root = ET.fromstring(comp)  # noqa: S314
        self.assertTrue(comp_root.tag.endswith("svg"))

    def test_glif_roundtrip(self) -> None:
        outline = _sample_square_and_curve_outline()
        _, stats = outline_to_svg_path(outline, scale=1000.0, flip_y=True)
        xml = render_glif(
            outline,
            codepoint=0x20B9,
            glyph_name="uni20B9",
            upem=1000,
            stats=stats,
        )
        glyph = _DummyReadGlyph()
        readGlyphFromString(xml, glyph)
        self.assertEqual(glyph.name, "uni20B9")
        self.assertEqual(glyph.unicodes, [0x20B9])
        self.assertEqual(glyph.width, 700)

    def test_unclosed_and_nonfinite_outline(self) -> None:
        types = torch.tensor(
            [
                ElementType.MOVE_TO.value,
                ElementType.LINE_TO.value,
                ElementType.LINE_TO.value,
                ElementType.MOVE_TO.value,
                ElementType.LINE_TO.value,
            ],
            dtype=torch.long,
        )
        coords = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.1, 0.1],
                [0.0, 0.0, 0.0, 0.0, float("nan"), 0.2],
                [0.0, 0.0, 0.0, 0.0, 0.4, 0.2],
                [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
                [0.0, 0.0, 0.0, 0.0, 0.6, 0.6],
            ],
            dtype=torch.float32,
        )
        outline = Outline(types, coords)
        _, stats = outline_to_svg_path(outline, scale=1000.0, flip_y=True)
        self.assertTrue(stats.valid)
        self.assertEqual(stats.num_contours, 2)
        xml = render_glif(
            outline,
            codepoint=0x20B9,
            glyph_name="uni20B9",
            upem=1000,
            stats=stats,
        )
        glyph = _DummyReadGlyph()
        readGlyphFromString(xml, glyph)
        self.assertEqual(glyph.name, "uni20B9")

    def test_choose_style_refs_excludes_target_and_handles_small_fonts(self) -> None:
        char_targets = [10, 20, 30, 40, 50]
        refs = _choose_style_refs(
            [0, 1, 2, 3, 4],
            char_targets,
            target_char_idx=30,
            num_references=4,
            seed=123,
        )
        self.assertEqual(len(refs), 4)
        self.assertNotIn(2, refs)
        self.assertEqual(len(set(refs)), 4)

        # Font with only 2 glyphs (like Yarndings12Charted)
        small_refs = _choose_style_refs(
            [0, 1],
            char_targets,
            target_char_idx=30,
            num_references=4,
            seed=123,
        )
        self.assertEqual(len(small_refs), 4)
        self.assertTrue(set(small_refs).issubset({0, 1}))

        # Preferred characters prioritized and capped by max_preferred
        pref_refs = _choose_style_refs(
            [0, 1, 2, 3, 4],
            char_targets,
            target_char_idx=30,
            num_references=4,
            seed=123,
            preferred_char_indices=[999, 50, 10, 20],
            max_preferred=2,
        )
        self.assertEqual(pref_refs[:2], (4, 0))
        self.assertEqual(len(set(pref_refs)), 4)

    def test_build_font_tasks_uses_default_ref_codepoints(self) -> None:
        chars = list("aenoshHOR$£")
        num_chars = len(chars)
        num_fonts = 3
        font_classes = [
            SimpleNamespace(path=f"/fonts/font_{i}.ttf", face_index=0)
            for i in range(num_fonts)
        ]
        font_targets = torch.repeat_interleave(torch.arange(num_fonts), num_chars)
        character_targets = torch.arange(num_chars).repeat(num_fonts)
        dummy_ds = cast(
            "CodepointDataset",
            SimpleNamespace(
                font_classes=font_classes,
                character_classes=chars,
                font_targets=font_targets,
                character_targets=character_targets,
            ),
        )

        # Default (no --ref-chars): slots 0..1 come from lowercase pool (excluding 'a')
        tasks_1, _ = build_font_tasks(
            dummy_ds,
            fonts_root=Path("/fonts"),
            char_idx=0,
            mode="str",
            num_references=4,
            seed=7,
            font_filter="all",
        )
        tasks_2, _ = build_font_tasks(
            dummy_ds,
            fonts_root=Path("/fonts"),
            char_idx=0,
            mode="str",
            num_references=4,
            seed=7,
            font_filter="all",
        )
        self.assertEqual(
            [t.style_ref_chars for t in tasks_1],
            [t.style_ref_chars for t in tasks_2],
        )
        for task in tasks_1:
            self.assertEqual(len(task.style_ref_chars), 4)
            self.assertNotIn("a", task.style_ref_chars)
            self.assertTrue(set(task.style_ref_chars[:2]).issubset(set("noeshr")))

        # Explicit --ref-chars overrides defaults in exact order
        explicit_tasks, _ = build_font_tasks(
            dummy_ds,
            fonts_root=Path("/fonts"),
            char_idx=0,
            mode="str",
            num_references=4,
            seed=7,
            font_filter="all",
            preferred_ref_char_indices=[chars.index("H"), chars.index("O")],
        )
        for task in explicit_tasks:
            self.assertEqual(task.style_ref_chars[:2], ("H", "O"))


if __name__ == "__main__":
    unittest.main()
