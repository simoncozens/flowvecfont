from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch
from torchfont import CodepointData, ElementType, Outline, _torchfont
from torchfont.datasets import CodepointDataset
from torchfont.transforms import LoadGlyph

from flowvecfont.common.data import (
    BANNED_FONTS,
    CORE_LATIN_NOTO_DIRS,
    PATTERNS,
    build_patterns,
    google_fonts_exclusions,
)
from flowvecfont.common.dataset_constants import (
    CAPS_ONLY,
    LATIN_BASIC,
    LATIN_CORE,
    LATIN_KERNEL,
    LGC_ALL,
    UCLC_ONLY,
    resolve_codepoints,
)
from flowvecfont.flow.style_ref.data import (
    GoogleFontsDataModule,
    ReferenceDataset,
    ReferenceTransform,
    default_ref_codepoints,
)

_FONTS_ROOT = Path("third_party/google/fonts")
_COMBINING_START = 0x0300
_COMBINING_END = 0x036F


class TestDatasetFilteringAndStrData(unittest.TestCase):
    def test_dataset_constants_and_resolve(self) -> None:
        self.assertIn(0x20B9, LATIN_CORE)
        self.assertNotIn(0x0020, LATIN_CORE)
        for cp_set in (LATIN_CORE, LATIN_KERNEL, LGC_ALL):
            self.assertFalse(
                any(_COMBINING_START <= cp <= _COMBINING_END for cp in cp_set)
            )
        self.assertGreater(len(LGC_ALL), len(LATIN_CORE))
        self.assertEqual(len(CAPS_ONLY), 38)
        self.assertEqual(len(UCLC_ONLY), 64)
        self.assertEqual(len(LATIN_BASIC), len(set(LATIN_BASIC)))
        self.assertIn(0x20B9, LATIN_BASIC)
        self.assertIn(ord("€"), LATIN_BASIC)
        self.assertIn(ord("ß"), LATIN_BASIC)
        self.assertEqual(resolve_codepoints("latin_basic"), LATIN_BASIC)

        self.assertIsNone(resolve_codepoints(None))
        self.assertEqual(resolve_codepoints("latin_core"), LATIN_CORE)
        self.assertEqual(resolve_codepoints("CAPS_ONLY"), CAPS_ONLY)
        self.assertEqual(resolve_codepoints([65, 66, 67]), [65, 66, 67])
        with self.assertRaises(ValueError):
            resolve_codepoints("NON_EXISTENT_SET")

    def test_build_patterns_families_and_file(self) -> None:
        self.assertEqual(build_patterns(), PATTERNS)
        pats = build_patterns(["arvo", "Give You Glory", "ofl/finlandica"])
        self.assertIn("ofl/arvo/*.ttf", pats)
        self.assertIn("ofl/giveyouglory/*.ttf", pats)
        self.assertIn("ofl/finlandica/*.ttf", pats)
        self.assertIn("!ofl/adobeblank/AdobeBlank-Regular.ttf", pats)

        with tempfile.TemporaryDirectory() as tmp:
            fam_file = Path(tmp) / "families.txt"
            fam_file.write_text("# comment\narvo\n\nofL/hahmlet # inline\n", "utf-8")
            file_pats = build_patterns(families_file=fam_file)
            self.assertIn("ofl/arvo/*.ttf", file_pats)
            self.assertIn("ofL/hahmlet/*.ttf", file_pats)

            json_file = Path(tmp) / "families.json"
            json_file.write_text(
                '{"families": {"42dot Sans": 50.0, "Alegreya Sans": 26.5}}',
                "utf-8",
            )
            json_pats = build_patterns(families_file=json_file)
            self.assertIn("ofl/42dotsans/*.ttf", json_pats)
            self.assertIn("ofl/alegreyasans/*.ttf", json_pats)

    def test_google_fonts_exclusions_synthetic(self) -> None:
        def _write_dummy_sfnt(path: Path, tables: tuple[bytes, ...]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            header = struct.pack(">4sHHHH", b"\x00\x01\x00\x00", len(tables), 0, 0, 0)
            records = b"".join(struct.pack(">4sIII", tag, 0, 0, 0) for tag in tables)
            path.write_bytes(header + records)

        def _write_meta(
            family_dir: Path, name: str, primary_script: str | None = None
        ) -> None:
            lines = [f'name: "{name}"']
            if primary_script is not None:
                lines.append(f'primary_script: "{primary_script}"')
            (family_dir / "METADATA.pb").write_text("\n".join(lines) + "\n", "utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tags_csv = root / "tags" / "all" / "families.csv"
            tags_csv.parent.mkdir(parents=True, exist_ok=True)
            tags_csv.write_text(
                "Fake Barcode,,/Special use/Barcode,100\n"
                "Fake Normal,,/Sans/Humanist,80\n",
                "utf-8",
            )

            # Should be kept
            _write_dummy_sfnt(
                root / "ofl/fakenormal/FakeNormal-Regular.ttf", (b"glyf",)
            )
            _write_meta(root / "ofl/fakenormal", "Fake Normal")
            _write_dummy_sfnt(root / "ofl/notosans/NotoSans[wght].ttf", (b"glyf",))
            _write_meta(root / "ofl/notosans", "Noto Sans")
            _write_dummy_sfnt(
                root / "ofl/mpluscodelatin/MPLUSCodeLatin[wght].ttf", (b"glyf",)
            )
            _write_meta(root / "ofl/mpluscodelatin", "M PLUS Code Latin")
            _write_dummy_sfnt(
                root / "ofl/sixtyfour/Sixtyfour[BLED,SCAN].ttf", (b"glyf",)
            )
            _write_meta(root / "ofl/sixtyfour", "Sixtyfour")
            _write_dummy_sfnt(
                root / "ofl/wdxllubrifontsc/WDXLLubrifontSC-Regular.ttf", (b"glyf",)
            )
            _write_meta(root / "ofl/wdxllubrifontsc", "WDXL Lubrifont SC", "Hans")

            # Should be excluded
            _write_dummy_sfnt(
                root / "ofl/notosansbengali/NotoSansBengali[wght].ttf", (b"glyf",)
            )
            _write_meta(root / "ofl/notosansbengali", "Noto Sans Bengali", "Beng")
            _write_dummy_sfnt(
                root / "ofl/fakebarcode/FakeBarcode-Regular.ttf", (b"glyf",)
            )
            _write_meta(root / "ofl/fakebarcode", "Fake Barcode")
            _write_dummy_sfnt(
                root / "ofl/alienblock/AlienBlock-Regular.ttf", (b"glyf",)
            )
            _write_meta(root / "ofl/alienblock", "Alien Block")
            _write_dummy_sfnt(
                root / "ofl/eduauvicwantguides/EduAUVICWANTGuides[wght].ttf",
                (b"glyf",),
            )
            _write_meta(root / "ofl/eduauvicwantguides", "Edu AU VIC WA NT Guides")
            _write_dummy_sfnt(
                root / "ofl/alegreyasc/AlegreyaSC-Regular.ttf", (b"glyf",)
            )
            _write_meta(root / "ofl/alegreyasc", "Alegreya SC")
            _write_dummy_sfnt(
                root / "ofl/colordemo/ColorDemo[wght].ttf", (b"COLR", b"CPAL")
            )
            _write_meta(root / "ofl/colordemo", "Color Demo")

            excl = google_fonts_exclusions(root, require_latin_a=False)
            self.assertEqual(
                set(excl),
                {
                    "!ofl/alegreyasc/AlegreyaSC-Regular.ttf",
                    "!ofl/alienblock/AlienBlock-Regular.ttf",
                    r"!ofl/colordemo/ColorDemo\[wght\].ttf",
                    r"!ofl/eduauvicwantguides/EduAUVICWANTGuides\[wght\].ttf",
                    "!ofl/fakebarcode/FakeBarcode-Regular.ttf",
                    r"!ofl/notosansbengali/NotoSansBengali\[wght\].ttf",
                },
            )
            self.assertEqual(
                build_patterns(root=root, clean_google_fonts=False), PATTERNS
            )

    def test_google_fonts_cleanup_on_submodule(self) -> None:
        if not (_FONTS_ROOT / "ofl/arvo").exists():
            self.skipTest("Google Fonts submodule not present")
        patterns = build_patterns(root=_FONTS_ROOT)
        ds = CodepointDataset(
            root=str(_FONTS_ROOT),
            codepoints=LATIN_BASIC,
            patterns=patterns,
        )
        root_resolved = _FONTS_ROOT.resolve()
        rel_paths = {
            Path(ref.path).relative_to(root_resolved).as_posix()
            for ref in ds.font_classes
        }
        family_dirs = {Path(p).parts[1] for p in rel_paths}

        # Banned, special-use, guide, small-caps, color, script-Noto, and no-'a'
        for excluded_dir in (
            "alienblock",
            "barrio",
            "barriecito",
            "betaniapatmos",
            "bethellen",
            "bitcount",
            "adobeblank",
            "librebarcode128",
            "flowblock",
            "redacted",
            "linefont",
            "wavefont",
            "yarndings12",
            "notomusic",
            "notosanssymbols",
            "notosansbengali",
            "notosansarabic",
            "notoserifdevanagari",
            "notosansjp",
            "eduauvicwantguides",
            "playwritearguides",
            "alegreyasc",
            "playfairdisplaysc",
            "bungeecolor",
            "nabla",
            "honk",
            "foldit",
            "lohitbengali",
            "khmer",
        ):
            self.assertNotIn(excluded_dir, family_dirs)

        for rel in rel_paths:
            self.assertNotIn("guide", rel.lower())
            for banned in BANNED_FONTS:
                self.assertNotIn(banned, rel.lower())

        # Only the 5 core Latin Noto families remain among noto* dirs
        remaining_noto = {d for d in family_dirs if d.startswith("noto")}
        self.assertEqual(remaining_noto, CORE_LATIN_NOTO_DIRS)

        # Kept: standard OFL/Apache/UFL families and non-small-caps SC false positives
        for kept_dir in (
            "arvo",
            "ubuntu",
            "aclonica",
            "mpluscodelatin",
            "sixtyfour",
            "workbench",
            "wdxllubrifontsc",
        ):
            self.assertIn(kept_dir, family_dirs)

    def test_family_and_codepoint_filtering_on_google_fonts(self) -> None:
        if not (_FONTS_ROOT / "ofl/arvo").exists():
            self.skipTest("Google Fonts submodule not present")
        dm = GoogleFontsDataModule(
            root=str(_FONTS_ROOT),
            families=["arvo", "finlandica"],
            codepoints="CAPS_ONLY",
            num_references=4,
            batch_size=4,
            num_workers=0,
            font_test_split=0.0,
            char_test_split=0.0,
            val_split=0.0,
            test_split=0.0,
        )
        font_paths = [Path(f.path).name for f in dm.font_classes]
        self.assertGreater(len(font_paths), 0)
        self.assertTrue(
            all("Arvo" in name or "Finlandica" in name for name in font_paths)
        )
        char_cps = {ord(ch) for ch in dm.character_classes}
        self.assertTrue(char_cps.issubset(set(CAPS_ONLY)))

        batch = next(iter(dm.train_dataloader()))
        types, coords, char_ids, x_gids, y_gids, tan_thetas = batch
        self.assertEqual(types.shape, (4, 5, 256))
        self.assertEqual(coords.shape, (4, 5, 256, 6))
        self.assertEqual(char_ids.shape, (4,))
        self.assertEqual(x_gids.shape, (4, 256))
        self.assertEqual(y_gids.shape, (4, 256))
        self.assertEqual(tan_thetas.shape, (4,))
        # Deterministic RemoveOverlaps + QuadToCubic guarantees zero QUAD_TO tokens
        self.assertFalse((types == ElementType.QUAD_TO.value).any())

        # Verify val_dataloader yields valid batches when val_split > 0
        dm_val = GoogleFontsDataModule(
            root=str(_FONTS_ROOT),
            families=["arvo", "finlandica"],
            codepoints="CAPS_ONLY",
            num_references=4,
            batch_size=4,
            num_workers=0,
            font_test_split=0.0,
            char_test_split=0.0,
            val_split=0.1,
            test_split=0.0,
        )
        self.assertGreater(len(dm_val.val_dataset), 0)
        val_batch = next(iter(dm_val.val_dataloader()))
        self.assertEqual(len(val_batch), 6)

    def test_ref_codepoints_fn_fills_preferred_and_random_slots(self) -> None:
        if not (_FONTS_ROOT / "ofl/arvo").exists():
            self.skipTest("Google Fonts submodule not present")
        ds = CodepointDataset(
            root=str(_FONTS_ROOT),
            patterns=build_patterns(["arvo"]),
            codepoints=CAPS_ONLY,
            max_length=256,
        )
        all_indices = torch.arange(len(ds))

        # Return 2 preferred refs ('H', 'O') plus target itself (should be skipped)
        # plus a missing codepoint (0x9999, should be skipped)
        def ref_fn(target_cp: int) -> list[int]:
            return [target_cp, ord("H"), 0x9999, ord("O")]

        ref_ds = ReferenceDataset(
            ds,
            num_references=4,
            style_indices=all_indices,
            ref_codepoints_fn=ref_fn,
        )
        # Check a sample whose target is 'A' (neither H nor O):
        # preferred refs must be present and shuffled across slots over repeated draws
        target_a_idx: int | None = None
        for i in range(len(ref_ds)):
            target, refs = ref_ds[i]
            if target.codepoint == ord("A"):
                target_a_idx = i
                ref_cps = [r.codepoint for r in refs]
                self.assertEqual(len(ref_cps), 4)
                self.assertEqual(len(set(ref_cps)), 4)
                self.assertNotIn(ord("A"), ref_cps)
                self.assertIn(ord("H"), ref_cps)
                self.assertIn(ord("O"), ref_cps)
                break
        self.assertIsNotNone(target_a_idx)
        assert target_a_idx is not None  # noqa: S101
        h_slots: set[int] = set()
        for _ in range(40):
            _, refs = ref_ds[target_a_idx]
            ref_cps = [r.codepoint for r in refs]
            self.assertIn(ord("H"), ref_cps)
            self.assertIn(ord("O"), ref_cps)
            h_slots.add(ref_cps.index(ord("H")))
        self.assertGreater(len(h_slots), 1)

        # Returning empty list falls back cleanly to 4 distinct random refs != target
        empty_ref_ds = ReferenceDataset(
            ds,
            num_references=4,
            style_indices=all_indices,
            ref_codepoints_fn=lambda _cp: [],
        )
        target, refs = empty_ref_ds[0]
        ref_cps = [r.codepoint for r in refs]
        self.assertEqual(len(ref_cps), 4)
        self.assertEqual(len(set(ref_cps)), 4)
        self.assertNotIn(target.codepoint, ref_cps)

    def test_default_ref_codepoints_categories_and_exclusion(self) -> None:
        cases = [
            (ord("₹"), set("REFP$£€2HOS")),
            (ord("$"), set("REFP$£€2HOS")),
            (ord("E"), set("HORSEAN")),
            (ord("Æ"), set("HORSEAN")),
            (ord("e"), set("noaeshr")),
            (ord("ß"), set("noaeshr")),
            (ord("5"), set("03851HO")),
            (ord("?"), set("HOnoS8")),
        ]
        for target_cp, expected_pool in cases:
            for _ in range(10):
                refs = default_ref_codepoints(target_cp)
                self.assertEqual(len(refs), 2)
                self.assertEqual(len(set(refs)), 2)
                self.assertNotIn(target_cp, refs)
                self.assertTrue({chr(cp) for cp in refs}.issubset(expected_pool))

        # Explicit generator is deterministic and count=None returns full pool
        g1 = torch.Generator().manual_seed(1234)
        g2 = torch.Generator().manual_seed(1234)
        full_1 = default_ref_codepoints(ord("a"), count=None, generator=g1)
        full_2 = default_ref_codepoints(ord("a"), count=None, generator=g2)
        self.assertEqual(full_1, full_2)
        self.assertEqual({chr(cp) for cp in full_1}, set("noeshr"))

    def test_random_named_instance_shared_across_target_and_refs(self) -> None:
        if not (_FONTS_ROOT / "ofl/afacadflux").exists():
            self.skipTest("Google Fonts submodule not present")
        ds = CodepointDataset(
            root=str(_FONTS_ROOT),
            patterns=("ofl/afacadflux/*.ttf",),
            codepoints=[ord(c) for c in "ABHORE"],
            max_length=256,
        )
        vf_path = ds.font_classes[0].path
        expected_instances = [
            dict(inst) for inst in _torchfont.variation_instances(vf_path, 0)
        ]
        self.assertGreater(len(expected_instances), 1)

        tf = ReferenceTransform(
            "eval", max_len=256, location="random_named_instance"
        )
        ref_ds = ReferenceDataset(
            ds,
            num_references=4,
            style_indices=torch.arange(len(ds)),
            transform=tf,
        )
        target, refs = ref_ds[0]
        self.assertIn(target.location, expected_instances)
        for ref in refs:
            self.assertIsNotNone(ref)
            self.assertEqual(
                cast("CodepointData[Outline]", ref).location, target.location
            )

        # Static font falls back cleanly to default empty location
        static_ds = CodepointDataset(
            root=str(_FONTS_ROOT),
            patterns=("ofl/arvo/Arvo-Regular.ttf",),
            codepoints=[ord("H")],
        )
        loaded = cast(
            "CodepointData[Outline]",
            LoadGlyph(location="random_named_instance")(static_ds[0]),
        )
        self.assertEqual(loaded.location, {})


if __name__ == "__main__":
    unittest.main()
