import csv
import dataclasses
import json
import re
import struct
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.utils.data import TensorDataset, random_split
from torchfont.datasets import CodepointDataset
from torchfont.transforms import functional as tf

from flowvecfont.common.alignment import scaled_slant_deg

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchfont import CodepointData, Outline

PATTERNS = (
    "apache/*/*.ttf",
    "ofl/*/*.ttf",
    "ufl/*/*.ttf",
    "!ofl/adobeblank/AdobeBlank-Regular.ttf",
)
_LICENSE_DIRS = ("apache", "ofl", "ufl")

# Curated exclusion rules aligned with hrothgar/Lib/hrothgar/googlefonts.py.
BANNED_FONTS: tuple[str, ...] = (
    "alienblock",
    "barrio",
    "barriecito",
    "betania",
    "bethellen",
    "bitcount",
    "pixel",
    "adobeblank",
)
EXCLUDED_SPECIAL_USE_TAGS: frozenset[str] = frozenset(
    {
        "/Special use/Symbols",
        "/Special use/Barcode",
        "/Special use/Redaction",
    }
)
# Distinct core Latin Noto families kept when excluding script-specific Noto
# duplicates (which otherwise add ~200 copies of identical Latin outlines).
CORE_LATIN_NOTO_DIRS: frozenset[str] = frozenset(
    {
        "notosans",
        "notosansdisplay",
        "notosansmono",
        "notoserif",
        "notoserifdisplay",
    }
)

_SFNT_VERSIONS: frozenset[bytes] = frozenset(
    {b"\x00\x01\x00\x00", b"OTTO", b"true", b"typ1"}
)
_SFNT_HEADER_SIZE = 12
_SFNT_RECORD_SIZE = 16
_COLOR_FONT_TABLES: frozenset[bytes] = frozenset(
    {b"COLR", b"CBDT", b"sbix", b"SVG "}
)
_METADATA_NAME_RE = re.compile(r'^name:\s*"([^"]+)"', re.MULTILINE)
_METADATA_PRIMARY_SCRIPT_RE = re.compile(
    r'^primary_script:\s*"([^"]+)"', re.MULTILINE
)
_GLOB_META_RE = re.compile(r"([\\*?\[\]{}])")
_CSV_MIN_COLS = 4

TEST_SPLITS = ("sfsc", "sfuc", "ufsc", "ufuc")


def _escape_glob(path: str) -> str:
    return _GLOB_META_RE.sub(r"\\\1", path)


def load_google_fonts_tags(root: str | Path) -> dict[str, dict[str, float]]:
    """Parse ``tags/all/families.csv`` into ``{family: {tag: centile}}``."""
    tag_csv = Path(root) / "tags" / "all" / "families.csv"
    if not tag_csv.is_file():
        return {}
    tags: dict[str, dict[str, float]] = {}
    with tag_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < _CSV_MIN_COLS:
                continue
            family, _variation, tag, value = row[:_CSV_MIN_COLS]
            tags.setdefault(family, {})[tag] = float(value)
    return tags


def _read_family_metadata(family_dir: Path) -> tuple[str | None, str | None]:
    metadata_pb = family_dir / "METADATA.pb"
    if not metadata_pb.is_file():
        return None, None
    text = metadata_pb.read_text(encoding="utf-8", errors="ignore")
    name_match = _METADATA_NAME_RE.search(text)
    script_match = _METADATA_PRIMARY_SCRIPT_RE.search(text)
    return (
        name_match.group(1) if name_match is not None else None,
        script_match.group(1) if script_match is not None else None,
    )


def _is_color_font(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            header = f.read(_SFNT_HEADER_SIZE)
            if len(header) < _SFNT_HEADER_SIZE or header[:4] not in _SFNT_VERSIONS:
                return False
            num_tables = struct.unpack(">H", header[4:6])[0]
            table_dir = f.read(num_tables * _SFNT_RECORD_SIZE)
    except OSError:
        return False
    return any(
        table_dir[offset : offset + 4] in _COLOR_FONT_TABLES
        for offset in range(0, len(table_dir), _SFNT_RECORD_SIZE)
    )


def _is_small_caps_family(
    family_dir_name: str,
    family_name: str | None,
    primary_script: str | None,
) -> bool:
    # Exclude Latin small-caps families ("... SC") while avoiding false positives
    # on Simplified Chinese ("Hans") families (e.g. WDXL Lubrifont SC),
    # axis tags like "[BLED,SCAN]", and substring collisions like "MPLUSCodeLatin".
    if family_name is not None:
        return family_name.endswith(" SC") and primary_script != "Hans"
    return family_dir_name.endswith("sc") and primary_script != "Hans"


def _has_excluded_special_use_tag(
    family_name: str | None,
    tags: dict[str, dict[str, float]],
) -> bool:
    if family_name is None:
        return False
    family_tags = tags.get(family_name)
    if not family_tags:
        return False
    return any(family_tags.get(tag, 0.0) > 0.0 for tag in EXCLUDED_SPECIAL_USE_TAGS)


def _should_exclude_google_font(
    ttf_path: Path,
    rel_posix: str,
    family_meta: tuple[str | None, str | None],
    tags: dict[str, dict[str, float]],
    paths_with_a: set[Path] | None,
) -> bool:
    family_dir_name = ttf_path.parent.name
    family_name, primary_script = family_meta
    rel_lower = rel_posix.lower()

    if family_dir_name.startswith("noto") and (
        family_dir_name not in CORE_LATIN_NOTO_DIRS
    ):
        return True
    if "guide" in rel_lower or _is_small_caps_family(
        family_dir_name, family_name, primary_script
    ):
        return True
    if _has_excluded_special_use_tag(family_name, tags):
        return True
    if any(banned in rel_lower for banned in BANNED_FONTS):
        return True
    if "color" in rel_lower or _is_color_font(ttf_path):
        return True
    return paths_with_a is not None and ttf_path.resolve() not in paths_with_a


def google_fonts_exclusions(
    root: str | Path,
    *,
    require_latin_a: bool = True,
) -> tuple[str, ...]:
    """Return negation glob patterns excluding noisy Google Fonts faces.

    Mirrors ``hrothgar.googlefonts.GoogleFonts.should_skip``:
    - Script-specific / symbol / emoji ``noto*`` families (keeping the 5
      distinct core Latin Noto families).
    - Small-caps (``... SC``) and guideline (``*guide*``) fonts.
    - ``/Special use/{Symbols,Barcode,Redaction}`` tagged families.
    - ``BANNED_FONTS`` (unrepresentative / blank / bitmap-like families).
    - Color fonts (``COLR``/``CBDT``/``sbix``/``SVG`` tables or ``Color`` path).
    - Non-Latin-only fonts missing lowercase ``a`` (when ``require_latin_a``).
    """
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        return ()

    ttf_paths = sorted(
        p
        for license_dir in _LICENSE_DIRS
        for p in (root_path / license_dir).glob("*/*.ttf")
    )
    if not ttf_paths:
        return ()

    tags = load_google_fonts_tags(root_path)
    meta_cache: dict[Path, tuple[str | None, str | None]] = {}
    paths_with_a: set[Path] | None = None
    if require_latin_a:
        latin_a_ds = CodepointDataset(
            root=root_path, codepoints=[ord("a")], patterns=PATTERNS
        )
        paths_with_a = {Path(ref.path).resolve() for ref in latin_a_ds.font_classes}

    exclusions: list[str] = []
    for ttf_path in ttf_paths:
        rel_posix = ttf_path.relative_to(root_path).as_posix()
        parent = ttf_path.parent
        if parent not in meta_cache:
            meta_cache[parent] = _read_family_metadata(parent)
        if _should_exclude_google_font(
            ttf_path, rel_posix, meta_cache[parent], tags, paths_with_a
        ):
            exclusions.append(f"!{_escape_glob(rel_posix)}")
    return tuple(exclusions)


def _read_families_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict) and "families" in payload:
            payload = payload["families"]
        if isinstance(payload, dict):
            return [str(key).strip() for key in payload if str(key).strip()]
        if isinstance(payload, list):
            return [str(item).strip() for item in payload if str(item).strip()]
        msg = f"Unsupported JSON structure in families file {path}"
        raise ValueError(msg)

    entries: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            entries.append(line)
    return entries


def _expand_family_entry(entry: str) -> list[str]:
    if "*" in entry or entry.endswith(".ttf"):
        return [entry]
    if "/" in entry:
        return [f"{entry.rstrip('/')}/*.ttf"]
    slug = entry.lower().replace(" ", "").replace("-", "")
    slugs = (slug,) if slug == entry else (entry, slug)
    return [
        f"{license_dir}/{candidate}/*.ttf"
        for candidate in slugs
        for license_dir in _LICENSE_DIRS
    ]


def build_patterns(
    families: Sequence[str] | str | None = None,
    *,
    families_file: str | Path | None = None,
    root: str | Path | None = None,
    clean_google_fonts: bool = True,
    require_latin_a: bool = True,
) -> tuple[str, ...]:
    """Build ``CodepointDataset`` glob patterns from optional family filters.

    Each family entry may be a Google Fonts directory slug (e.g. ``arvo``),
    a human-readable family name (e.g. ``Give You Glory`` -> ``giveyouglory``),
    a ``<license>/<slug>`` relative path (e.g. ``ofl/arvo``), or an explicit
    glob / ``.ttf`` path.

    When neither ``families`` nor ``families_file`` is given, ``root`` is
    provided, and ``clean_google_fonts`` is ``True``, Hrothgar-aligned
    exclusions from :func:`google_fonts_exclusions` are appended.
    """
    entries: list[str] = []
    if families_file is not None:
        entries.extend(_read_families_file(Path(families_file)))
    if families is not None:
        if isinstance(families, str):
            entries.extend(part.strip() for part in families.split(",") if part.strip())
        else:
            entries.extend(entry.strip() for entry in families if entry.strip())

    if not entries:
        if root is not None and clean_google_fonts:
            exclusions = google_fonts_exclusions(
                root, require_latin_a=require_latin_a
            )
            return tuple(dict.fromkeys((*PATTERNS, *exclusions)))
        return PATTERNS

    patterns: list[str] = []
    for entry in entries:
        patterns.extend(_expand_family_entry(entry))

    if not any("adobeblank" in p.lower() for p in patterns):
        patterns.append("!ofl/adobeblank/AdobeBlank-Regular.ttf")
    return tuple(dict.fromkeys(patterns))


class DropCondition(nn.Module):
    def forward(self, sample: CodepointData[Outline]) -> CodepointData[Outline]:  # ty: ignore[invalid-mutable-override]
        return dataclasses.replace(sample, font_idx=-1, character_idx=-1)


class AlignmentPreservingAffine(nn.Module):
    """Apply shared random scale and translation while preserving X'/Y alignments.

    Updates ``CodepointData.slant`` under anisotropic scaling so deslanted
    italic coordinates ``x' = x - y * tan(theta)`` remain exact.
    """

    def __init__(
        self,
        *,
        scale_x: tuple[float, float] = (0.85, 1.15),
        scale_y: tuple[float, float] = (0.85, 1.15),
        translate: tuple[float, float] = (0.05, 0.05),
        p_scale: float = 0.5,
        p_translate: float = 0.8,
    ) -> None:
        super().__init__()
        self.scale_x = scale_x
        self.scale_y = scale_y
        self.translate = translate
        self.p_scale = p_scale
        self.p_translate = p_translate

    def _sample_params(self) -> tuple[float, float, float, float]:
        sx = 1.0
        sy = 1.0
        if torch.rand(()).item() < self.p_scale:
            sx = (
                self.scale_x[0]
                + (self.scale_x[1] - self.scale_x[0]) * torch.rand(()).item()
            )
            sy = (
                self.scale_y[0]
                + (self.scale_y[1] - self.scale_y[0]) * torch.rand(()).item()
            )
        tx = 0.0
        ty = 0.0
        if torch.rand(()).item() < self.p_translate:
            tx = (2.0 * torch.rand(()).item() - 1.0) * self.translate[0]
            ty = (2.0 * torch.rand(()).item() - 1.0) * self.translate[1]
        return sx, sy, tx, ty

    @staticmethod
    def _apply_one(
        sample: CodepointData[Outline],
        sx: float,
        sy: float,
        tx: float,
        ty: float,
    ) -> CodepointData[Outline]:
        outline = sample.data
        if sx != 1.0 or sy != 1.0:
            outline = tf.scale(outline, (sx, sy))
        if tx != 0.0 or ty != 0.0:
            outline = tf.affine(
                outline, angle=0.0, translate=(tx, ty), scale=1.0, shear=0.0
            )
        new_slant = (
            scaled_slant_deg(sample.slant, sx, sy)
            if (sx != 1.0 or sy != 1.0)
            else sample.slant
        )
        return dataclasses.replace(sample, data=outline, slant=new_slant)

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        target: CodepointData[Outline],
        style_refs: tuple[CodepointData[Outline], ...] | None = None,
    ) -> (
        CodepointData[Outline]
        | tuple[CodepointData[Outline], tuple[CodepointData[Outline], ...]]
    ):
        sx, sy, tx, ty = self._sample_params()
        new_target = self._apply_one(target, sx, sy, tx, ty)
        if style_refs is None:
            return new_target
        new_refs = tuple(self._apply_one(ref, sx, sy, tx, ty) for ref in style_refs)
        return new_target, new_refs


def split_indices(
    dataset: CodepointDataset,
    *,
    font_test_split: float,
    char_test_split: float,
    val_split: float,
    test_split: float,
    seed: int,
) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    num_fonts = len(dataset.font_classes)
    num_chars = len(dataset.character_classes)
    _, unseen_fonts = random_split(
        TensorDataset(torch.arange(num_fonts)),
        [1 - font_test_split, font_test_split],
        generator=generator,
    )
    _, unseen_chars = random_split(
        TensorDataset(torch.arange(num_chars)),
        [1 - char_test_split, char_test_split],
        generator=generator,
    )
    seen_font_classes = torch.ones(num_fonts, dtype=torch.bool)
    seen_font_classes[unseen_fonts.indices] = False
    seen_char_classes = torch.ones(num_chars, dtype=torch.bool)
    seen_char_classes[unseen_chars.indices] = False
    font_targets = dataset.font_targets
    char_targets = dataset.character_targets
    seen_fonts = seen_font_classes[font_targets]
    seen_chars = seen_char_classes[char_targets]
    sfsc = torch.nonzero(seen_fonts & seen_chars).flatten()
    train, val, test = random_split(
        TensorDataset(sfsc),
        [1 - val_split - test_split, val_split, test_split],
        generator=generator,
    )
    splits = {
        "train": sfsc[train.indices],
        "val": sfsc[val.indices],
        "sfsc": sfsc[test.indices],
        "sfuc": torch.nonzero(seen_fonts & ~seen_chars).flatten(),
        "ufsc": torch.nonzero(~seen_fonts & seen_chars).flatten(),
        "ufuc": torch.nonzero(~seen_fonts & ~seen_chars).flatten(),
    }
    for name in ("sfuc", "ufsc", "ufuc"):
        indices = splits[name]
        splits[name] = indices[torch.randperm(len(indices), generator=generator)]
    return splits
