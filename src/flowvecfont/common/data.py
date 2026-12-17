import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.utils.data import TensorDataset, random_split

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchfont import CodepointData, Outline
    from torchfont.datasets import CodepointDataset

PATTERNS = (
    "apache/*/*.ttf",
    "ofl/*/*.ttf",
    "ufl/*/*.ttf",
    "!ofl/adobeblank/AdobeBlank-Regular.ttf",
)
_LICENSE_DIRS = ("apache", "ofl", "ufl")

TEST_SPLITS = ("sfsc", "sfuc", "ufsc", "ufuc")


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
) -> tuple[str, ...]:
    """Build ``CodepointDataset`` glob patterns from optional family filters.

    Each family entry may be a Google Fonts directory slug (e.g. ``arvo``),
    a human-readable family name (e.g. ``Give You Glory`` -> ``giveyouglory``),
    a ``<license>/<slug>`` relative path (e.g. ``ofl/arvo``), or an explicit
    glob / ``.ttf`` path.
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
