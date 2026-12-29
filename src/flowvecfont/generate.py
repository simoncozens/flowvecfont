from __future__ import annotations

import argparse
import ast
import csv
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import yaml
from fontTools.pens.pointPen import AbstractPointPen, SegmentToPointPen
from fontTools.ttLib import TTFont
from fontTools.ufoLib.glifLib import writeGlyphToString
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchfont import CodepointData, ElementType, Outline
from torchfont.datasets import CodepointDataset

from flowvecfont.common.data import build_patterns, split_indices
from flowvecfont.common.dataset_constants import resolve_codepoints
from flowvecfont.common.evaluation import (
    _sample_outline,
    chamfer_distance,
    outlines_from_tensors,
)
from flowvecfont.flow.cls.lit_module import LitFlow as ClsLitFlow
from flowvecfont.flow.style_ref.data import (
    _DEFAULT_NUM_CURATED_REFS,
    default_ref_codepoints,
)
from flowvecfont.flow.style_ref.lit_module import LitFlow as StrLitFlow
from flowvecfont.vae.data import get_transform as get_vae_transform

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fontTools.pens.basePen import AbstractPen

    from flowvecfont.common.nodes import Representation

type Mode = Literal["cls", "str"]
type FontFilter = Literal["all", "missing", "present", "seen", "unseen"]
type Precision = Literal["bf16", "fp32"]
type Point = tuple[float, float]
type Segment = tuple[ElementType, tuple[Point, ...]]

LOGGER = logging.getLogger(__name__)

DEFAULT_SEED = 37414078
DEFAULT_MAX_LEN = 256
DEFAULT_GUIDANCE_SCALE = 3.0
DEFAULT_NUM_INFERENCE_STEPS = 32
CHAMFER_NUM_POINTS = 512
MAX_UNICODE_CODEPOINT = 0x10FFFF
BMP_MAX_CODEPOINT = 0xFFFF
MANIFEST_FIELDS = (
    "font_idx",
    "font_path",
    "font_split",
    "has_ground_truth",
    "target_split",
    "upem",
    "valid_outline",
    "num_contours",
    "num_elements",
    "chamfer_distance",
    "style_ref_chars",
    "svg_path",
    "compare_svg_path",
    "glif_path",
)


@dataclass(frozen=True)
class OutlineStats:
    valid: bool
    num_contours: int
    num_elements: int
    x_min: float | None
    y_min: float | None
    x_max: float | None
    y_max: float | None


@dataclass(frozen=True)
class FontTask:
    font_idx: int
    font_abs_path: Path
    font_rel_path: Path
    face_index: int
    font_split: Literal["seen", "unseen"]
    target_split: str
    gt_dataset_idx: int | None
    style_ref_dataset_indices: tuple[int, ...] = ()
    style_ref_chars: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ExportContext:
    dataset: CodepointDataset
    eval_transform: Any
    mode: Mode
    representation: Representation
    codepoint: int
    glyph_name: str
    svg_root: Path
    compare_root: Path
    glif_root: Path


class _GlifGlyph:
    def __init__(self, name: str, width: int, unicodes: list[int]) -> None:
        self.name = name
        self.width = width
        self.unicodes = unicodes


def _finite(*values: float) -> bool:
    return all(math.isfinite(value) for value in values)


def _fmt(value: float) -> str:
    rounded = round(value, 3)
    if rounded == 0.0:
        return "0"
    return f"{rounded:.3f}".rstrip("0").rstrip(".")


def parse_codepoint(spec: str) -> int:
    text = spec.strip()
    if not text:
        msg = "Codepoint specification must not be empty"
        raise ValueError(msg)
    if len(text) == 1:
        return ord(text)
    upper = text.upper()
    hex_str = upper[2:] if upper.startswith(("U+", "0X")) else upper
    codepoint = int(hex_str, 16)
    if not (0 <= codepoint <= MAX_UNICODE_CODEPOINT):
        msg = f"Codepoint out of Unicode range: {spec!r}"
        raise ValueError(msg)
    return codepoint


def default_glyph_name(codepoint: int) -> str:
    if codepoint <= BMP_MAX_CODEPOINT:
        return f"uni{codepoint:04X}"
    return f"u{codepoint:04X}"


def _segment_points(
    element_type: ElementType, row: Sequence[float]
) -> tuple[Point, ...]:
    if element_type in {ElementType.MOVE_TO, ElementType.LINE_TO}:
        return ((row[4], row[5]),)
    if element_type is ElementType.QUAD_TO:
        return ((row[0], row[1]), (row[4], row[5]))
    if element_type is ElementType.CURVE_TO:
        return ((row[0], row[1]), (row[2], row[3]), (row[4], row[5]))
    return ()


def _iter_outline_segments(outline: Outline) -> Iterator[Segment]:
    subpath_open = False
    for element, row in zip(
        outline.types.tolist(), outline.coords.tolist(), strict=True
    ):
        element_type = ElementType(element)
        if element_type is ElementType.END:
            break
        if element_type is ElementType.PAD:
            continue
        if element_type is ElementType.CLOSE:
            if subpath_open:
                yield (element_type, ())
                subpath_open = False
            continue
        if element_type is not ElementType.MOVE_TO and not subpath_open:
            continue
        points = _segment_points(element_type, row)
        if not points or not _finite(*(coord for pt in points for coord in pt)):
            continue
        if element_type is ElementType.MOVE_TO:
            subpath_open = True
        yield (element_type, points)


def outline_to_svg_path(
    outline: Outline,
    *,
    scale: float = 1000.0,
    flip_y: bool = True,
) -> tuple[str, OutlineStats]:
    y_sign = -scale if flip_y else scale
    commands: list[str] = []
    subpath_open = False
    subpath_has_segment = False
    num_contours = 0
    num_elements = 0
    xs: list[float] = []
    ys: list[float] = []
    cmd_letters = {
        ElementType.MOVE_TO: "M",
        ElementType.LINE_TO: "L",
        ElementType.QUAD_TO: "Q",
        ElementType.CURVE_TO: "C",
    }

    for element_type, points in _iter_outline_segments(outline):
        num_elements += 1
        if element_type is ElementType.CLOSE:
            commands.append("Z")
            if subpath_has_segment:
                num_contours += 1
            subpath_open = False
            subpath_has_segment = False
            continue

        if element_type is ElementType.MOVE_TO:
            if subpath_open and subpath_has_segment:
                num_contours += 1
            subpath_open = True
            subpath_has_segment = False
        else:
            subpath_has_segment = True

        for x, y in points:
            xs.append(x * scale)
            ys.append(y * scale)
        coords_str = " ".join(
            f"{_fmt(x * scale)} {_fmt(y * y_sign)}" for x, y in points
        )
        commands.append(f"{cmd_letters[element_type]} {coords_str}")

    if subpath_open and subpath_has_segment:
        num_contours += 1

    stats = OutlineStats(
        valid=num_contours > 0 and bool(xs),
        num_contours=num_contours,
        num_elements=num_elements,
        x_min=min(xs) if xs else None,
        y_min=min(ys) if ys else None,
        x_max=max(xs) if xs else None,
        y_max=max(ys) if ys else None,
    )
    return " ".join(commands), stats


def _escape_xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_clean_svg(
    outline: Outline,
    *,
    upem: int,
    title: str | None = None,
) -> tuple[str, OutlineStats]:
    path_d, stats = outline_to_svg_path(outline, scale=float(upem), flip_y=True)
    vb_x = -0.25 * upem
    vb_y = -1.25 * upem
    vb_size = 1.5 * upem
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" '
            f'viewBox="{_fmt(vb_x)} {_fmt(vb_y)} {_fmt(vb_size)} {_fmt(vb_size)}">'
        ),
    ]
    if title:
        lines.append(f"  <title>{_escape_xml(title)}</title>")
    if path_d:
        lines.append(f'  <path d="{path_d}" fill="#000000"/>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n", stats


def render_comparison_svg(
    prediction: Outline,
    target: Outline | None,
    *,
    upem: int,
    title: str | None = None,
) -> str:
    pred_d, _ = outline_to_svg_path(prediction, scale=float(upem), flip_y=True)
    target_d = (
        outline_to_svg_path(target, scale=float(upem), flip_y=True)[0]
        if target is not None
        else ""
    )
    vb_x = -0.25 * upem
    vb_y = -1.25 * upem
    vb_size = 1.5 * upem
    guide_sw = 0.004 * upem
    stroke_sw = 0.008 * upem
    dash = f"{_fmt(0.02 * upem)},{_fmt(0.02 * upem)}"
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" '
            f'viewBox="{_fmt(vb_x)} {_fmt(vb_y)} {_fmt(vb_size)} {_fmt(vb_size)}">'
        ),
    ]
    if title:
        lines.append(f"  <title>{_escape_xml(title)}</title>")
    lines.extend(
        [
            (
                f'  <rect x="{_fmt(vb_x)}" y="{_fmt(vb_y)}" '
                f'width="{_fmt(vb_size)}" height="{_fmt(vb_size)}" fill="#ffffff"/>'
            ),
            f'  <g stroke="#d0d0d0" stroke-width="{_fmt(guide_sw)}" fill="none">',
            (
                f'    <line x1="{_fmt(vb_x)}" y1="0" '
                f'x2="{_fmt(vb_x + vb_size)}" y2="0"/>'
            ),
            (
                f'    <rect x="0" y="{_fmt(-float(upem))}" width="{_fmt(float(upem))}" '
                f'height="{_fmt(float(upem))}" stroke-dasharray="{dash}"/>'
            ),
            "  </g>",
        ]
    )
    if target_d:
        lines.append(
            f'  <path d="{target_d}" fill="#1f77b4" fill-opacity="0.35" '
            f'stroke="#1f77b4" stroke-width="{_fmt(stroke_sw)}"/>'
        )
    if pred_d:
        lines.append(
            f'  <path d="{pred_d}" fill="#ff7f0e" fill-opacity="0.35" '
            f'stroke="#ff7f0e" stroke-width="{_fmt(stroke_sw)}"/>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def estimate_advance_width(stats: OutlineStats, upem: int) -> int:
    if stats.x_min is None or stats.x_max is None:
        return round(0.6 * upem)
    if stats.x_min > 0:
        width = stats.x_max + stats.x_min
    else:
        width = max(stats.x_max, 0.0) + 0.05 * upem
    return max(0, round(width))


def draw_outline_to_pen(outline: Outline, pen: AbstractPen, *, scale: float) -> None:
    subpath_open = False
    for element_type, points in _iter_outline_segments(outline):
        scaled = tuple((round(x * scale, 3), round(y * scale, 3)) for x, y in points)
        if element_type is ElementType.MOVE_TO:
            if subpath_open:
                pen.endPath()
            pen.moveTo(scaled[0])
            subpath_open = True
        elif element_type is ElementType.LINE_TO:
            pen.lineTo(scaled[0])
        elif element_type is ElementType.QUAD_TO:
            pen.qCurveTo(*scaled)
        elif element_type is ElementType.CURVE_TO:
            pen.curveTo(*scaled)
        elif element_type is ElementType.CLOSE:
            pen.closePath()
            subpath_open = False

    if subpath_open:
        pen.endPath()


def render_glif(
    outline: Outline,
    *,
    codepoint: int,
    glyph_name: str,
    upem: int,
    stats: OutlineStats,
) -> str:
    width = estimate_advance_width(stats, upem)
    glyph = _GlifGlyph(name=glyph_name, width=width, unicodes=[codepoint])

    def draw_points(point_pen: AbstractPointPen) -> None:
        segment_pen = SegmentToPointPen(point_pen)
        draw_outline_to_pen(outline, segment_pen, scale=float(upem))

    return writeGlyphToString(
        glyph_name,
        glyph,
        draw_points,
        formatVersion=2,
    )


def read_font_upem(font_path: Path, face_index: int = 0) -> int:
    with TTFont(
        font_path,
        fontNumber=face_index,
        lazy=True,
        recalcBBoxes=False,
        recalcTimestamp=False,
    ) as tt:
        head = tt["head"]
        return int(getattr(head, "unitsPerEm"))  # noqa: B009


def compute_chamfer(prediction: Outline, target: Outline) -> float | None:
    try:
        pred_pts = _sample_outline(prediction, CHAMFER_NUM_POINTS)
        target_pts = _sample_outline(target, CHAMFER_NUM_POINTS)
    except ValueError:
        return None
    if not pred_pts.numel() or not target_pts.numel():
        return None
    dist = chamfer_distance(pred_pts.unsqueeze(0), target_pts.unsqueeze(0))
    return float(dist.item())


def _load_checkpoint_hparams(
    checkpoint_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_hparams = cast("dict[str, Any]", ckpt.get("hyper_parameters", {}))
    datamodule_hparams = cast(
        "dict[str, Any]", ckpt.get("datamodule_hyper_parameters", {})
    )
    return model_hparams, datamodule_hparams


def _detect_mode_from_hparams(
    hparams: dict[str, Any], checkpoint_path: Path
) -> Mode:
    if "num_fonts" in hparams and "num_characters" in hparams:
        return "cls"
    if "num_references" in hparams and "num_characters" in hparams:
        return "str"
    msg = (
        f"Checkpoint {checkpoint_path} does not look like a CLS or STR FlowVecFont "
        f"checkpoint (hyper_parameters keys: {sorted(hparams)})"
    )
    raise ValueError(msg)


def detect_checkpoint_mode(checkpoint_path: Path) -> tuple[Mode, dict[str, Any]]:
    hparams, _ = _load_checkpoint_hparams(checkpoint_path)
    return _detect_mode_from_hparams(hparams, checkpoint_path), hparams


def _resolve_hparams_path(
    checkpoint_path: Path, hparams_path: Path | None
) -> Path | None:
    if hparams_path is not None:
        resolved = (
            hparams_path / "hparams.yaml" if hparams_path.is_dir() else hparams_path
        )
        if not resolved.is_file():
            msg = f"Hyperparameters file not found: {hparams_path}"
            raise FileNotFoundError(msg)
        return resolved
    # Lightning writes hparams.yaml next to the version directory's checkpoints/.
    for candidate in (
        checkpoint_path.parent.parent / "hparams.yaml",
        checkpoint_path.parent / "hparams.yaml",
    ):
        if candidate.is_file():
            return candidate
    return None


def _load_hparams_file(hparams_path: Path) -> dict[str, Any]:
    with hparams_path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        msg = f"Hyperparameters file {hparams_path} must contain a YAML mapping"
        raise TypeError(msg)
    return cast("dict[str, Any]", payload)


def _resolve_dataset_hparams(
    checkpoint_path: Path,
    datamodule_hparams: dict[str, Any],
    hparams_path: Path | None,
) -> dict[str, Any]:
    resolved = _resolve_hparams_path(checkpoint_path, hparams_path)
    if resolved is not None:
        LOGGER.info("Loading hyperparameters from %s...", resolved)
        file_hparams = _load_hparams_file(resolved)
    else:
        LOGGER.info(
            "No hparams.yaml found next to checkpoint %s; "
            "using checkpoint hyper_parameters",
            checkpoint_path,
        )
        file_hparams = {}
    return {**datamodule_hparams, **file_hparams}


def _prepare_generation_dataset(
    *,
    checkpoint_path: Path,
    model_hparams: dict[str, Any],
    datamodule_hparams: dict[str, Any],
    hparams_path: Path | None,
    fonts_root: Path,
) -> tuple[CodepointDataset, int, int]:
    dataset_hparams = _resolve_dataset_hparams(
        checkpoint_path, datamodule_hparams, hparams_path
    )
    vae_hparams = cast("dict[str, int]", model_hparams["vae_checkpoint"])
    if isinstance(vae_hparams, str) and vae_hparams.lstrip().startswith("{"):
        parsed = ast.literal_eval(vae_hparams)
        if isinstance(parsed, dict):
            vae_hparams = parsed
    max_len = int(
        vae_hparams.get("max_len", dataset_hparams.get("max_len", DEFAULT_MAX_LEN))
    )
    num_references = int(
        model_hparams.get(
            "num_references", dataset_hparams.get("num_references", 0)
        )
    )

    codepoints = dataset_hparams.get("codepoints")
    clean_google_fonts = bool(dataset_hparams.get("clean_google_fonts", False))
    patterns = build_patterns(
        dataset_hparams.get("families"),
        families_file=dataset_hparams.get("families_file"),
        root=fonts_root,
        clean_google_fonts=clean_google_fonts,
    )
    LOGGER.info(
        "Loading CodepointDataset from %s (max_len=%d, codepoints=%s)...",
        fonts_root,
        max_len,
        codepoints,
    )
    dataset = CodepointDataset(
        root=str(fonts_root),
        codepoints=resolve_codepoints(codepoints),
        max_length=max_len,
        patterns=patterns,
    )
    return dataset, max_len, num_references


def _passes_filter(
    font_filter: FontFilter, *, is_unseen: bool, has_gt: bool
) -> bool:
    if font_filter == "missing":
        return not has_gt
    if font_filter == "present":
        return has_gt
    if font_filter == "seen":
        return not is_unseen
    if font_filter == "unseen":
        return is_unseen
    return True


def _group_indices_by_font(font_targets: Tensor, num_fonts: int) -> list[list[int]]:
    order = torch.argsort(font_targets, stable=True)
    counts = torch.bincount(font_targets, minlength=num_fonts).tolist()
    grouped: list[list[int]] = []
    offset = 0
    for count in counts:
        grouped.append(order[offset : offset + count].tolist())
        offset += count
    return grouped


def _resolve_preferred_refs(
    *,
    preferred_set: tuple[int, ...],
    target_codepoint: int,
    target_char_idx: int,
    char_to_idx: dict[str, int],
    seed: int,
) -> tuple[tuple[int, ...], int | None]:
    if preferred_set:
        return preferred_set, None
    ref_gen = torch.Generator().manual_seed(seed)
    default_cps = default_ref_codepoints(
        target_codepoint, count=None, generator=ref_gen
    )
    font_preferred = tuple(
        char_to_idx[chr(cp)]
        for cp in default_cps
        if chr(cp) in char_to_idx and char_to_idx[chr(cp)] != target_char_idx
    )
    return font_preferred, _DEFAULT_NUM_CURATED_REFS


def _build_gt_map(
    splits: dict[str, Tensor],
    font_targets: Tensor,
    char_targets: Tensor,
    char_idx: int,
) -> dict[int, tuple[str, int]]:
    gt_map: dict[int, tuple[str, int]] = {}
    for split_name, indices in splits.items():
        if not indices.numel():
            continue
        matching = indices[char_targets[indices] == char_idx]
        for idx in matching.tolist():
            gt_map[int(font_targets[idx])] = (split_name, idx)
    return gt_map


def build_font_tasks(
    dataset: CodepointDataset,
    *,
    fonts_root: Path,
    char_idx: int,
    mode: Mode,
    num_references: int,
    seed: int,
    font_filter: FontFilter,
    family_filter: str | None = None,
    preferred_ref_char_indices: Sequence[int] = (),
) -> tuple[list[FontTask], bool]:
    splits = split_indices(
        dataset,
        font_test_split=0.05,
        char_test_split=0.05,
        val_split=0.01,
        test_split=0.01,
        seed=DEFAULT_SEED,
    )

    font_classes = dataset.font_classes
    character_classes = dataset.character_classes
    num_fonts = len(font_classes)
    font_targets = dataset.font_targets
    char_targets = dataset.character_targets

    unseen_font_mask = torch.zeros(num_fonts, dtype=torch.bool)
    for split_name in ("ufsc", "ufuc"):
        if splits[split_name].numel():
            unseen_font_mask[font_targets[splits[split_name]]] = True

    char_seen = any(
        bool((char_targets[splits[name]] == char_idx).any())
        for name in ("train", "val", "sfsc", "ufsc")
    )

    gt_map = _build_gt_map(splits, font_targets, char_targets, char_idx)

    font_glyph_indices = (
        _group_indices_by_font(font_targets, num_fonts) if mode == "str" else []
    )
    char_targets_list = char_targets.tolist() if mode == "str" else []

    tasks: list[FontTask] = []
    root_resolved = fonts_root.resolve()
    preferred_set = tuple(c for c in preferred_ref_char_indices if c != char_idx)
    char_to_idx = dict(
        zip(character_classes, range(len(character_classes)), strict=True)
    )
    target_codepoint = ord(character_classes[char_idx])

    for fidx, font_ref in enumerate(font_classes):
        if (
            family_filter is not None
            and re.search(family_filter, font_ref.path) is None
        ):
            continue
        is_unseen = bool(unseen_font_mask[fidx])
        gt_entry = gt_map.get(fidx)
        if not _passes_filter(
            font_filter, is_unseen=is_unseen, has_gt=gt_entry is not None
        ):
            continue

        abs_path = Path(font_ref.path).resolve()
        try:
            rel_path = abs_path.relative_to(root_resolved)
        except ValueError:
            rel_path = Path(abs_path.name)

        ref_indices: tuple[int, ...] = ()
        ref_chars: tuple[str, ...] = ()
        if mode == "str":
            font_preferred, max_preferred = _resolve_preferred_refs(
                preferred_set=preferred_set,
                target_codepoint=target_codepoint,
                target_char_idx=char_idx,
                char_to_idx=char_to_idx,
                seed=seed + fidx,
            )
            ref_indices = _choose_style_refs(
                font_glyph_indices[fidx],
                char_targets_list,
                target_char_idx=char_idx,
                num_references=num_references,
                seed=seed + fidx,
                preferred_char_indices=font_preferred,
                max_preferred=max_preferred,
            )
            ref_chars = tuple(
                character_classes[char_targets_list[i]] for i in ref_indices
            )

        tasks.append(
            FontTask(
                font_idx=fidx,
                font_abs_path=abs_path,
                font_rel_path=rel_path,
                face_index=font_ref.face_index,
                font_split="unseen" if is_unseen else "seen",
                target_split=gt_entry[0] if gt_entry is not None else "missing",
                gt_dataset_idx=gt_entry[1] if gt_entry is not None else None,
                style_ref_dataset_indices=ref_indices,
                style_ref_chars=ref_chars,
            )
        )

    return tasks, char_seen


def _choose_style_refs(
    candidates: list[int],
    char_targets: Sequence[int],
    *,
    target_char_idx: int,
    num_references: int,
    seed: int,
    preferred_char_indices: Sequence[int] = (),
    max_preferred: int | None = None,
) -> tuple[int, ...]:
    if not candidates:
        msg = "Font has no glyphs available in dataset for style references"
        raise ValueError(msg)

    non_target = [i for i in candidates if char_targets[i] != target_char_idx]
    pool = non_target or candidates

    chosen: list[int] = []
    preferred_limit = (
        num_references
        if max_preferred is None
        else min(max_preferred, num_references)
    )
    if preferred_char_indices and preferred_limit > 0:
        char_to_idx: dict[int, int] = {}
        for idx in pool:
            char_to_idx.setdefault(char_targets[idx], idx)
        for pref_c in preferred_char_indices:
            if len(chosen) >= preferred_limit:
                break
            if pref_c in char_to_idx and char_to_idx[pref_c] not in chosen:
                chosen.append(char_to_idx[pref_c])

    remaining_pool = [idx for idx in pool if idx not in chosen]
    gen = torch.Generator().manual_seed(seed)

    if len(chosen) < num_references:
        need = num_references - len(chosen)
        if len(remaining_pool) >= need:
            perm = torch.randperm(len(remaining_pool), generator=gen)[:need].tolist()
            chosen.extend(remaining_pool[p] for p in perm)
        else:
            chosen.extend(remaining_pool)
            still_need = num_references - len(chosen)
            draws = torch.randint(len(pool), (still_need,), generator=gen).tolist()
            chosen.extend(pool[d] for d in draws)

    return tuple(chosen[:num_references])


class _StrRefLoaderDataset(Dataset[tuple[int, Tensor, Tensor]]):
    def __init__(
        self,
        dataset: CodepointDataset,
        tasks: Sequence[FontTask],
        max_len: int,
    ) -> None:
        self.dataset = dataset
        self.tasks = tasks
        self.max_len = max_len
        self.transform = get_vae_transform("eval", max_len)

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, index: int) -> tuple[int, Tensor, Tensor]:
        task = self.tasks[index]
        num_refs = len(task.style_ref_dataset_indices)
        types = torch.full(
            (num_refs, self.max_len), ElementType.PAD.value, dtype=torch.long
        )
        coords = torch.zeros((num_refs, self.max_len, 6), dtype=torch.float32)
        for r, ds_idx in enumerate(task.style_ref_dataset_indices):
            sample = cast(
                "CodepointData[Outline]", self.transform(self.dataset[ds_idx])
            )
            outline = sample.data
            end = min(outline.num_elements, self.max_len)
            types[r, :end] = outline.types[:end]
            coords[r, :end] = outline.coords[:end]
        return index, types, coords


def _format_ref_chars(chars: Sequence[str]) -> str:
    parts = []
    for ch in chars:
        cp = ord(ch)
        if ch.isprintable() and ch not in {",", '"', "\n", "\r"}:
            parts.append(f"{ch}(U+{cp:04X})")
        else:
            parts.append(f"U+{cp:04X}")
    return ";".join(parts)


def _export_batch(
    ctx: _ExportContext,
    batch_tasks: Sequence[FontTask],
    logits: Tensor,
    predicted_coords: Tensor,
) -> tuple[list[dict[str, object]], int, list[float]]:
    pred_outlines = outlines_from_tensors(
        logits.argmax(-1),
        predicted_coords,
        representation=ctx.representation,
    )
    rows: list[dict[str, object]] = []
    valid_count = 0
    chamfer_values: list[float] = []

    for task, pred_outline in zip(batch_tasks, pred_outlines, strict=True):
        upem = read_font_upem(task.font_abs_path, task.face_index)
        gt_outline: Outline | None = None
        if task.gt_dataset_idx is not None:
            gt_sample = cast(
                "CodepointData[Outline]",
                ctx.eval_transform(ctx.dataset[task.gt_dataset_idx]),
            )
            gt_outline = gt_sample.data

        stem_rel = task.font_rel_path.with_suffix("")
        svg_rel = Path("svg") / stem_rel.with_suffix(".svg")
        compare_rel = Path("compare") / stem_rel.with_suffix(".svg")
        glif_rel = Path("glif") / stem_rel.with_suffix(".glif")

        svg_abs = ctx.svg_root / stem_rel.with_suffix(".svg")
        compare_abs = ctx.compare_root / stem_rel.with_suffix(".svg")
        glif_abs = ctx.glif_root / stem_rel.with_suffix(".glif")

        svg_abs.parent.mkdir(parents=True, exist_ok=True)
        compare_abs.parent.mkdir(parents=True, exist_ok=True)
        glif_abs.parent.mkdir(parents=True, exist_ok=True)

        title = (
            f"{task.font_rel_path} | U+{ctx.codepoint:04X} | "
            f"{ctx.mode.upper()} | {task.target_split}"
        )
        clean_svg, stats = render_clean_svg(pred_outline, upem=upem, title=title)
        comp_svg = render_comparison_svg(
            pred_outline, gt_outline, upem=upem, title=title
        )
        glif_xml = render_glif(
            pred_outline,
            codepoint=ctx.codepoint,
            glyph_name=ctx.glyph_name,
            upem=upem,
            stats=stats,
        )

        svg_abs.write_text(clean_svg, encoding="utf-8")
        compare_abs.write_text(comp_svg, encoding="utf-8")
        glif_abs.write_text(glif_xml, encoding="utf-8")

        if stats.valid:
            valid_count += 1

        cd = (
            compute_chamfer(pred_outline, gt_outline)
            if (gt_outline is not None and stats.valid)
            else None
        )
        if cd is not None:
            chamfer_values.append(cd)

        rows.append(
            {
                "font_idx": task.font_idx,
                "font_path": task.font_rel_path.as_posix(),
                "font_split": task.font_split,
                "has_ground_truth": task.gt_dataset_idx is not None,
                "target_split": task.target_split,
                "upem": upem,
                "valid_outline": stats.valid,
                "num_contours": stats.num_contours,
                "num_elements": stats.num_elements,
                "chamfer_distance": f"{cd:.6f}" if cd is not None else "",
                "style_ref_chars": _format_ref_chars(task.style_ref_chars),
                "svg_path": svg_rel.as_posix(),
                "compare_svg_path": compare_rel.as_posix(),
                "glif_path": glif_rel.as_posix(),
            }
        )

    return rows, valid_count, chamfer_values


def _iter_cls_batches(
    model: ClsLitFlow,
    tasks: Sequence[FontTask],
    *,
    char_idx: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
) -> Iterator[tuple[Sequence[FontTask], Tensor, Tensor]]:
    for start in range(0, len(tasks), batch_size):
        batch_tasks = tasks[start : start + batch_size]
        font_ids = torch.tensor(
            [t.font_idx for t in batch_tasks], dtype=torch.long, device=device
        )
        char_ids = torch.full(
            (len(batch_tasks),), char_idx, dtype=torch.long, device=device
        )
        gen = torch.Generator(device=device).manual_seed(seed + start)
        logits, predicted_coords = model.sample(
            font_ids,
            char_ids,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        )
        yield batch_tasks, logits, predicted_coords


def _iter_str_batches(
    model: StrLitFlow,
    dataset: CodepointDataset,
    tasks: Sequence[FontTask],
    *,
    char_idx: int,
    max_len: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
) -> Iterator[tuple[Sequence[FontTask], Tensor, Tensor]]:
    ref_ds = _StrRefLoaderDataset(dataset, tasks, max_len=max_len)
    loader = DataLoader(
        ref_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    for batch_indices, ref_types, ref_coords in loader:
        idx_list = batch_indices.tolist()
        batch_tasks = [tasks[i] for i in idx_list]
        ref_types_dev = ref_types.to(device=device, non_blocking=True)
        ref_coords_dev = ref_coords.to(device=device, non_blocking=True)
        char_ids = torch.full(
            (len(batch_tasks),), char_idx, dtype=torch.long, device=device
        )
        gen = torch.Generator(device=device).manual_seed(seed + idx_list[0])
        logits, predicted_coords = model.sample(
            ref_types_dev,
            ref_coords_dev,
            char_ids,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        )
        yield batch_tasks, logits, predicted_coords


def _load_model(
    checkpoint_path: Path, mode: Mode, device: torch.device
) -> ClsLitFlow | StrLitFlow:
    LOGGER.info("Loading model checkpoint %s...", checkpoint_path)
    model_cls: type[ClsLitFlow | StrLitFlow] = (
        ClsLitFlow if mode == "cls" else StrLitFlow
    )
    model = model_cls.load_from_checkpoint(
        checkpoint_path, map_location="cpu", compile_model=False
    )
    model.eval()
    return model.to(device)


def _validate_dataset_vocab(
    num_fonts: int, num_characters: int, hparams: dict[str, Any], mode: Mode
) -> None:
    if num_characters != int(hparams["num_characters"]):
        msg = (
            f"Character vocab mismatch: dataset has {num_characters}, "
            f"checkpoint expects {hparams['num_characters']}"
        )
        raise ValueError(msg)
    if mode == "cls" and num_fonts != int(hparams["num_fonts"]):
        msg = (
            f"Font vocab mismatch: dataset has {num_fonts}, "
            f"checkpoint expects {hparams['num_fonts']}"
        )
        raise ValueError(msg)


def _write_manifest(
    output_dir: Path,
    manifest_rows: Sequence[dict[str, object]],
    *,
    valid_count: int,
    chamfer_values: Sequence[float],
    elapsed: float,
) -> Path:
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    total = len(manifest_rows)
    mean_cd = (
        sum(chamfer_values) / len(chamfer_values) if chamfer_values else float("nan")
    )
    LOGGER.info(
        "Done in %.1fs | Generated=%d | Valid=%d/%d (%.1f%%) | "
        "Mean CD (GT present, n=%d)=%.4f",
        elapsed,
        total,
        valid_count,
        total,
        100.0 * valid_count / max(total, 1),
        len(chamfer_values),
        mean_cd,
    )
    LOGGER.info("Manifest written to %s", manifest_path)
    return manifest_path


def generate_glyphs(
    *,
    checkpoint_path: Path,
    mode: Mode | None,
    codepoint: int,
    output_dir: Path,
    fonts_root: Path = Path("third_party/google/fonts"),
    glyph_name: str | None = None,
    batch_size: int | None = None,
    num_workers: int = 0,
    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    seed: int = DEFAULT_SEED,
    limit: int | None = None,
    font_filter: FontFilter = "all",
    family_filter: str | None = None,
    ref_chars: str = "",
    precision: Precision = "bf16",
    device_str: str | None = None,
    hparams_path: Path | None = None,
) -> Path:
    hparams, datamodule_hparams = _load_checkpoint_hparams(checkpoint_path)
    detected_mode = _detect_mode_from_hparams(hparams, checkpoint_path)
    if mode is not None and mode != detected_mode:
        msg = (
            f"--mode {mode} does not match checkpoint {checkpoint_path} "
            f"(detected mode: {detected_mode})"
        )
        raise ValueError(msg)
    resolved_mode = detected_mode

    resolved_glyph_name = glyph_name or default_glyph_name(codepoint)
    resolved_batch_size = batch_size or (128 if resolved_mode == "cls" else 32)
    device = torch.device(
        device_str or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.set_float32_matmul_precision("high")

    dataset, max_len, num_references = _prepare_generation_dataset(
        checkpoint_path=checkpoint_path,
        model_hparams=hparams,
        datamodule_hparams=datamodule_hparams,
        hparams_path=hparams_path,
        fonts_root=fonts_root,
    )
    font_classes = dataset.font_classes
    character_classes = dataset.character_classes
    _validate_dataset_vocab(
        len(font_classes), len(character_classes), hparams, resolved_mode
    )

    target_char = chr(codepoint)
    char_to_idx = dict(
        zip(character_classes, range(len(character_classes)), strict=True)
    )
    if target_char not in char_to_idx:
        msg = (
            f"Codepoint U+{codepoint:04X} ({target_char!r}) "
            "is not in dataset vocabulary"
        )
        raise ValueError(msg)
    char_idx = char_to_idx[target_char]
    preferred_char_indices = [
        char_to_idx[ch] for ch in ref_chars if ch in char_to_idx
    ]

    tasks, char_seen = build_font_tasks(
        dataset,
        fonts_root=fonts_root,
        char_idx=char_idx,
        mode=resolved_mode,
        num_references=num_references,
        seed=seed,
        font_filter=font_filter,
        family_filter=family_filter,
        preferred_ref_char_indices=preferred_char_indices,
    )
    if not char_seen:
        LOGGER.warning(
            "U+%04X (%r) was in the UNSEEN character split during training; "
            "CLS/STR character embeddings for it are untrained!",
            codepoint,
            target_char,
        )
    if limit is not None:
        tasks = tasks[:limit]

    LOGGER.info(
        "Mode=%s | Target=U+%04X (%s) [char_idx=%d, seen=%s] | Fonts=%d | "
        "Device=%s | Precision=%s | Batch=%d",
        resolved_mode.upper(),
        codepoint,
        target_char,
        char_idx,
        char_seen,
        len(tasks),
        device,
        precision,
        resolved_batch_size,
    )

    model = _load_model(checkpoint_path, resolved_mode, device)
    representation = cast(
        "Representation", getattr(model, "representation", "svg")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ctx = _ExportContext(
        dataset=dataset,
        eval_transform=get_vae_transform(
            "eval", max_len, representation=representation
        ),
        mode=resolved_mode,
        representation=representation,
        codepoint=codepoint,
        glyph_name=resolved_glyph_name,
        svg_root=output_dir / "svg",
        compare_root=output_dir / "compare",
        glif_root=output_dir / "glif",
    )

    use_autocast = precision == "bf16" and device.type == "cuda"
    manifest_rows: list[dict[str, object]] = []
    valid_count = 0
    chamfer_values: list[float] = []
    done = 0
    total = len(tasks)
    start_time = time.perf_counter()

    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_autocast,
        ),
    ):
        batches = (
            _iter_cls_batches(
                cast("ClsLitFlow", model),
                tasks,
                char_idx=char_idx,
                batch_size=resolved_batch_size,
                device=device,
                seed=seed,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
            )
            if resolved_mode == "cls"
            else _iter_str_batches(
                cast("StrLitFlow", model),
                dataset,
                tasks,
                char_idx=char_idx,
                max_len=max_len,
                batch_size=resolved_batch_size,
                num_workers=num_workers,
                device=device,
                seed=seed,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
            )
        )
        for batch_tasks, logits, predicted_coords in batches:
            rows, batch_valid, batch_cds = _export_batch(
                ctx, batch_tasks, logits, predicted_coords
            )
            manifest_rows.extend(rows)
            valid_count += batch_valid
            chamfer_values.extend(batch_cds)
            done += len(batch_tasks)
            if done == total or done % max(resolved_batch_size * 4, 1) == 0:
                elapsed = time.perf_counter() - start_time
                LOGGER.info(
                    "  [%d/%d] %.1f glyphs/s (elapsed %.1fs)",
                    done,
                    total,
                    done / max(elapsed, 1e-6),
                    elapsed,
                )

    return _write_manifest(
        output_dir,
        manifest_rows,
        valid_count=valid_count,
        chamfer_values=chamfer_values,
        elapsed=time.perf_counter() - start_time,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a target glyph across Google Fonts using FlowVecFont.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a FlowVecFont CLS or STR checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--hparams",
        "--hparams-file",
        "--hparams-path",
        dest="hparams_path",
        type=Path,
        default=None,
        help=(
            "Path to the Lightning hparams.yaml (or its directory). "
            "Defaults to the hparams.yaml next to the checkpoint's checkpoints/ dir."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("cls", "str"),
        default=None,
        help="Conditioning mode (auto-detected from checkpoint if omitted).",
    )
    parser.add_argument(
        "--codepoint",
        default="U+20B9",
        help="Target character or Unicode codepoint (e.g. U+20B9, 0x20B9, ₹).",
    )
    parser.add_argument(
        "--glyph-name",
        default=None,
        help="Glyph name for exported .glif files (default: uniXXXX).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write svg/, compare/, glif/, and manifest.csv.",
    )
    parser.add_argument(
        "--fonts-root",
        type=Path,
        default=Path("third_party/google/fonts"),
        help="Path to Google Fonts checkout.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Inference batch size (default: 128 for cls, 32 for str).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes for STR reference loading (default: 0).",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=DEFAULT_NUM_INFERENCE_STEPS,
        help="Euler ODE integration steps.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=DEFAULT_GUIDANCE_SCALE,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Base RNG seed for sampling and STR reference selection.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit generation to the first N matching fonts (for smoke testing).",
    )
    parser.add_argument(
        "--filter",
        dest="font_filter",
        choices=("all", "missing", "present", "seen", "unseen"),
        default="all",
        help="Filter which fonts to generate.",
    )
    parser.add_argument(
        "--family-filter",
        help="Filter which font families to generate.",
    )
    parser.add_argument(
        "--ref-chars",
        default="",
        help=(
            "Optional preferred reference characters for STR mode (e.g. 'HOR$'). "
            "When omitted, defaults to category-matched references from "
            "default_ref_codepoints for the first two slots, filling remaining "
            "slots with seeded random glyphs from the font."
        ),
    )
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Inference autocast precision on CUDA.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device override (default: cuda if available else cpu).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    generate_glyphs(
        checkpoint_path=args.checkpoint,
        mode=args.mode,
        codepoint=parse_codepoint(args.codepoint),
        output_dir=args.output_dir,
        fonts_root=args.fonts_root,
        glyph_name=args.glyph_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        limit=args.limit,
        font_filter=args.font_filter,
        family_filter=args.family_filter,
        ref_chars=args.ref_chars,
        precision=args.precision,
        device_str=args.device,
        hparams_path=args.hparams_path,
    )


if __name__ == "__main__":
    main()
