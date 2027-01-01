"""Family grouping, axis-restricted VF loading, and fontquant metric caching."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import fontquant
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import TensorDataset, random_split
from torchfont import (
    CodepointData,
    CodepointSample,
    FontRef,
    GlyphRef,
    Outline,
    _torchfont,
)
from torchfont._glyph import _registered_axis_targets
from torchfont._ops import _restore

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchfont.datasets import CodepointDataset

# Numeric quantifiers cached by default whenever fontquant.rust_run executes.
# Storing all of these costs almost nothing (rust_run computes them together)
# and avoids rebuilding the cache when adding width/slant/parametric metrics.
DEFAULT_CACHE_METRICS: tuple[str, ...] = (
    "appearance/weight",
    "appearance/weight_perceptual",
    "appearance/width",
    "appearance/slant",
    "appearance/x_height",
    "appearance/cap_height",
    "appearance/ascender",
    "appearance/descender",
    "appearance/roughness",
    "parametric/XOPQ",
    "parametric/YOPQ",
    "parametric/XTRA",
    "parametric/XOLC",
    "parametric/YOLC",
    "stroke_contrast/raycaster",
    "stroke_contrast/medial",
)

# Axes whose variation corresponds to slant/italic style. When none of these
# (nor "appearance/slant") are represented in the conditioning tuple, italic
# and upright faces of the same directory are separated into distinct families
# so they do not collide on identical weight values.
SLANT_AXES: frozenset[str] = frozenset({"slnt", "ital"})
SLANT_METRICS: frozenset[str] = frozenset({"appearance/slant"})

_SFNT_VERSIONS: frozenset[bytes] = frozenset(
    {b"\x00\x01\x00\x00", b"OTTO", b"true", b"typ1"}
)
_SFNT_HEADER_SIZE = 12
_SFNT_RECORD_SIZE = 16
_HEAD_MAC_STYLE_OFFSET = 44
_MAC_STYLE_ITALIC_BIT = 0x02
_LICENSE_DIRS: frozenset[str] = frozenset({"apache", "ofl", "ufl"})
_MIN_STOPS = 2


def read_is_italic(path: str | Path) -> bool:
    """Return True if the SFNT ``head.macStyle`` italic bit is set."""
    ttf_path = Path(path)
    try:
        with ttf_path.open("rb") as f:
            header = f.read(_SFNT_HEADER_SIZE)
            if len(header) < _SFNT_HEADER_SIZE or header[:4] not in _SFNT_VERSIONS:
                return False
            num_tables = struct.unpack(">H", header[4:6])[0]
            records = f.read(num_tables * _SFNT_RECORD_SIZE)
            for offset in range(0, len(records), _SFNT_RECORD_SIZE):
                if records[offset : offset + 4] == b"head":
                    table_offset = struct.unpack(
                        ">I", records[offset + 8 : offset + 12]
                    )[0]
                    f.seek(table_offset + _HEAD_MAC_STYLE_OFFSET)
                    raw = f.read(2)
                    if len(raw) == 2:  # noqa: PLR2004
                        mac_style = struct.unpack(">H", raw)[0]
                        return bool(mac_style & _MAC_STYLE_ITALIC_BIT)
                    return False
    except OSError:
        return False
    return False


def font_rel_key(path: str | Path, root: str | Path | None = None) -> str:
    """Normalize a font path to a root-relative POSIX key when possible."""
    resolved = Path(path).expanduser().resolve()
    if root is not None:
        root_resolved = Path(root).expanduser().resolve()
        try:
            return resolved.relative_to(root_resolved).as_posix()
        except ValueError:
            pass
    return resolved.as_posix()


def family_key_for_font(
    path: str | Path,
    *,
    root: str | Path | None = None,
    split_italic: bool = True,
) -> str:
    """Derive a stable family key from a font path.

    For Google Fonts paths (``<license>/<family_dir>/<file>.ttf``) the base key
    is ``<license>/<family_dir>``. For other paths, the resolved parent
    directory is used. When ``split_italic=True``, appends ``:italic`` or
    ``:upright`` from ``head.macStyle`` so upright and italic styles do not
    collide when slant/italic is absent from the conditioning metrics.
    """
    resolved = Path(path).expanduser().resolve()
    base = resolved.parent.as_posix()
    if root is not None:
        root_resolved = Path(root).expanduser().resolve()
        try:
            rel = resolved.relative_to(root_resolved)
            if len(rel.parts) >= 2 and rel.parts[0] in _LICENSE_DIRS:  # noqa: PLR2004
                base = f"{rel.parts[0]}/{rel.parts[1]}"
            elif len(rel.parts) >= 2:  # noqa: PLR2004
                base = rel.parent.as_posix()
            else:
                base = resolved.stem
        except ValueError:
            pass
    if not split_italic:
        return base
    suffix = "italic" if read_is_italic(resolved) else "upright"
    return f"{base}:{suffix}"


@dataclass(frozen=True)
class FamilyMapping:
    """Mapping from dataset-local ``font_idx`` to deduplicated ``family_idx``."""

    family_classes: tuple[str, ...]
    font_to_family: tuple[int, ...]

    @property
    def num_families(self) -> int:
        return len(self.family_classes)

    @property
    def family_class_to_idx(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.family_classes)}


def build_family_mapping(
    font_refs: Sequence[FontRef],
    *,
    root: str | Path | None = None,
    split_italic: bool = True,
) -> FamilyMapping:
    """Group font faces into deterministic sorted family classes."""
    per_font_keys = [
        family_key_for_font(ref.path, root=root, split_italic=split_italic)
        for ref in font_refs
    ]
    unique_keys = tuple(sorted(set(per_font_keys)))
    key_to_idx = {key: idx for idx, key in enumerate(unique_keys)}
    font_to_family = tuple(key_to_idx[key] for key in per_font_keys)
    return FamilyMapping(
        family_classes=unique_keys,
        font_to_family=font_to_family,
    )


def split_indices_by_family(
    dataset: CodepointDataset[Any],
    family_mapping: FamilyMapping,
    *,
    font_test_split: float,
    char_test_split: float,
    val_split: float,
    test_split: float,
    seed: int,
) -> dict[str, Tensor]:
    """Split dataset indices holding out entire families rather than single TTFs."""
    generator = torch.Generator().manual_seed(seed)
    num_families = family_mapping.num_families
    num_chars = len(dataset.character_classes)
    _, unseen_families = random_split(
        TensorDataset(torch.arange(num_families)),
        [1 - font_test_split, font_test_split],
        generator=generator,
    )
    _, unseen_chars = random_split(
        TensorDataset(torch.arange(num_chars)),
        [1 - char_test_split, char_test_split],
        generator=generator,
    )
    seen_family_classes = torch.ones(num_families, dtype=torch.bool)
    seen_family_classes[unseen_families.indices] = False
    seen_char_classes = torch.ones(num_chars, dtype=torch.bool)
    seen_char_classes[unseen_chars.indices] = False

    font_to_family_t = torch.tensor(family_mapping.font_to_family, dtype=torch.long)
    family_targets = font_to_family_t[dataset.font_targets]
    char_targets = dataset.character_targets
    seen_families = seen_family_classes[family_targets]
    seen_chars = seen_char_classes[char_targets]
    sfsc = torch.nonzero(seen_families & seen_chars).flatten()
    train, val, test = random_split(
        TensorDataset(sfsc),
        [1 - val_split - test_split, val_split, test_split],
        generator=generator,
    )
    splits = {
        "train": sfsc[train.indices],
        "val": sfsc[val.indices],
        "sfsc": sfsc[test.indices],
        "sfuc": torch.nonzero(seen_families & ~seen_chars).flatten(),
        "ufsc": torch.nonzero(~seen_families & seen_chars).flatten(),
        "ufuc": torch.nonzero(~seen_families & ~seen_chars).flatten(),
    }
    for name in ("sfuc", "ufsc", "ufuc"):
        indices = splits[name]
        splits[name] = indices[torch.randperm(len(indices), generator=generator)]
    return splits


def font_variation_axes(
    font_path: str | Path, face_index: int = 0
) -> tuple[tuple[str, float, float, float], ...]:
    """Return ``(tag, min, default, max)`` tuples for a font face."""
    raw_axes = _torchfont.variation_axes(str(font_path), face_index)
    return tuple(
        (str(tag), float(minimum), float(default), float(maximum))
        for tag, minimum, default, maximum in raw_axes
    )


class AxisSampledLoadGlyph:
    """Load glyphs while randomizing ONLY the configured variation axes.

    Any variable-font axis not listed in ``sample_axes`` is pinned to its
    default value so the sampled outline never varies along unconditioned axes.
    """

    def __init__(
        self,
        *,
        sample_axes: Sequence[str] = (),
        mode: Literal["default", "random"] = "default",
    ) -> None:
        if mode not in {"default", "random"}:
            msg = f"Unsupported load mode: {mode!r}"
            raise ValueError(msg)
        self.sample_axes: tuple[str, ...] = tuple(dict.fromkeys(sample_axes))
        self._sample_axis_set: frozenset[str] = frozenset(self.sample_axes)
        self.mode = mode
        self._axes_cache: dict[
            tuple[str, int], tuple[tuple[str, float, float, float], ...]
        ] = {}

    def _get_axes(
        self, ref: GlyphRef
    ) -> tuple[tuple[str, float, float, float], ...]:
        key = (ref.font.path, ref.font.face_index)
        axes = self._axes_cache.get(key)
        if axes is None:
            axes = font_variation_axes(ref.font.path, ref.font.face_index)
            self._axes_cache[key] = axes
        return axes

    def sample_location(
        self,
        ref: GlyphRef,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, float] | None:
        """Build a variation location dict sampling only ``self.sample_axes``."""
        axes = self._get_axes(ref)
        if not axes:
            return None
        if self.mode == "default" or not self._sample_axis_set:
            return {tag: default for tag, _min, default, _max in axes}

        location: dict[str, float] = {}
        for tag, minimum, default, maximum in axes:
            if tag in self._sample_axis_set and maximum > minimum:
                val = (
                    torch.empty(())
                    .uniform_(minimum, maximum, generator=generator)
                    .item()
                )
                location[tag] = float(val)
            else:
                location[tag] = default
        return location

    def __call__(
        self,
        sample: CodepointSample,
        *,
        location: dict[str, float] | None = None,
        generator: torch.Generator | None = None,
    ) -> CodepointData[Outline]:
        ref = sample.ref
        requested = (
            location
            if location is not None
            else self.sample_location(ref, generator=generator)
        )
        (raw_types, raw_coords), location_items, axis_values = _torchfont.load_glyph(
            ref.font.path,
            ref.font.face_index,
            ref.glyph_id,
            requested,
        )
        outline = Outline(*_restore(raw_types, raw_coords))
        realized_location = {str(k): float(v) for k, v in location_items}
        return CodepointData(
            data=outline,
            ref=ref,
            location=realized_location,
            codepoint=sample.codepoint,
            font_idx=sample.font_idx,
            character_idx=sample.character_idx,
            **_registered_axis_targets(axis_values),
        )


def _axis_stops(
    minimum: float, default: float, maximum: float, num_stops: int
) -> tuple[float, ...]:
    if num_stops < _MIN_STOPS or maximum <= minimum:
        return (float(default),)
    grid = np.linspace(minimum, maximum, num_stops, dtype=np.float64).tolist()
    if all(abs(stop - default) > 1e-3 * (maximum - minimum) for stop in grid):
        grid.append(float(default))
    return tuple(sorted(float(v) for v in grid))


def _coerce_metric_float(raw: object) -> float:
    if isinstance(raw, bool):
        return float(int(raw))
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else float("nan")
    return float("nan")


def _extract_rust_metrics(
    raw: dict[str, Any], metric_names: Sequence[str]
) -> dict[str, float]:
    return {name: _coerce_metric_float(raw.get(name)) for name in metric_names}


def _axis_bracket(
    axis_stops: tuple[float, ...], coord: float
) -> tuple[int, int, float]:
    arr = np.asarray(axis_stops, dtype=np.float64)
    if len(arr) == 1 or coord <= arr[0]:
        return 0, 0, 0.0
    if coord >= arr[-1]:
        last = len(arr) - 1
        return last, last, 0.0
    hi = int(np.searchsorted(arr, coord, side="right"))
    lo = hi - 1
    span = float(arr[hi] - arr[lo])
    alpha = float((coord - arr[lo]) / span) if span > 0.0 else 0.0
    return lo, hi, alpha


def _dlinear_interpolate(
    values: np.ndarray,
    stops: tuple[tuple[float, ...], ...],
    coords: Sequence[float],
) -> float:
    """Piecewise d-linear interpolation over an N-D tensor with NaN fallback."""
    if values.ndim == 0:
        val = float(values.item())
        return val if math.isfinite(val) else float("nan")

    brackets = [
        _axis_bracket(axis_stops, coord)
        for axis_stops, coord in zip(stops, coords, strict=True)
    ]
    weighted_sum = 0.0
    total_weight = 0.0
    for mask in range(1 << len(brackets)):
        idx_list: list[int] = []
        weight = 1.0
        for axis_i, (lo, hi, alpha) in enumerate(brackets):
            if (mask >> axis_i) & 1:
                idx_list.append(hi)
                weight *= alpha
            else:
                idx_list.append(lo)
                weight *= 1.0 - alpha
        if weight == 0.0:
            continue
        corner = float(values[tuple(idx_list)])
        if math.isfinite(corner):
            weighted_sum += weight * corner
            total_weight += weight
    return weighted_sum / total_weight if total_weight > 0.0 else float("nan")


@dataclass(frozen=True)
class FontQuantEntry:
    """Cached fontquant measurements over a font's sampled variation grid."""

    axes: tuple[str, ...]
    stops: tuple[tuple[float, ...], ...]
    metrics: dict[str, np.ndarray]

    def lookup(
        self,
        location: dict[str, float] | None,
        metric_names: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate requested metrics at ``location``."""
        loc = location or {}
        coords = [
            float(loc.get(tag, axis_stops[0]))
            for tag, axis_stops in zip(self.axes, self.stops, strict=True)
        ]
        vals = np.zeros(len(metric_names), dtype=np.float32)
        mask = np.zeros(len(metric_names), dtype=np.bool_)
        for i, name in enumerate(metric_names):
            grid = self.metrics.get(name)
            if grid is None:
                continue
            v = _dlinear_interpolate(grid, self.stops, coords)
            if math.isfinite(v):
                vals[i] = float(v)
                mask[i] = True
        return vals, mask

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "axes": list(self.axes),
            "stops": [list(s) for s in self.stops],
            "metrics": {
                name: _ndarray_to_json(arr) for name, arr in self.metrics.items()
            },
        }

    @classmethod
    def from_json_dict(cls, payload: dict[str, Any]) -> FontQuantEntry:
        axes = tuple(str(a) for a in payload["axes"])
        stops = tuple(tuple(float(v) for v in s) for s in payload["stops"])
        metrics = {
            str(name): _json_to_ndarray(raw)
            for name, raw in payload["metrics"].items()
        }
        return cls(axes=axes, stops=stops, metrics=metrics)


def _ndarray_to_json(arr: np.ndarray) -> Any:  # noqa: ANN401
    if arr.ndim == 0:
        v = float(arr.item())
        return v if math.isfinite(v) else None
    return [_ndarray_to_json(sub) for sub in arr]


def _json_to_ndarray(raw: Any) -> np.ndarray:  # noqa: ANN401
    if raw is None:
        return np.asarray(float("nan"), dtype=np.float32)
    if isinstance(raw, (int, float)):
        return np.asarray(float(raw), dtype=np.float32)
    return np.asarray(
        [_json_to_ndarray(item) for item in raw], dtype=np.float32
    )


def measure_font_grid(
    font_path: str | Path,
    *,
    sample_axes: Sequence[str] = ("wght",),
    num_stops: int | dict[str, int] = 9,
    metric_names: Sequence[str] = DEFAULT_CACHE_METRICS,
    face_index: int = 0,
) -> FontQuantEntry:
    """Measure a static or variable TTF on a grid over ``sample_axes``."""
    resolved = str(Path(font_path).expanduser().resolve())
    all_axes = font_variation_axes(resolved, face_index)
    axis_map = {tag: (mn, df, mx) for tag, mn, df, mx in all_axes}

    active_axes: list[str] = []
    stops_list: list[tuple[float, ...]] = []
    for tag in dict.fromkeys(sample_axes):
        if tag in axis_map:
            mn, df, mx = axis_map[tag]
            if mx > mn:
                k = num_stops.get(tag, 9) if isinstance(num_stops, dict) else num_stops
                active_axes.append(tag)
                stops_list.append(_axis_stops(mn, df, mx, k))

    if not active_axes:
        raw = fontquant.rust_run(resolved, location=None)
        extracted = _extract_rust_metrics(raw, metric_names)
        return FontQuantEntry(
            axes=(),
            stops=(),
            metrics={
                name: np.asarray(val, dtype=np.float32)
                for name, val in extracted.items()
            },
        )

    shape = tuple(len(s) for s in stops_list)
    grids = {name: np.full(shape, np.nan, dtype=np.float32) for name in metric_names}
    default_loc = {tag: df for tag, (_mn, df, _mx) in axis_map.items()}

    for multi_idx in np.ndindex(shape):
        loc = dict(default_loc)
        for axis_i, tag in enumerate(active_axes):
            loc[tag] = stops_list[axis_i][multi_idx[axis_i]]
        raw = fontquant.rust_run(resolved, location=loc)
        extracted = _extract_rust_metrics(raw, metric_names)
        for name, val in extracted.items():
            grids[name][multi_idx] = val

    return FontQuantEntry(
        axes=tuple(active_axes),
        stops=tuple(stops_list),
        metrics=grids,
    )


class FontQuantCache:
    """Fast lookup table for static and variable-font ``fontquant`` metrics."""

    def __init__(
        self,
        entries: dict[str, FontQuantEntry] | None = None,
        *,
        sample_axes: Sequence[str] = ("wght",),
        metric_names: Sequence[str] = DEFAULT_CACHE_METRICS,
        allow_live_fallback: bool = False,
    ) -> None:
        self.entries: dict[str, FontQuantEntry] = dict(entries or {})
        self.sample_axes: tuple[str, ...] = tuple(dict.fromkeys(sample_axes))
        self.metric_names: tuple[str, ...] = tuple(metric_names)
        self.allow_live_fallback = allow_live_fallback
        self._live_static_memo: dict[str, dict[str, float]] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def get_entry(
        self, font_path: str | Path, *, root: str | Path | None = None
    ) -> FontQuantEntry | None:
        raw_key = str(font_path)
        entry = self.entries.get(raw_key)
        if entry is not None:
            return entry
        rel = font_rel_key(font_path, root=root)
        entry = self.entries.get(rel)
        if entry is not None:
            return entry
        abs_key = str(Path(font_path).expanduser().resolve())
        return self.entries.get(abs_key)

    def lookup(
        self,
        font_path: str | Path,
        location: dict[str, float] | None,
        metric_names: Sequence[str],
        *,
        root: str | Path | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(values, valid_mask)`` for ``metric_names`` at ``location``."""
        entry = self.get_entry(font_path, root=root)
        if entry is not None:
            return entry.lookup(location, metric_names)

        if not self.allow_live_fallback:
            msg = (
                f"Font {font_rel_key(font_path, root=root)!r} not found in "
                "FontQuantCache (set allow_live_fallback=True or build the cache)"
            )
            raise KeyError(msg)

        resolved = str(Path(font_path).expanduser().resolve())
        axes = font_variation_axes(resolved, 0)
        if not axes:
            memo = self._live_static_memo.get(resolved)
            if memo is None:
                memo = _extract_rust_metrics(
                    fontquant.rust_run(resolved, location=None),
                    tuple(dict.fromkeys((*self.metric_names, *metric_names))),
                )
                self._live_static_memo[resolved] = memo
            extracted = memo
        else:
            loc = location or None
            extracted = _extract_rust_metrics(
                fontquant.rust_run(resolved, location=loc), metric_names
            )

        vals = np.zeros(len(metric_names), dtype=np.float32)
        mask = np.zeros(len(metric_names), dtype=np.bool_)
        for i, name in enumerate(metric_names):
            v = extracted.get(name, float("nan"))
            if math.isfinite(v):
                vals[i] = float(v)
                mask[i] = True
        return vals, mask

    def compute_metric_stats(
        self, metric_names: Sequence[str]
    ) -> dict[str, tuple[float, float]]:
        """Compute ``(mean, std)`` over all finite cached values per metric."""
        stats: dict[str, tuple[float, float]] = {}
        for name in metric_names:
            chunks = [
                arr.ravel()[np.isfinite(arr.ravel())]
                for entry in self.entries.values()
                if (arr := entry.metrics.get(name)) is not None
            ]
            if not chunks:
                stats[name] = (0.0, 1.0)
                continue
            combined = np.concatenate(chunks)
            if combined.size == 0:
                stats[name] = (0.0, 1.0)
                continue
            mean = float(combined.mean())
            std = float(combined.std())
            stats[name] = (mean, std if std > 1e-8 else 1.0)  # noqa: PLR2004
        return stats

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "sample_axes": list(self.sample_axes),
            "metric_names": list(self.metric_names),
            "entries": {
                key: entry.to_json_dict()
                for key, entry in sorted(self.entries.items())
            },
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        allow_live_fallback: bool = False,
    ) -> FontQuantCache:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = {
            str(key): FontQuantEntry.from_json_dict(entry_dict)
            for key, entry_dict in payload["entries"].items()
        }
        return cls(
            entries=entries,
            sample_axes=payload.get("sample_axes", ()),
            metric_names=payload.get("metric_names", DEFAULT_CACHE_METRICS),
            allow_live_fallback=allow_live_fallback,
        )


__all__ = [
    "DEFAULT_CACHE_METRICS",
    "SLANT_AXES",
    "SLANT_METRICS",
    "AxisSampledLoadGlyph",
    "FamilyMapping",
    "FontQuantCache",
    "FontQuantEntry",
    "build_family_mapping",
    "family_key_for_font",
    "font_rel_key",
    "font_variation_axes",
    "measure_font_grid",
    "read_is_italic",
    "split_indices_by_family",
]
