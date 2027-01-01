from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchfont import CodepointData, CodepointSample, ElementType, Outline
from torchfont import transforms as T
from torchfont.datasets import CodepointDataset

from flowvecfont.common.alignment import (
    DEFAULT_ALIGNMENT_TOL,
    encode_alignment_groups,
    extract_alignment_groups,
    extract_node_alignment_groups,
)
from flowvecfont.common.data import (
    AlignmentPreservingAffine,
    DropCondition,
    build_patterns,
    split_indices,
)
from flowvecfont.common.dataset_constants import resolve_codepoints
from flowvecfont.common.fontquant_data import (
    SLANT_AXES,
    SLANT_METRICS,
    AxisSampledLoadGlyph,
    FamilyMapping,
    FontQuantCache,
    build_family_mapping,
    split_indices_by_family,
)
from flowvecfont.common.geometry import DEFAULT_G1_EXACT_DEG
from flowvecfont.common.nodes import NodeType, outline_to_nodes

TEST_SPLITS = ("sfsc",)

type ClsBatch = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
type FamilyMetricsClsBatch = tuple[
    Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor
]


@dataclass(frozen=True)
class FamilyMetricsSample:
    """Loaded glyph paired with its deduplicated family ID and fontquant metrics."""

    sample: CodepointData[Outline]
    family_idx: int
    metrics: np.ndarray
    metrics_mask: np.ndarray


class ClsTransform(nn.Module):
    """Canonical alignment-preserving glyph transform for CLS training & eval."""

    def __init__(
        self,
        mode: Literal["train", "eval"],
        max_len: int = 256,
        *,
        uncond_prob: float = 0.1,
        scale_x: tuple[float, float] = (0.98, 1.02),
        scale_y: tuple[float, float] = (0.98, 1.02),
        translate: tuple[float, float] = (0.02, 0.02),
        conditioning_mode: Literal["font", "family_metrics"] = "font",
        sample_axes: Sequence[str] = (),
        metric_names: Sequence[str] = (),
        font_to_family: Sequence[int] | None = None,
        fontquant_cache: FontQuantCache | None = None,
        family_drop_prob: float = 0.0,
        root: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.uncond_prob = uncond_prob
        self.conditioning_mode = conditioning_mode
        self.metric_names = tuple(metric_names)
        self.font_to_family = (
            tuple(font_to_family) if font_to_family is not None else None
        )
        self.fontquant_cache = fontquant_cache
        self.family_drop_prob = family_drop_prob
        self.root = Path(root).expanduser().resolve() if root is not None else None

        if conditioning_mode == "family_metrics":
            self.load_glyph: Callable[[CodepointSample], CodepointData[Outline]] = (
                AxisSampledLoadGlyph(
                    sample_axes=sample_axes,
                    mode="random" if mode == "train" else "default",
                )
            )
        else:
            self.load_glyph = cast(
                "Callable[[CodepointSample], CodepointData[Outline]]",
                T.LoadGlyph(location="default"),
            )
        self.preprocess = T.Compose(
            [
                T.RemoveOverlaps(),
                T.QuadToCubic(merge_curves=True),
            ]
        )
        self.alignment_preserving_affine = (
            AlignmentPreservingAffine(
                scale_x=scale_x,
                scale_y=scale_y,
                translate=translate,
            )
            if mode == "train"
            else None
        )
        self.normalize = T.Compose(
            [
                T.NormalizeWinding(),
                T.NormalizeSubpathStartPoints(),
                T.NormalizeSubpathOrder(),
                T.TruncateSubpaths(max_length=max_len),
            ]
        )
        self.drop_condition = DropCondition()

    def forward(  # ty: ignore[invalid-mutable-override]
        self, sample: CodepointSample
    ) -> CodepointData[Outline] | FamilyMetricsSample:
        loaded = self.load_glyph(sample)
        loaded = cast("CodepointData[Outline]", self.preprocess(loaded))
        if self.alignment_preserving_affine is not None:
            loaded = cast(
                "CodepointData[Outline]",
                self.alignment_preserving_affine(loaded),
            )
        loaded = cast("CodepointData[Outline]", self.normalize(loaded))

        if self.conditioning_mode == "font":
            if self.mode == "train" and torch.rand(()) < self.uncond_prob:
                loaded = self.drop_condition(loaded)
            return loaded

        if self.font_to_family is None or self.fontquant_cache is None:
            msg = (
                "family_metrics mode requires both font_to_family and fontquant_cache"
            )
            raise ValueError(msg)

        family_idx = self.font_to_family[loaded.font_idx]
        metrics, metrics_mask = self.fontquant_cache.lookup(
            loaded.ref.font.path,
            loaded.location,
            self.metric_names,
            root=self.root,
        )

        if self.mode == "train":
            if torch.rand(()) < self.uncond_prob:
                loaded = self.drop_condition(loaded)
                family_idx = -1
                metrics = np.zeros_like(metrics)
                metrics_mask = np.zeros_like(metrics_mask)
            elif self.family_drop_prob > 0.0 and torch.rand(()) < self.family_drop_prob:
                family_idx = -1

        return FamilyMetricsSample(
            sample=loaded,
            family_idx=family_idx,
            metrics=metrics,
            metrics_mask=metrics_mask,
        )


def get_transform(
    mode: Literal["train", "eval"],
    max_len: int = 256,
    *,
    uncond_prob: float = 0.1,
    conditioning_mode: Literal["font", "family_metrics"] = "font",
    sample_axes: Sequence[str] = (),
    metric_names: Sequence[str] = (),
    font_to_family: Sequence[int] | None = None,
    fontquant_cache: FontQuantCache | None = None,
    family_drop_prob: float = 0.0,
    root: str | Path | None = None,
) -> ClsTransform:
    return ClsTransform(
        mode,
        max_len,
        uncond_prob=uncond_prob,
        conditioning_mode=conditioning_mode,
        sample_axes=sample_axes,
        metric_names=metric_names,
        font_to_family=font_to_family,
        fontquant_cache=fontquant_cache,
        family_drop_prob=family_drop_prob,
        root=root,
    )


def _encode_sample_outline(
    sample: CodepointData[Outline],
    *,
    max_len: int,
    representation: Literal["svg", "node"],
    smooth_tol_deg: float,
    alignment_tol: float,
    include_alignment: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, float]:
    pad_id = NodeType.PAD.value if representation == "node" else ElementType.PAD.value
    row_types = torch.full((max_len,), pad_id, dtype=torch.long)
    row_coords = torch.zeros((max_len, 6), dtype=torch.float32)
    xg = torch.zeros((max_len,), dtype=torch.long)
    yg = torch.zeros((max_len,), dtype=torch.long)
    tan_theta = 0.0

    if representation == "node":
        nodes = outline_to_nodes(
            sample.data, smooth_tol_deg=smooth_tol_deg, max_len=max_len
        )
        end = min(nodes.num_elements, max_len)
        row_types[:end] = nodes.types[:end]
        row_coords[:end] = nodes.coords[:end]
        if include_alignment:
            groups = extract_node_alignment_groups(
                nodes,
                slant_deg=sample.slant,
                tol=alignment_tol,
                max_len=max_len,
            )
            xg, yg = encode_alignment_groups(groups, max_len)
            tan_theta = groups.tan_theta
    else:
        outline = sample.data
        end = min(outline.num_elements, max_len)
        row_types[:end] = outline.types[:end]
        row_coords[:end] = outline.coords[:end]
        if include_alignment:
            groups = extract_alignment_groups(
                outline,
                slant_deg=sample.slant,
                tol=alignment_tol,
                max_len=max_len,
            )
            xg, yg = encode_alignment_groups(groups, max_len)
            tan_theta = groups.tan_theta

    return row_types, row_coords, xg, yg, tan_theta


def _collate_fn(
    batch: Sequence[CodepointData[Outline]],
    max_len: int,
    representation: Literal["svg", "node"] = "svg",
    smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
    alignment_tol: float = DEFAULT_ALIGNMENT_TOL,
) -> ClsBatch:
    batch_size = len(batch)
    pad_id = NodeType.PAD.value if representation == "node" else ElementType.PAD.value
    types = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    coords = torch.zeros((batch_size, max_len, 6), dtype=torch.float32)
    font_ids = torch.empty(batch_size, dtype=torch.long)
    char_ids = torch.empty(batch_size, dtype=torch.long)
    x_group_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    y_group_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    tan_thetas = torch.zeros(batch_size, dtype=torch.float32)

    for i, sample in enumerate(batch):
        font_ids[i] = sample.font_idx
        char_ids[i] = sample.character_idx
        is_cond = sample.font_idx >= 0 and sample.character_idx >= 0
        t_row, c_row, xg, yg, tan_t = _encode_sample_outline(
            sample,
            max_len=max_len,
            representation=representation,
            smooth_tol_deg=smooth_tol_deg,
            alignment_tol=alignment_tol,
            include_alignment=is_cond,
        )
        types[i] = t_row
        coords[i] = c_row
        x_group_ids[i] = xg
        y_group_ids[i] = yg
        tan_thetas[i] = tan_t

    return (
        types,
        coords,
        font_ids,
        char_ids,
        x_group_ids,
        y_group_ids,
        tan_thetas,
    )


def _collate_family_metrics_fn(
    batch: Sequence[FamilyMetricsSample],
    max_len: int,
    num_metrics: int,
    representation: Literal["svg", "node"] = "svg",
    smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
    alignment_tol: float = DEFAULT_ALIGNMENT_TOL,
) -> FamilyMetricsClsBatch:
    batch_size = len(batch)
    pad_id = NodeType.PAD.value if representation == "node" else ElementType.PAD.value
    types = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    coords = torch.zeros((batch_size, max_len, 6), dtype=torch.float32)
    family_ids = torch.empty(batch_size, dtype=torch.long)
    char_ids = torch.empty(batch_size, dtype=torch.long)
    metrics = torch.zeros((batch_size, num_metrics), dtype=torch.float32)
    metrics_mask = torch.zeros((batch_size, num_metrics), dtype=torch.bool)
    x_group_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    y_group_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    tan_thetas = torch.zeros(batch_size, dtype=torch.float32)

    for i, item in enumerate(batch):
        sample = item.sample
        family_ids[i] = item.family_idx
        char_ids[i] = sample.character_idx
        if num_metrics > 0:
            metrics[i] = torch.from_numpy(item.metrics)
            metrics_mask[i] = torch.from_numpy(item.metrics_mask)
        is_cond = sample.character_idx >= 0
        t_row, c_row, xg, yg, tan_t = _encode_sample_outline(
            sample,
            max_len=max_len,
            representation=representation,
            smooth_tol_deg=smooth_tol_deg,
            alignment_tol=alignment_tol,
            include_alignment=is_cond,
        )
        types[i] = t_row
        coords[i] = c_row
        x_group_ids[i] = xg
        y_group_ids[i] = yg
        tan_thetas[i] = tan_t

    return (
        types,
        coords,
        family_ids,
        char_ids,
        metrics,
        metrics_mask,
        x_group_ids,
        y_group_ids,
        tan_thetas,
    )


def get_collate_fn(
    max_len: int = 256,
    *,
    representation: Literal["svg", "node"] = "svg",
    smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
    alignment_tol: float = DEFAULT_ALIGNMENT_TOL,
) -> Callable[[Sequence[CodepointData[Outline]]], ClsBatch]:
    return partial(
        _collate_fn,
        max_len=max_len,
        representation=representation,
        smooth_tol_deg=smooth_tol_deg,
        alignment_tol=alignment_tol,
    )


def get_family_metrics_collate_fn(
    max_len: int = 256,
    *,
    num_metrics: int = 1,
    representation: Literal["svg", "node"] = "svg",
    smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
    alignment_tol: float = DEFAULT_ALIGNMENT_TOL,
) -> Callable[[Sequence[FamilyMetricsSample]], FamilyMetricsClsBatch]:
    return partial(
        _collate_family_metrics_fn,
        max_len=max_len,
        num_metrics=num_metrics,
        representation=representation,
        smooth_tol_deg=smooth_tol_deg,
        alignment_tol=alignment_tol,
    )


def _resolve_split_italic(
    sample_axes: Sequence[str],
    metric_names: Sequence[str],
    *,
    split_italic_families: bool | None,
) -> bool:
    if split_italic_families is not None:
        return split_italic_families
    has_slant = bool(
        (set(sample_axes) & SLANT_AXES) or (set(metric_names) & SLANT_METRICS)
    )
    return not has_slant


def _load_or_init_fontquant_cache(
    cache_path: str | Path | None,
    *,
    sample_axes: Sequence[str],
    metric_names: Sequence[str],
) -> FontQuantCache:
    if cache_path is None:
        return FontQuantCache(
            entries={},
            sample_axes=sample_axes,
            metric_names=metric_names,
            allow_live_fallback=True,
        )
    cache = FontQuantCache.load(cache_path, allow_live_fallback=False)
    missing_axes = set(sample_axes) - set(cache.sample_axes)
    if missing_axes:
        msg = (
            f"FontQuantCache {cache_path} was built for axes {cache.sample_axes} "
            f"but requested sample_axes includes {sorted(missing_axes)}"
        )
        raise ValueError(msg)
    return cache


class GoogleFontsDataModule(LightningDataModule):
    def __init__(
        self,
        root: str = "third_party/google/fonts",
        max_len: int = 256,
        batch_size: int = 256,
        num_workers: int = 4,
        val_split: float = 0.01,
        test_split: float = 0.01,
        font_test_split: float = 0.05,
        char_test_split: float = 0.05,
        seed: int = 37414078,
        uncond_prob: float = 0.1,
        representation: Literal["svg", "node"] = "svg",
        smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
        alignment_tol: float = DEFAULT_ALIGNMENT_TOL,
        families: Sequence[str] | str | None = None,
        families_file: str | Path | None = None,
        codepoints: str | Sequence[int] | None = None,
        *,
        clean_google_fonts: bool = True,
        conditioning_mode: Literal["font", "family_metrics"] = "font",
        sample_axes: Sequence[str] = ("wght",),
        metric_names: Sequence[str] = ("appearance/weight",),
        fontquant_cache: str | Path | None = None,
        split_italic_families: bool | None = None,
        family_drop_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.representation = representation
        self.smooth_tol_deg = smooth_tol_deg
        self.alignment_tol = alignment_tol
        self.conditioning_mode = conditioning_mode
        self.sample_axes = (
            tuple(dict.fromkeys(sample_axes))
            if conditioning_mode == "family_metrics"
            else ()
        )
        self.metric_names: list[str] = (
            list(metric_names) if conditioning_mode == "family_metrics" else []
        )
        self.num_metrics = len(self.metric_names)

        patterns = build_patterns(
            families,
            families_file=families_file,
            root=root,
            clean_google_fonts=clean_google_fonts,
        )
        resolved_codepoints = resolve_codepoints(codepoints)

        self.family_mapping: FamilyMapping | None = None
        self.fontquant_cache: FontQuantCache | None = None

        if conditioning_mode == "family_metrics":
            index_ds = CodepointDataset(
                root=root,
                codepoints=resolved_codepoints,
                max_length=max_len,
                patterns=patterns,
            )
            split_italic = _resolve_split_italic(
                self.sample_axes,
                self.metric_names,
                split_italic_families=split_italic_families,
            )
            self.family_mapping = build_family_mapping(
                index_ds.font_classes, root=root, split_italic=split_italic
            )
            self.fontquant_cache = _load_or_init_fontquant_cache(
                fontquant_cache,
                sample_axes=self.sample_axes,
                metric_names=self.metric_names,
            )
            train_transform = get_transform(
                "train",
                max_len,
                uncond_prob=uncond_prob,
                conditioning_mode="family_metrics",
                sample_axes=self.sample_axes,
                metric_names=self.metric_names,
                font_to_family=self.family_mapping.font_to_family,
                fontquant_cache=self.fontquant_cache,
                family_drop_prob=family_drop_prob,
                root=root,
            )
            eval_transform = get_transform(
                "eval",
                max_len,
                conditioning_mode="family_metrics",
                sample_axes=self.sample_axes,
                metric_names=self.metric_names,
                font_to_family=self.family_mapping.font_to_family,
                fontquant_cache=self.fontquant_cache,
                root=root,
            )
        else:
            train_transform = get_transform("train", max_len, uncond_prob=uncond_prob)
            eval_transform = get_transform("eval", max_len)

        train_full = CodepointDataset(
            root=root,
            codepoints=resolved_codepoints,
            max_length=max_len,
            patterns=patterns,
            transform=train_transform,
        )
        eval_full = CodepointDataset(
            root=root,
            codepoints=resolved_codepoints,
            max_length=max_len,
            patterns=patterns,
            transform=eval_transform,
        )

        self.num_fonts = len(train_full.font_classes)
        self.num_characters = len(train_full.character_classes)
        self.font_classes = train_full.font_classes
        self.character_classes = train_full.character_classes
        if self.family_mapping is not None:
            self.num_families = self.family_mapping.num_families
            self.family_classes = list(self.family_mapping.family_classes)
            stats = (
                self.fontquant_cache.compute_metric_stats(self.metric_names)
                if self.fontquant_cache is not None
                else {}
            )
            self.metric_means: list[float] = [
                stats.get(name, (0.0, 1.0))[0] for name in self.metric_names
            ]
            self.metric_stds: list[float] = [
                stats.get(name, (0.0, 1.0))[1] for name in self.metric_names
            ]
            splits = split_indices_by_family(
                train_full,
                self.family_mapping,
                font_test_split=font_test_split,
                char_test_split=char_test_split,
                val_split=val_split,
                test_split=test_split,
                seed=seed,
            )
        else:
            self.num_families = self.num_fonts
            self.family_classes = [ref.path for ref in self.font_classes]
            self.metric_means = []
            self.metric_stds = []
            splits = split_indices(
                train_full,
                font_test_split=font_test_split,
                char_test_split=char_test_split,
                val_split=val_split,
                test_split=test_split,
                seed=seed,
            )
        self.num_condition_ids = self.num_families

        self.train_dataset = Subset(train_full, splits["train"].tolist())
        self.val_dataset = Subset(eval_full, splits["val"].tolist())
        self.test_datasets = {
            name: Subset(eval_full, splits[name].tolist()) for name in TEST_SPLITS
        }

        self.save_hyperparameters(
            {
                "dataset_len": len(train_full),
                "train_len": len(self.train_dataset),
                "val_len": len(self.val_dataset),
                "test_len": {
                    name: len(dataset) for name, dataset in self.test_datasets.items()
                },
                "num_fonts": self.num_condition_ids,
                "num_font_files": self.num_fonts,
                "num_families": self.num_families,
                "num_characters": self.num_characters,
                "num_metrics": self.num_metrics,
                "metric_names": self.metric_names,
            }
        )

    def _dataloader(
        self, dataset: Dataset, *, shuffle: bool, drop_last: bool = False
    ) -> DataLoader:
        collate_fn: Callable[..., object] = (
            get_family_metrics_collate_fn(
                self.max_len,
                num_metrics=self.num_metrics,
                representation=self.representation,
                smooth_tol_deg=self.smooth_tol_deg,
                alignment_tol=self.alignment_tol,
            )
            if self.conditioning_mode == "family_metrics"
            else get_collate_fn(
                self.max_len,
                representation=self.representation,
                smooth_tol_deg=self.smooth_tol_deg,
                alignment_tol=self.alignment_tol,
            )
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            collate_fn=collate_fn,
        )

    def train_dataloader(self) -> DataLoader:
        return self._dataloader(self.train_dataset, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        return self._dataloader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> list[DataLoader]:
        return [
            self._dataloader(self.test_datasets[name], shuffle=False)
            for name in TEST_SPLITS
        ]
