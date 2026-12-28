import dataclasses
import unicodedata
from bisect import bisect_left
from collections.abc import Callable, Sequence
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Literal, cast, overload

import torch
from lightning.pytorch import LightningDataModule
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchfont import (
    CodepointData,
    CodepointSample,
    ElementType,
    Outline,
)
from torchfont import transforms as T
from torchfont.datasets import CodepointDataset
from torchfont.transforms import functional as tf

from flowvecfont.common.alignment import (
    DEFAULT_ALIGNMENT_TOL,
    encode_alignment_groups,
    extract_alignment_groups,
    scaled_slant_deg,
)
from flowvecfont.common.data import (
    DropCondition,
    build_patterns,
    split_indices,
)
from flowvecfont.common.dataset_constants import resolve_codepoints

TEST_SPLITS = ("sfsc", "ufsc")

_CURRENCY_CODEPOINTS = frozenset(ord(c) for c in "₹$£€¥¢¤")
_CURRENCY_REF_POOL = tuple(ord(c) for c in "REFP$£€2HOS")
_UPPER_REF_POOL = tuple(ord(c) for c in "HORSEAN")
_LOWER_REF_POOL = tuple(ord(c) for c in "noaeshr")
_DIGIT_REF_POOL = tuple(ord(c) for c in "03851HO")
_SYMBOL_REF_POOL = tuple(ord(c) for c in "HOnoS8")
_DEFAULT_NUM_CURATED_REFS = 2


def default_ref_codepoints(
    target_codepoint: int,
    *,
    count: int | None = _DEFAULT_NUM_CURATED_REFS,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Return structurally relevant, non-copyable style reference codepoints.

    Draws distinct codepoints (never the target itself) from a category pool
    matching ``target_codepoint``; remaining reference slots are filled
    randomly by :class:`ReferenceDataset` or ``flow-generate``. Pass
    ``count=None`` to return the full shuffled candidate pool.
    """
    ch = chr(target_codepoint)
    category = unicodedata.category(ch)
    if target_codepoint in _CURRENCY_CODEPOINTS or category == "Sc":
        pool = _CURRENCY_REF_POOL
    elif category == "Lu":
        pool = _UPPER_REF_POOL
    elif category == "Ll":
        pool = _LOWER_REF_POOL
    elif category == "Nd":
        pool = _DIGIT_REF_POOL
    else:
        pool = _SYMBOL_REF_POOL

    candidates = [cp for cp in pool if cp != target_codepoint]
    n = len(candidates) if count is None else min(count, len(candidates))
    perm = torch.randperm(len(candidates), generator=generator)[:n].tolist()
    return [candidates[i] for i in perm]

type LocationMode = Literal["default", "random", "random_named_instance"]
type RefCodepointsFn = Callable[[int], Sequence[int]]
type ReferenceSample = tuple[CodepointSample, tuple[CodepointSample, ...]]
type ReferenceData = tuple[
    CodepointData[Outline], tuple[CodepointData[Outline] | None, ...]
]
type ReferenceBatch = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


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
        new_refs = tuple(
            self._apply_one(ref, sx, sy, tx, ty) for ref in style_refs
        )
        return new_target, new_refs


class ReferenceTransform(nn.Module):
    def __init__(
        self,
        mode: Literal["train", "eval"],
        max_len: int = 256,
        *,
        location: LocationMode | None = None,
        uncond_prob: float = 0.1,
        scale_x: tuple[float, float] = (0.85, 1.15),
        scale_y: tuple[float, float] = (0.85, 1.15),
        translate: tuple[float, float] = (0.05, 0.05),
    ) -> None:
        super().__init__()
        self.mode = mode
        resolved_location: LocationMode = (
            location
            if location is not None
            else ("random_named_instance" if mode == "train" else "default")
        )
        self.location = resolved_location
        self.uncond_prob = uncond_prob

        self.load_glyph = T.LoadGlyph(location=resolved_location)
        self.preprocess = T.Compose(
            [
                T.RemoveOverlaps(),
                T.QuadToCubic(merge_curves=True),
            ]
        )
        self.normalize = T.Compose(
            [
                T.NormalizeWinding(),
                T.NormalizeSubpathStartPoints(),
                T.NormalizeSubpathOrder(),
                T.TruncateSubpaths(max_length=max_len),
            ]
        )
        self.alignment_preserving_affine = (
            AlignmentPreservingAffine(
                scale_x=scale_x, scale_y=scale_y, translate=translate
            )
            if mode == "train"
            else None
        )
        self.drop_condition = DropCondition()

    def forward(self, sample: ReferenceSample) -> ReferenceData:  # ty: ignore[invalid-mutable-override]
        target, style_refs = sample

        if self.mode == "train" and torch.rand(()) < self.uncond_prob:
            loaded_target = cast("CodepointData[Outline]", self.load_glyph(target))
            loaded_target = cast(
                "CodepointData[Outline]", self.preprocess(loaded_target)
            )
            if self.alignment_preserving_affine is not None:
                loaded_target = cast(
                    "CodepointData[Outline]",
                    self.alignment_preserving_affine(loaded_target),
                )
            loaded_target = cast(
                "CodepointData[Outline]", self.normalize(loaded_target)
            )
            loaded_target = self.drop_condition(loaded_target)
            return loaded_target, tuple(None for _ in style_refs)

        loaded_target, loaded_refs = self.load_glyph(target, style_refs)
        loaded_target, loaded_refs = self.preprocess(loaded_target, loaded_refs)
        if self.alignment_preserving_affine is not None:
            loaded_target, loaded_refs = cast(
                "tuple[CodepointData[Outline], tuple[CodepointData[Outline], ...]]",
                self.alignment_preserving_affine(loaded_target, loaded_refs),
            )
        loaded_target, loaded_refs = self.normalize(loaded_target, loaded_refs)
        return loaded_target, loaded_refs


class ReferenceDataset[T](Dataset[T]):
    @overload
    def __init__(
        self: ReferenceDataset[ReferenceSample],
        dataset: CodepointDataset[CodepointSample],
        *,
        num_references: int,
        style_indices: Tensor,
        ref_codepoints_fn: RefCodepointsFn | None = None,
        transform: None = None,
    ) -> None: ...

    @overload
    def __init__[U](
        self: ReferenceDataset[U],
        dataset: CodepointDataset[CodepointSample],
        *,
        num_references: int,
        style_indices: Tensor,
        ref_codepoints_fn: RefCodepointsFn | None = None,
        transform: Callable[[ReferenceSample], U],
    ) -> None: ...

    def __init__(
        self,
        dataset: CodepointDataset[CodepointSample],
        *,
        num_references: int,
        style_indices: Tensor,
        ref_codepoints_fn: RefCodepointsFn | None = None,
        transform: Callable[[ReferenceSample], T] | None = None,
    ) -> None:
        self.dataset = dataset
        self.num_references = num_references
        self.ref_codepoints_fn = ref_codepoints_fn
        style_indices = style_indices.sort().values
        font_targets = dataset.font_targets
        font_counts = torch.bincount(
            font_targets[style_indices], minlength=len(dataset.font_classes)
        )
        font_offsets = [0, *font_counts.cumsum(0).tolist()]
        self.font_candidates = [
            style_indices[start:end].tolist() for start, end in pairwise(font_offsets)
        ]

        self.font_codepoint_map: list[dict[int, int]] | None = None
        if ref_codepoints_fn is not None:
            char_codepoints = [ord(ch) for ch in dataset.character_classes]
            char_targets = dataset.character_targets.tolist()
            self.font_codepoint_map = [
                {char_codepoints[char_targets[idx]]: idx for idx in candidates}
                for candidates in self.font_candidates
            ]

        style_mask = torch.zeros(len(dataset), dtype=torch.bool)
        style_mask[style_indices] = True
        eligible = font_counts[font_targets] >= self.num_references + style_mask
        self.indices = torch.nonzero(eligible).flatten()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def _choose_random_refs(
        self,
        candidates: Sequence[int],
        excluded: set[int],
        count: int,
    ) -> list[int]:
        if count <= 0:
            return []
        if len(excluded) == 1:
            target = next(iter(excluded))
            position = bisect_left(candidates, target)
            contains_target = (
                position < len(candidates) and candidates[position] == target
            )
            num_candidates = len(candidates) - contains_target
            offsets: list[int] = []
            while len(offsets) < count:
                draws = torch.randint(
                    num_candidates, (count - len(offsets),)
                ).tolist()
                offsets.extend(offset for offset in draws if offset not in offsets)
            return [
                candidates[offset + (contains_target and offset >= position)]
                for offset in offsets
            ]

        pool = [idx for idx in candidates if idx not in excluded]
        perm = torch.randperm(len(pool))[:count].tolist()
        return [pool[p] for p in perm]

    def _choose_refs(
        self,
        font_idx: int,
        target_index: int,
        target_codepoint: int,
    ) -> list[int]:
        candidates = self.font_candidates[font_idx]
        chosen: list[int] = []
        if self.ref_codepoints_fn is not None and self.font_codepoint_map is not None:
            cp_map = self.font_codepoint_map[font_idx]
            for cp in self.ref_codepoints_fn(target_codepoint):
                if len(chosen) >= self.num_references:
                    break
                candidate_idx = cp_map.get(int(cp))
                if (
                    candidate_idx is not None
                    and candidate_idx != target_index
                    and candidate_idx not in chosen
                ):
                    chosen.append(candidate_idx)

        remaining = self.num_references - len(chosen)
        if remaining > 0:
            excluded = {target_index, *chosen}
            chosen.extend(self._choose_random_refs(candidates, excluded, remaining))
        if len(chosen) > 1:
            perm = torch.randperm(len(chosen)).tolist()
            chosen = [chosen[i] for i in perm]
        return chosen

    def __getitem__(self, index: int) -> T:
        target_index = int(self.indices[index])
        target_sample = self.dataset[target_index]
        font_ref_indices = self._choose_refs(
            target_sample.font_idx,
            target_index,
            target_sample.codepoint,
        )
        sample: ReferenceSample = (
            target_sample,
            tuple(self.dataset[i] for i in font_ref_indices),
        )
        return (
            self.transform(sample) if self.transform is not None else cast("T", sample)
        )


def _collate_fn(
    batch: Sequence[ReferenceData],
    max_len: int,
    alignment_tol: float,
) -> ReferenceBatch:
    first = batch[0][0].data
    num_glyphs = 1 + len(batch[0][1])
    types = first.types.new_full(
        (len(batch), num_glyphs, max_len), ElementType.PAD.value
    )
    coords = first.coords.new_zeros(
        (len(batch), num_glyphs, max_len, first.coords.size(-1))
    )
    char_ids = torch.tensor(
        [target.character_idx for target, _ in batch], dtype=torch.long
    )
    x_group_ids = torch.zeros((len(batch), max_len), dtype=torch.long)
    y_group_ids = torch.zeros((len(batch), max_len), dtype=torch.long)
    tan_thetas = torch.zeros(len(batch), dtype=torch.float32)

    for row, (target, style_refs) in enumerate(batch):
        for role, sample in enumerate((target, *style_refs)):
            if sample is None:
                continue
            end = min(sample.data.num_elements, max_len)
            types[row, role, :end] = sample.data.types[:end]
            coords[row, role, :end] = sample.data.coords[:end]

        if target.character_idx >= 0:
            groups = extract_alignment_groups(
                target.data,
                slant_deg=target.slant,
                tol=alignment_tol,
                max_len=max_len,
            )
            xg, yg = encode_alignment_groups(groups, max_len)
            x_group_ids[row] = xg
            y_group_ids[row] = yg
            tan_thetas[row] = groups.tan_theta

    return types, coords, char_ids, x_group_ids, y_group_ids, tan_thetas


def get_collate_fn(
    max_len: int = 256,
    *,
    alignment_tol: float = DEFAULT_ALIGNMENT_TOL,
) -> Callable[[Sequence[ReferenceData]], ReferenceBatch]:
    return partial(_collate_fn, max_len=max_len, alignment_tol=alignment_tol)


class GoogleFontsDataModule(LightningDataModule):
    def __init__(
        self,
        root: str = "third_party/google/fonts",
        max_len: int = 256,
        num_references: int = 4,
        batch_size: int = 64,
        num_workers: int = 4,
        val_split: float = 0.01,
        test_split: float = 0.01,
        font_test_split: float = 0.05,
        char_test_split: float = 0.05,
        seed: int = 37414078,
        uncond_prob: float = 0.1,
        families: Sequence[str] | str | None = None,
        families_file: str | Path | None = None,
        codepoints: str | Sequence[int] | None = None,
        train_location: Literal["default", "random", "random_named_instance"] = (
            "random_named_instance"
        ),
        eval_location: Literal["default", "random", "random_named_instance"] = (
            "default"
        ),
        ref_codepoints_fn: Callable[[int], Sequence[int]] | None = (
            default_ref_codepoints
        ),
        alignment_tol: float = DEFAULT_ALIGNMENT_TOL,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["ref_codepoints_fn"])

        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.alignment_tol = alignment_tol

        patterns = build_patterns(families, families_file=families_file)
        resolved_codepoints = resolve_codepoints(codepoints)

        dataset = CodepointDataset(
            root=root,
            codepoints=resolved_codepoints,
            max_length=max_len,
            patterns=patterns,
        )
        self.font_classes = dataset.font_classes
        self.character_classes = dataset.character_classes
        self.num_fonts = len(self.font_classes)
        self.num_characters = len(self.character_classes)
        splits = split_indices(
            dataset,
            font_test_split=font_test_split,
            char_test_split=char_test_split,
            val_split=val_split,
            test_split=test_split,
            seed=seed,
        )
        train_full = ReferenceDataset(
            dataset,
            num_references=num_references,
            style_indices=splits["train"],
            ref_codepoints_fn=ref_codepoints_fn,
            transform=ReferenceTransform(
                "train",
                max_len,
                location=train_location,
                uncond_prob=uncond_prob,
            ),
        )
        eval_full = ReferenceDataset(
            dataset,
            num_references=num_references,
            style_indices=torch.cat((splits["train"], splits["ufsc"])),
            ref_codepoints_fn=ref_codepoints_fn,
            transform=ReferenceTransform(
                "eval",
                max_len,
                location=eval_location,
            ),
        )
        train_indices = torch.nonzero(
            torch.isin(train_full.indices, splits["train"], assume_unique=True)
        ).flatten()
        self.train_dataset = Subset(train_full, train_indices.tolist())
        val_indices = splits["val"]
        val_indices = val_indices[
            torch.isin(val_indices, eval_full.indices, assume_unique=True)
        ]
        val_positions = torch.searchsorted(eval_full.indices, val_indices)
        self.val_dataset = Subset(eval_full, val_positions.tolist())
        self.test_datasets = {}
        for name in TEST_SPLITS:
            indices = splits[name]
            indices = indices[
                torch.isin(indices, eval_full.indices, assume_unique=True)
            ]
            positions = torch.searchsorted(eval_full.indices, indices)
            self.test_datasets[name] = Subset(eval_full, positions.tolist())

        self.save_hyperparameters(
            {
                "dataset_len": len(dataset),
                "train_len": len(self.train_dataset),
                "val_len": len(self.val_dataset),
                "test_len": {
                    name: len(dataset) for name, dataset in self.test_datasets.items()
                },
                "num_fonts": self.num_fonts,
                "num_characters": self.num_characters,
            }
        )

    def _dataloader(
        self, dataset: Dataset, *, shuffle: bool, drop_last: bool = False
    ) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            collate_fn=get_collate_fn(self.max_len, alignment_tol=self.alignment_tol),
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
