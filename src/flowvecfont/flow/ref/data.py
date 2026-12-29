from bisect import bisect_left
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, overload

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

from flowvecfont.common.data import (
    TEST_SPLITS,
    DropCondition,
    build_patterns,
    split_indices,
)
from flowvecfont.common.dataset_constants import resolve_codepoints
from flowvecfont.vae.data import get_transform as get_vae_transform

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


type ReferenceSample = tuple[
    CodepointSample, tuple[CodepointSample, ...], tuple[CodepointSample, ...]
]
type ReferenceData = tuple[
    CodepointData[Outline],
    tuple[CodepointData[Outline] | None, ...],
    tuple[CodepointData[Outline] | None, ...],
]


class ReferenceTransform(nn.Module):
    def __init__(
        self,
        mode: Literal["train", "eval"],
        max_len: int = 256,
        *,
        uncond_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.mode = mode
        if mode == "eval":
            self.load_glyph = T.LoadGlyph(location="default")
            self.eval_transform = T.Compose(
                [
                    T.QuadToCubic(merge_curves=True),
                    T.NormalizeWinding(),
                    T.NormalizeSubpathStartPoints(),
                    T.NormalizeSubpathOrder(),
                    T.TruncateSubpaths(max_length=max_len),
                ]
            )
            return

        self.uncond_prob = uncond_prob
        self.uncond_transform = T.Compose(
            [get_vae_transform("train", max_len), DropCondition()]
        )

        self.load_glyph = T.LoadGlyph(location="random")
        self.quad_to_cubic = T.QuadToCubic(merge_curves=True)
        self.subpath_dropout = T.RandomApply(T.RandomSubpathDropout(p=0.1), p=0.3)
        self.style_augmentation = T.Compose(
            [
                T.RandomApply(
                    T.RandomChoice(
                        [
                            T.Compose(
                                [
                                    T.RemoveOverlaps(),
                                    T.QuadToCubic(merge_curves=False),
                                ]
                            ),
                            T.Compose(
                                [
                                    T.RandomRemoveOverlaps(),
                                    T.QuadToCubic(merge_curves=False),
                                ]
                            ),
                        ]
                    ),
                    p=2 / 3,
                ),
                T.RandomApply(T.RandomScale(scale_x=(0.8, 1.2), scale_y=(0.8, 1.2))),
                T.RandomApply(
                    T.RandomAffine(degrees=10.0, translate=(0.05, 0.05), shear=10.0),
                    p=0.8,
                ),
                T.RandomApply(T.ElasticTransform(alpha=0.08, sigma=0.12), p=0.3),
            ]
        )
        self.weak_augmentation = T.Compose(
            [
                T.RandomApply(T.RandomSplitSegments(split_probability=0.1), p=0.3),
                T.RandomApply(T.GaussianNoise(sigma=0.001), p=0.3),
                T.NormalizeWinding(),
                T.NormalizeSubpathStartPoints(),
                T.NormalizeSubpathOrder(),
                T.RandomTruncateSubpaths(max_length=max_len),
            ]
        )
        self.strong_augmentation = T.Compose(
            [
                T.RandomApply(T.RandomSplitSegments(split_probability=0.3), p=0.3),
                T.RandomApply(T.GaussianNoise(sigma=0.005), p=0.3),
                T.RandomChoice([T.NormalizeWinding(), T.RandomWinding()], p=[0.7, 0.3]),
                T.RandomChoice(
                    [T.NormalizeSubpathStartPoints(), T.RandomSubpathStartPoints()],
                    p=[0.7, 0.3],
                ),
                T.RandomChoice(
                    [T.NormalizeSubpathOrder(), T.RandomSubpathOrder()],
                    p=[0.7, 0.3],
                ),
                T.RandomTruncateSubpaths(max_length=max_len),
            ]
        )

    def forward(self, sample: ReferenceSample) -> ReferenceData:  # ty: ignore[invalid-mutable-override]
        target, style_refs, char_refs = sample

        if self.mode == "train" and torch.rand(()) < self.uncond_prob:
            target = self.uncond_transform(target)
            style_refs = tuple(None for _ in style_refs)
            char_refs = tuple(None for _ in char_refs)
            return target, style_refs, char_refs

        target, style_refs = self.load_glyph(target, style_refs)
        char_refs = tuple(self.load_glyph(ref) for ref in char_refs)

        if self.mode == "eval":
            return self.eval_transform(target, style_refs, char_refs)

        target, style_refs, char_refs = self.quad_to_cubic(
            target, style_refs, char_refs
        )

        style_refs = tuple(self.subpath_dropout(ref) for ref in style_refs)

        target, style_refs = self.style_augmentation(target, style_refs)
        char_refs = tuple(self.style_augmentation(ref) for ref in char_refs)

        target = self.weak_augmentation(target)
        style_refs = tuple(self.weak_augmentation(ref) for ref in style_refs)
        char_refs = tuple(self.strong_augmentation(ref) for ref in char_refs)
        return target, style_refs, char_refs


class ReferenceDataset[T](Dataset[T]):
    @overload
    def __init__(
        self: ReferenceDataset[ReferenceSample],
        dataset: CodepointDataset[CodepointSample],
        *,
        num_references: int,
        style_indices: Tensor,
        char_indices: Tensor,
        transform: None = None,
    ) -> None: ...

    @overload
    def __init__[U](
        self: ReferenceDataset[U],
        dataset: CodepointDataset[CodepointSample],
        *,
        num_references: int,
        style_indices: Tensor,
        char_indices: Tensor,
        transform: Callable[[ReferenceSample], U],
    ) -> None: ...

    def __init__(
        self,
        dataset: CodepointDataset[CodepointSample],
        *,
        num_references: int,
        style_indices: Tensor,
        char_indices: Tensor,
        transform: Callable[[ReferenceSample], T] | None = None,
    ) -> None:
        self.dataset = dataset
        self.num_references = num_references
        self.transform = transform
        style_indices = style_indices.sort().values
        char_indices = char_indices.sort().values
        font_targets = dataset.font_targets
        char_targets = dataset.character_targets
        font_counts = torch.bincount(
            font_targets[style_indices], minlength=len(dataset.font_classes)
        )
        font_offsets = [0, *font_counts.cumsum(0).tolist()]
        self.font_candidates = [
            style_indices[start:end].tolist() for start, end in pairwise(font_offsets)
        ]
        char_counts = torch.bincount(
            char_targets[char_indices], minlength=len(dataset.character_classes)
        )
        self.char_candidates = char_indices[
            torch.argsort(char_targets[char_indices], stable=True)
        ]
        self.char_offsets = torch.cat((char_counts.new_zeros(1), char_counts.cumsum(0)))
        style_mask = torch.zeros(len(dataset), dtype=torch.bool)
        char_mask = torch.zeros_like(style_mask)
        style_mask[style_indices] = True
        char_mask[char_indices] = True
        eligible = (font_counts[font_targets] >= num_references + style_mask) & (
            char_counts[char_targets] >= num_references + char_mask
        )
        self.indices = torch.nonzero(eligible).flatten()

    def __len__(self) -> int:
        return len(self.indices)

    def _choose_refs(
        self, candidates: Sequence[int] | Tensor, target: int
    ) -> list[int]:
        position = (
            int(torch.searchsorted(candidates, target))
            if isinstance(candidates, Tensor)
            else bisect_left(candidates, target)
        )
        contains_target = (
            position < len(candidates) and int(candidates[position]) == target
        )
        num_candidates = len(candidates) - contains_target
        offsets: list[int] = []
        while len(offsets) < self.num_references:
            draws = torch.randint(
                num_candidates, (self.num_references - len(offsets),)
            ).tolist()
            offsets.extend(offset for offset in draws if offset not in offsets)
        return [
            int(candidates[offset + (contains_target and offset >= position)])
            for offset in offsets
        ]

    def __getitem__(self, index: int) -> T:
        target_index = int(self.indices[index])
        target_sample = self.dataset[target_index]
        font_idx = target_sample.font_idx
        char_idx = target_sample.character_idx
        char_start, char_end = self.char_offsets[char_idx : char_idx + 2].tolist()
        font_ref_indices = self._choose_refs(
            self.font_candidates[font_idx], target_index
        )
        char_ref_indices = self._choose_refs(
            self.char_candidates[char_start:char_end], target_index
        )
        sample: ReferenceSample = (
            target_sample,
            tuple(self.dataset[i] for i in font_ref_indices),
            tuple(self.dataset[i] for i in char_ref_indices),
        )
        return (
            self.transform(sample) if self.transform is not None else cast("T", sample)
        )


def _collate_fn(
    batch: Sequence[ReferenceData], max_len: int
) -> tuple[Tensor, Tensor, Tensor]:
    first = batch[0][0].data
    num_glyphs = 1 + len(batch[0][1]) + len(batch[0][2])
    types = first.types.new_full(
        (len(batch), num_glyphs, max_len), ElementType.PAD.value
    )
    coords = first.coords.new_zeros(
        (len(batch), num_glyphs, max_len, first.coords.size(-1))
    )
    drop_condition = torch.tensor(
        [target.character_idx < 0 for target, _, _ in batch], dtype=torch.bool
    )
    for row, (target, style_refs, char_refs) in enumerate(batch):
        for role, sample in enumerate((target, *style_refs, *char_refs)):
            if sample is None:
                continue
            end = min(sample.data.num_elements, max_len)
            types[row, role, :end] = sample.data.types[:end]
            coords[row, role, :end] = sample.data.coords[:end]
    return types, coords, drop_condition


def get_collate_fn(
    max_len: int = 256,
) -> Callable[[Sequence[ReferenceData]], tuple[Tensor, Tensor, Tensor]]:
    return partial(_collate_fn, max_len=max_len)


class GoogleFontsDataModule(LightningDataModule):
    def __init__(
        self,
        root: str = "third_party/google/fonts",
        max_len: int = 256,
        num_references: int = 4,
        batch_size: int = 32,
        num_workers: int = 4,
        font_test_split: float = 0.05,
        char_test_split: float = 0.05,
        val_split: float = 0.01,
        test_split: float = 0.01,
        seed: int = 37414078,
        uncond_prob: float = 0.1,
        families: Sequence[str] | str | None = None,
        families_file: str | Path | None = None,
        codepoints: str | Sequence[int] | None = None,
        *,
        clean_google_fonts: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers

        patterns = build_patterns(
            families,
            families_file=families_file,
            root=root,
            clean_google_fonts=clean_google_fonts,
        )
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
            char_indices=splits["train"],
            transform=ReferenceTransform("train", max_len, uncond_prob=uncond_prob),
        )
        eval_full = ReferenceDataset(
            dataset,
            num_references=num_references,
            style_indices=torch.cat((splits["train"], splits["ufsc"])),
            char_indices=torch.cat((splits["train"], splits["sfuc"])),
            transform=ReferenceTransform("eval", max_len),
        )
        train_indices = torch.nonzero(
            torch.isin(train_full.indices, splits["train"], assume_unique=True)
        ).flatten()
        self.train_dataset = Subset(train_full, train_indices.tolist())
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
            collate_fn=get_collate_fn(self.max_len),
        )

    def train_dataloader(self) -> DataLoader:
        return self._dataloader(self.train_dataset, shuffle=True, drop_last=True)

    def test_dataloader(self) -> list[DataLoader]:
        return [
            self._dataloader(self.test_datasets[name], shuffle=False)
            for name in TEST_SPLITS
        ]
