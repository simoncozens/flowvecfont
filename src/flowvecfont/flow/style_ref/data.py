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

from flowvecfont.common.data import DropCondition, build_patterns, split_indices
from flowvecfont.common.dataset_constants import resolve_codepoints
from flowvecfont.vae.data import get_transform as get_vae_transform

TEST_SPLITS = ("sfsc", "ufsc")

type RefCodepointsFn = Callable[[int], Sequence[int]]
type ReferenceSample = tuple[CodepointSample, tuple[CodepointSample, ...]]
type ReferenceData = tuple[
    CodepointData[Outline], tuple[CodepointData[Outline] | None, ...]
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

    def forward(self, sample: ReferenceSample) -> ReferenceData:  # ty: ignore[invalid-mutable-override]
        target, style_refs = sample

        if self.mode == "train" and torch.rand(()) < self.uncond_prob:
            target = self.uncond_transform(target)
            style_refs = tuple(None for _ in style_refs)
            return target, style_refs

        target, style_refs = self.load_glyph(target, style_refs)

        if self.mode == "eval":
            return self.eval_transform(target, style_refs)

        target, style_refs = self.quad_to_cubic(target, style_refs)

        style_refs = tuple(self.subpath_dropout(ref) for ref in style_refs)

        target, style_refs = self.style_augmentation(target, style_refs)

        target = self.weak_augmentation(target)
        style_refs = tuple(self.weak_augmentation(ref) for ref in style_refs)
        return target, style_refs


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
    batch: Sequence[ReferenceData], max_len: int
) -> tuple[Tensor, Tensor, Tensor]:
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
    for row, (target, style_refs) in enumerate(batch):
        for role, sample in enumerate((target, *style_refs)):
            if sample is None:
                continue
            end = min(sample.data.num_elements, max_len)
            types[row, role, :end] = sample.data.types[:end]
            coords[row, role, :end] = sample.data.coords[:end]
    return types, coords, char_ids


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
        ref_codepoints_fn: Callable[[int], Sequence[int]] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["ref_codepoints_fn"])

        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers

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
            transform=ReferenceTransform("train", max_len, uncond_prob=uncond_prob),
        )
        eval_full = ReferenceDataset(
            dataset,
            num_references=num_references,
            style_indices=torch.cat((splits["train"], splits["ufsc"])),
            ref_codepoints_fn=ref_codepoints_fn,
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
