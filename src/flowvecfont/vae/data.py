import math
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Literal, cast

import torch
from lightning.pytorch import LightningDataModule
from torch import Tensor
from torch.utils.data import (
    DataLoader,
    Dataset,
    Sampler,
    Subset,
    WeightedRandomSampler,
)
from torchfont import CodepointData, ElementType, Outline
from torchfont import transforms as T
from torchfont.datasets import CodepointDataset

from flowvecfont.common.data import TEST_SPLITS, build_patterns, split_indices
from flowvecfont.common.dataset_constants import resolve_codepoints
from flowvecfont.common.geometry import DEFAULT_G1_EXACT_DEG
from flowvecfont.common.nodes import NodeType, outline_to_nodes

_LENGTH_WEIGHT_MIN_LEN = 8


def compute_length_sample_weights(
    outline_lengths: Tensor,
    *,
    power: float,
    min_length: int = _LENGTH_WEIGHT_MIN_LEN,
) -> Tensor:
    """Compute per-sample length weights ``clamp(length, min=min_length) ** power``."""
    if not math.isfinite(power) or power < 0.0:
        msg = f"length_weight_power must be finite and >= 0.0, got {power}"
        raise ValueError(msg)
    if min_length < 1:
        msg = f"min_length must be >= 1, got {min_length}"
        raise ValueError(msg)
    return (
        outline_lengths.to(dtype=torch.float64)
        .clamp_min(float(min_length))
        .pow(power)
    )


def get_transform(
    mode: Literal["train", "eval"],
    max_len: int = 256,
    *,
    representation: Literal["svg", "node"] = "svg",
) -> T.Compose:
    if representation == "node":
        if mode == "eval":
            return T.Compose(
                [
                    T.LoadGlyph(location="default"),
                    T.RemoveOverlaps(),
                    T.QuadToCubic(merge_curves=True),
                    T.NormalizeWinding(),
                    T.NormalizeSubpathStartPoints(),
                    T.NormalizeSubpathOrder(),
                    T.TruncateSubpaths(max_length=max_len),
                ],
            )
        return T.Compose(
            [
                T.LoadGlyph(location="random"),
                T.RemoveOverlaps(),
                T.QuadToCubic(merge_curves=True),
                T.RandomApply(T.RandomSubpathDropout(p=0.1), p=0.3),
                T.RandomApply(T.RandomScale(scale_x=(0.8, 1.2), scale_y=(0.8, 1.2))),
                T.RandomApply(
                    T.RandomAffine(degrees=15.0, translate=(0.1, 0.1), shear=10.0),
                    p=0.8,
                ),
                T.NormalizeWinding(),
                T.NormalizeSubpathStartPoints(),
                T.NormalizeSubpathOrder(),
                T.RandomTruncateSubpaths(max_length=max_len),
            ],
        )

    if mode == "eval":
        return T.Compose(
            [
                T.LoadGlyph(location="default"),
                T.QuadToCubic(merge_curves=True),
                T.NormalizeWinding(),
                T.NormalizeSubpathStartPoints(),
                T.NormalizeSubpathOrder(),
                T.TruncateSubpaths(max_length=max_len),
            ],
        )

    return T.Compose(
        [
            T.LoadGlyph(location="random"),
            T.QuadToCubic(merge_curves=True),
            T.RandomApply(T.RandomSubpathDropout(p=0.1), p=0.3),
            T.RandomApply(
                T.RandomChoice(
                    [
                        T.Compose(
                            [
                                T.RemoveOverlaps(),
                                T.QuadToCubic(merge_curves=False),
                            ],
                        ),
                        T.Compose(
                            [
                                T.RandomRemoveOverlaps(),
                                T.QuadToCubic(merge_curves=False),
                            ],
                        ),
                    ],
                ),
                p=2 / 3,
            ),
            T.RandomApply(T.RandomScale(scale_x=(0.8, 1.2), scale_y=(0.8, 1.2))),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply(
                T.RandomAffine(degrees=180.0, translate=(0.1, 0.1), shear=10.0),
                p=0.8,
            ),
            T.RandomApply(T.ElasticTransform(alpha=0.08, sigma=0.12), p=0.3),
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
        ],
    )


def _collate_fn(
    batch: Sequence[CodepointData[Outline]],
    max_len: int,
    representation: Literal["svg", "node"] = "svg",
    smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
) -> tuple[Tensor, Tensor]:
    if representation == "node":
        types = torch.full((len(batch), max_len), NodeType.PAD.value, dtype=torch.long)
        coords = torch.zeros((len(batch), max_len, 6), dtype=torch.float32)
        for i, sample in enumerate(batch):
            nodes = outline_to_nodes(
                sample.data, smooth_tol_deg=smooth_tol_deg, max_len=max_len
            )
            end = min(nodes.num_elements, max_len)
            types[i, :end] = nodes.types[:end]
            coords[i, :end] = nodes.coords[:end]
        return types, coords

    first = batch[0].data
    types = first.types.new_full((len(batch), max_len), ElementType.PAD.value)
    coords = first.coords.new_zeros((len(batch), max_len, first.coords.size(-1)))

    for i, sample in enumerate(batch):
        outline = sample.data
        end = min(outline.num_elements, max_len)
        types[i, :end] = outline.types[:end]
        coords[i, :end] = outline.coords[:end]

    return types, coords


def get_collate_fn(
    max_len: int = 256,
    *,
    representation: Literal["svg", "node"] = "svg",
    smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
) -> Callable[[Sequence[CodepointData[Outline]]], tuple[Tensor, Tensor]]:
    return partial(
        _collate_fn,
        max_len=max_len,
        representation=representation,
        smooth_tol_deg=smooth_tol_deg,
    )


class GoogleFontsDataModule(LightningDataModule):
    def __init__(
        self,
        root: str = "third_party/google/fonts",
        max_len: int = 256,
        batch_size: int = 64,
        num_workers: int = 4,
        val_split: float = 0.01,
        test_split: float = 0.01,
        font_test_split: float = 0.05,
        char_test_split: float = 0.05,
        seed: int = 37414078,
        representation: Literal["svg", "node"] = "svg",
        smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
        length_weight_power: float = 0.0,
        families: Sequence[str] | str | None = None,
        families_file: str | Path | None = None,
        codepoints: str | Sequence[int] | None = None,
        *,
        clean_google_fonts: bool = True,
    ) -> None:
        super().__init__()
        if not math.isfinite(length_weight_power) or length_weight_power < 0.0:
            msg = (
                "length_weight_power must be finite and >= 0.0, "
                f"got {length_weight_power}"
            )
            raise ValueError(msg)
        self.save_hyperparameters()

        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.representation = representation
        self.smooth_tol_deg = smooth_tol_deg
        self.length_weight_power = length_weight_power

        patterns = build_patterns(
            families,
            families_file=families_file,
            root=root,
            clean_google_fonts=clean_google_fonts,
        )
        resolved_codepoints = resolve_codepoints(codepoints)

        train_full = CodepointDataset(
            root=root,
            codepoints=resolved_codepoints,
            max_length=max_len,
            patterns=patterns,
            transform=get_transform("train", max_len, representation=representation),
        )
        eval_full = CodepointDataset(
            root=root,
            codepoints=resolved_codepoints,
            max_length=max_len,
            patterns=patterns,
            transform=get_transform("eval", max_len, representation=representation),
        )

        splits = split_indices(
            train_full,
            font_test_split=font_test_split,
            char_test_split=char_test_split,
            val_split=val_split,
            test_split=test_split,
            seed=seed,
        )
        train_indices = splits["train"]
        self.train_dataset = Subset(train_full, train_indices.tolist())
        self.val_dataset = Subset(eval_full, splits["val"].tolist())
        self.test_datasets = {
            name: Subset(eval_full, splits[name].tolist()) for name in TEST_SPLITS
        }
        self._train_sample_weights: Tensor | None = (
            compute_length_sample_weights(
                train_full.outline_lengths[train_indices],
                power=length_weight_power,
            )
            if length_weight_power > 0.0 and len(self.train_dataset) > 0
            else None
        )
        self.save_hyperparameters(
            {
                "dataset_len": len(train_full),
                "train_len": len(self.train_dataset),
                "val_len": len(self.val_dataset),
                "test_len": {
                    name: len(dataset) for name, dataset in self.test_datasets.items()
                },
            }
        )

    def _dataloader(
        self,
        dataset: Dataset,
        *,
        shuffle: bool,
        drop_last: bool = False,
        sampler: Sampler[int] | None = None,
    ) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            drop_last=drop_last,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            collate_fn=get_collate_fn(
                self.max_len,
                representation=self.representation,
                smooth_tol_deg=self.smooth_tol_deg,
            ),
        )

    def train_dataloader(self) -> DataLoader:
        if self._train_sample_weights is not None:
            sampler = WeightedRandomSampler(
                weights=cast("Sequence[float]", self._train_sample_weights),
                num_samples=len(self.train_dataset),
                replacement=True,
                generator=torch.Generator().manual_seed(self.seed),
            )
            return self._dataloader(
                self.train_dataset,
                shuffle=False,
                drop_last=True,
                sampler=sampler,
            )
        return self._dataloader(self.train_dataset, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        return self._dataloader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> list[DataLoader]:
        return [
            self._dataloader(self.test_datasets[name], shuffle=False)
            for name in TEST_SPLITS
        ]
