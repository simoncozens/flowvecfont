from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Literal, cast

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
from flowvecfont.common.geometry import DEFAULT_G1_EXACT_DEG
from flowvecfont.common.nodes import NodeType, outline_to_nodes

TEST_SPLITS = ("sfsc",)

type ClsBatch = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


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
    ) -> None:
        super().__init__()
        self.mode = mode
        self.uncond_prob = uncond_prob

        self.load_glyph = T.LoadGlyph(location="default")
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

    def forward(self, sample: CodepointSample) -> CodepointData[Outline]:  # ty: ignore[invalid-mutable-override]
        loaded = cast("CodepointData[Outline]", self.load_glyph(sample))
        loaded = cast("CodepointData[Outline]", self.preprocess(loaded))
        if self.alignment_preserving_affine is not None:
            loaded = cast(
                "CodepointData[Outline]",
                self.alignment_preserving_affine(loaded),
            )
        loaded = cast("CodepointData[Outline]", self.normalize(loaded))
        if self.mode == "train" and torch.rand(()) < self.uncond_prob:
            loaded = self.drop_condition(loaded)
        return loaded


def get_transform(
    mode: Literal["train", "eval"],
    max_len: int = 256,
    *,
    uncond_prob: float = 0.1,
) -> ClsTransform:
    return ClsTransform(mode, max_len, uncond_prob=uncond_prob)


def _collate_fn(
    batch: Sequence[CodepointData[Outline]],
    max_len: int,
    representation: Literal["svg", "node"] = "svg",
    smooth_tol_deg: float = DEFAULT_G1_EXACT_DEG,
    alignment_tol: float = DEFAULT_ALIGNMENT_TOL,
) -> ClsBatch:
    batch_size = len(batch)
    pad_id = (
        NodeType.PAD.value if representation == "node" else ElementType.PAD.value
    )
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

        if representation == "node":
            nodes = outline_to_nodes(
                sample.data, smooth_tol_deg=smooth_tol_deg, max_len=max_len
            )
            end = min(nodes.num_elements, max_len)
            types[i, :end] = nodes.types[:end]
            coords[i, :end] = nodes.coords[:end]
            if is_cond:
                groups = extract_node_alignment_groups(
                    nodes,
                    slant_deg=sample.slant,
                    tol=alignment_tol,
                    max_len=max_len,
                )
                xg, yg = encode_alignment_groups(groups, max_len)
                x_group_ids[i] = xg
                y_group_ids[i] = yg
                tan_thetas[i] = groups.tan_theta
        else:
            outline = sample.data
            end = min(outline.num_elements, max_len)
            types[i, :end] = outline.types[:end]
            coords[i, :end] = outline.coords[:end]
            if is_cond:
                groups = extract_alignment_groups(
                    outline,
                    slant_deg=sample.slant,
                    tol=alignment_tol,
                    max_len=max_len,
                )
                xg, yg = encode_alignment_groups(groups, max_len)
                x_group_ids[i] = xg
                y_group_ids[i] = yg
                tan_thetas[i] = groups.tan_theta

    return (
        types,
        coords,
        font_ids,
        char_ids,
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
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.representation = representation
        self.smooth_tol_deg = smooth_tol_deg
        self.alignment_tol = alignment_tol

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
            transform=get_transform("train", max_len, uncond_prob=uncond_prob),
        )
        eval_full = CodepointDataset(
            root=root,
            codepoints=resolved_codepoints,
            max_length=max_len,
            patterns=patterns,
            transform=get_transform("eval", max_len),
        )

        self.num_fonts = len(train_full.font_classes)
        self.num_characters = len(train_full.character_classes)
        self.font_classes = train_full.font_classes
        self.character_classes = train_full.character_classes

        splits = split_indices(
            train_full,
            font_test_split=font_test_split,
            char_test_split=char_test_split,
            val_split=val_split,
            test_split=test_split,
            seed=seed,
        )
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
            collate_fn=get_collate_fn(
                self.max_len,
                representation=self.representation,
                smooth_tol_deg=self.smooth_tol_deg,
                alignment_tol=self.alignment_tol,
            ),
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
