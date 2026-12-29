from typing import TYPE_CHECKING, cast

import torch
from lightning.fabric.utilities.seed import reset_seed
from lightning.pytorch import Callback, LightningModule
from torch import Tensor
from torchfont import ElementType, Outline
from torchfont.transforms.functional import render_bitmap
from torchmetrics import MeanAbsoluteError, MeanMetric, MetricCollection, SumMetric
from torchmetrics.image import (
    FrechetInceptionDistance,
    LearnedPerceptualImagePatchSimilarity,
    StructuralSimilarityIndexMeasure,
)

from flowvecfont.common.nodes import Representation, decode_node_outlines

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from lightning.pytorch import Trainer


def _outlines(types: Tensor, coords: Tensor) -> list[Outline]:
    types = types.detach().cpu()
    coords = coords.detach().to(device="cpu", dtype=torch.float32)
    outlines = []
    for row_types, row_coords in zip(types, coords, strict=True):
        glyph_types, glyph_coords = row_types, row_coords
        ends = (glyph_types == ElementType.END.value).nonzero().flatten()
        if ends.numel():
            end = int(ends[0]) + 1
            glyph_types, glyph_coords = glyph_types[:end], glyph_coords[:end]
        keep = glyph_types != ElementType.PAD.value
        glyph_types, glyph_coords = glyph_types[keep], glyph_coords[keep]
        outlines.append(Outline(glyph_types, glyph_coords))
    return outlines


def outlines_from_tensors(
    types: Tensor,
    coords: Tensor,
    *,
    representation: Representation = "svg",
    enforce_g1: bool = True,
) -> list[Outline]:
    if representation == "node":
        return decode_node_outlines(types, coords, enforce_g1=enforce_g1)
    return _outlines(types, coords)


def _sample_outline(outline: Outline, num_points: int) -> Tensor:  # noqa: C901
    edges = []
    current = start = None
    t = torch.linspace(0, 1, 17).unsqueeze(1)
    for kind, row in zip(outline.types.tolist(), outline.coords, strict=True):
        element = ElementType(kind)
        if element is ElementType.END:
            break
        if element is ElementType.MOVE_TO:
            current = start = row[4:]
        elif current is not None:
            if element is ElementType.LINE_TO:
                points = torch.stack((current, row[4:]))
            elif element is ElementType.QUAD_TO:
                points = (1 - t).square() * current
                points += 2 * (1 - t) * t * row[:2] + t.square() * row[4:]
            elif element is ElementType.CURVE_TO:
                points = (1 - t).pow(3) * current
                points += 3 * (1 - t).square() * t * row[:2]
                points += 3 * (1 - t) * t.square() * row[2:4]
                points += t.pow(3) * row[4:]
            elif element is ElementType.CLOSE:
                points = torch.stack((current, cast("Tensor", start)))
            else:
                continue
            edges.append(torch.stack((points[:-1], points[1:]), dim=1))
            current = points[-1]
    if not edges:
        return outline.coords.new_empty((0, 2))
    segments = torch.cat(edges)
    if not torch.isfinite(segments).all():
        msg = "Outline contains non-finite coordinates"
        raise ValueError(msg)
    lengths = (segments[:, 1] - segments[:, 0]).norm(dim=1)
    keep = lengths > 0
    segments, lengths = segments[keep], lengths[keep]
    if not lengths.numel():
        return outline.coords.new_empty((0, 2))
    cumulative = lengths.cumsum(0)
    distances = (torch.arange(num_points) + 0.5) * (cumulative[-1] / num_points)
    indices = torch.searchsorted(cumulative, distances).clamp_max(len(lengths) - 1)
    fractions = (distances - (cumulative[indices] - lengths[indices])) / lengths[
        indices
    ]
    return torch.lerp(
        segments[indices, 0], segments[indices, 1], fractions.unsqueeze(1)
    )


def _prepare_evaluation(
    predictions: list[Outline],
    targets: list[Outline],
    *,
    size: int = 128,
    num_points: int = 512,
) -> tuple[Tensor, Tensor, Tensor]:
    images, clouds, failures = [], [], []
    for prediction, target in zip(predictions, targets, strict=True):
        target_points = _sample_outline(target, num_points)
        if not target_points.numel():
            continue
        try:
            predicted_points = _sample_outline(prediction, num_points)
            if not predicted_points.numel():
                failures.append(True)
                continue
            predicted_image = render_bitmap(prediction, size=size, mode="fixed")
        except ValueError:
            failures.append(True)
            continue
        target_image = render_bitmap(target, size=size, mode="fixed")
        images.append(255 - torch.stack((predicted_image, target_image)).unsqueeze(1))
        clouds.append(torch.stack((predicted_points, target_points)))
        failures.append(False)
    return (
        torch.stack(images)
        if images
        else torch.empty(0, 2, 1, size, size, dtype=torch.uint8),
        torch.stack(clouds) if clouds else torch.empty(0, 2, num_points, 2),
        torch.tensor(failures, dtype=torch.bool),
    )


def chamfer_distance(prediction: Tensor, target: Tensor) -> Tensor:
    distances = torch.cdist(
        prediction,
        target,
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    return (distances.min(-1).values.mean(-1) + distances.min(-2).values.mean(-1)) / 2


class LPIPS(MeanMetric):
    def __init__(self) -> None:
        super().__init__()
        self.model = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True, reduction="none", sync_on_compute=False
        )

    def update(self, prediction: Tensor, target: Tensor) -> None:
        super().update(self.model(prediction, target))


class Evaluation(Callback):
    def __init__(self, splits: tuple[str, ...] = ("",)) -> None:
        self.splits = splits
        self.metrics: list[MetricCollection] = []

    def setup(
        self,
        trainer: Trainer,  # noqa: ARG002
        pl_module: LightningModule,  # noqa: ARG002
        stage: str,
    ) -> None:
        if stage == "test":
            reset_seed()

    def on_test_start(self, trainer: Trainer, pl_module: LightningModule) -> None:  # noqa: ARG002
        self.metrics = [
            MetricCollection(
                {
                    "l1": MeanAbsoluteError(),
                    "chamfer_distance": MeanMetric(),
                    "ssim": StructuralSimilarityIndexMeasure(data_range=1.0),
                    "lpips": LPIPS(),
                    "fid": FrechetInceptionDistance(feature=2048),
                    "evaluation_failure_rate": MeanMetric(),
                    "sample_count": SumMetric(),
                }
            )
            .to(pl_module.device)
            .eval()
            for _ in self.splits
        ]
        for metrics in self.metrics:
            metrics.requires_grad_(requires_grad=False)
            cast("Any", metrics["fid"]).orig_dtype = torch.float32

    @torch.no_grad()
    def on_test_batch_end(
        self,
        trainer: Trainer,  # noqa: ARG002
        pl_module: LightningModule,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: object,  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,
    ) -> None:
        result = cast("dict[str, Tensor]", outputs)
        logits = result["logits"]
        predicted_coords = result["predicted_coords"]
        target_types, target_coords = result["types"], result["coords"]
        representation = cast(
            "Representation", getattr(pl_module, "representation", "svg")
        )
        images, clouds, failures = _prepare_evaluation(
            outlines_from_tensors(
                logits.argmax(-1),
                predicted_coords,
                representation=representation,
            ),
            outlines_from_tensors(
                target_types,
                target_coords,
                representation=representation,
                enforce_g1=False,
            ),
        )
        metrics = self.metrics[dataloader_idx]
        with (
            torch.autocast(device_type=pl_module.device.type, enabled=False),
            torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False,
            ),
        ):
            cast("Any", metrics["sample_count"]).update(images.size(0))
            cast("Any", metrics["evaluation_failure_rate"]).update(
                failures.to(device=pl_module.device, dtype=torch.float32)
            )
            if not images.size(0):
                return
            prediction, target = images.to(pl_module.device).unbind(1)
            predicted_points, target_points = clouds.to(pl_module.device).unbind(1)
            cast("Any", metrics["chamfer_distance"]).update(
                chamfer_distance(predicted_points, target_points)
            )
            predicted_gray = prediction.float() / 255
            target_gray = target.float() / 255
            cast("Any", metrics["l1"]).update(predicted_gray, target_gray)
            cast("Any", metrics["ssim"]).update(predicted_gray, target_gray)
            cast("Any", metrics["lpips"]).update(
                predicted_gray.expand(-1, 3, -1, -1),
                target_gray.expand(-1, 3, -1, -1),
            )
            cast("Any", metrics["fid"]).update(
                prediction.expand(-1, 3, -1, -1), real=False
            )
            cast("Any", metrics["fid"]).update(target.expand(-1, 3, -1, -1), real=True)

    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:  # noqa: ARG002
        for split, metrics in zip(self.splits, self.metrics, strict=True):
            prefix = f"test/{split}/" if split else "test/"
            count = cast("Any", metrics["sample_count"]).compute()
            values = {
                prefix + "sample_count": count,
                prefix + "evaluation_failure_rate": cast(
                    "Any", metrics["evaluation_failure_rate"]
                ).compute(),
            }
            for name in ("chamfer_distance", "l1", "ssim", "lpips", "fid"):
                minimum = 2 if name == "fid" else 1
                if count >= minimum:
                    values[prefix + name] = cast("Any", metrics[name]).compute()
            pl_module.log_dict(values, sync_dist=False)
            metrics.reset()

    def on_test_end(self, trainer: Trainer, pl_module: LightningModule) -> None:  # noqa: ARG002
        self.metrics = []
