import math
from pathlib import Path
from typing import TYPE_CHECKING, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from lightning.pytorch import Callback, LightningModule
from lightning.pytorch.loggers import TensorBoardLogger
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from torch import Tensor
from torchfont import ElementType, Outline

from flowvecfont.common.evaluation import outlines_from_tensors

if TYPE_CHECKING:
    from lightning.pytorch import Trainer
    from matplotlib.axes import Axes

    from flowvecfont.common.nodes import Representation


def _finite(*values: float) -> bool:
    return all(math.isfinite(value) for value in values)


def _outline_path(outline: Outline) -> MplPath | None:  # noqa: C901
    vertices: list[tuple[float, float]] = []
    codes: list[int] = []
    subpath_start: tuple[float, float] | None = None

    for element, row in zip(
        outline.types.tolist(), outline.coords.tolist(), strict=True
    ):
        element_type = ElementType(element)
        if element_type is ElementType.END:
            break
        if element_type is ElementType.PAD:
            continue

        if element_type is ElementType.MOVE_TO:
            endpoint = (row[4], row[5])
            if _finite(*endpoint):
                vertices.append(endpoint)
                codes.append(int(MplPath.MOVETO))
                subpath_start = endpoint
        elif element_type is ElementType.LINE_TO and subpath_start is not None:
            endpoint = (row[4], row[5])
            if _finite(*endpoint):
                vertices.append(endpoint)
                codes.append(int(MplPath.LINETO))
        elif element_type is ElementType.QUAD_TO and subpath_start is not None:
            points = ((row[0], row[1]), (row[4], row[5]))
            if _finite(*(coordinate for point in points for coordinate in point)):
                vertices.extend(points)
                codes.extend((int(MplPath.CURVE3), int(MplPath.CURVE3)))
        elif element_type is ElementType.CURVE_TO and subpath_start is not None:
            points = ((row[0], row[1]), (row[2], row[3]), (row[4], row[5]))
            if _finite(*(coordinate for point in points for coordinate in point)):
                vertices.extend(points)
                codes.extend((int(MplPath.CURVE4),) * 3)
        elif element_type is ElementType.CLOSE and subpath_start is not None:
            vertices.append(subpath_start)
            codes.append(int(MplPath.CLOSEPOLY))
            subpath_start = None

    return MplPath(vertices, codes) if vertices else None


def draw_reconstruction(
    ax: Axes,
    target: MplPath | None,
    prediction: MplPath | None,
) -> None:
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.25, 1.25)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    palette = sns.color_palette()
    for path, color in zip((target, prediction), palette[:2], strict=True):
        if path is not None:
            ax.add_patch(
                PathPatch(
                    path,
                    facecolor=mpl.colors.to_rgba(color, 0.35),
                    edgecolor=color,
                    zorder=1,
                ),
            )


class Visualization(Callback):
    def __init__(
        self,
        splits: tuple[str, ...] = ("",),
        *,
        max_samples: int = 16,
    ) -> None:
        self.splits = splits
        self.max_samples = max_samples
        self._log_dir: str | None = None
        self._representation: Representation = "svg"
        self._test_batches: list[list[dict[str, Tensor]]] = []

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        del stage
        self._log_dir = trainer.log_dir
        self._representation = cast(
            "Representation", getattr(pl_module, "representation", "svg")
        )

    @staticmethod
    def _prepare(
        outputs: dict[str, Tensor],
        count: int,
    ) -> dict[str, Tensor]:
        return {
            "target_types": outputs["types"][:count].detach().cpu(),
            "target_coords": outputs["coords"][:count].detach().cpu(),
            "prediction_types": outputs["logits"][:count].argmax(-1).detach().cpu(),
            "prediction_coords": outputs["predicted_coords"][:count].detach().cpu(),
        }

    def _save(
        self,
        trainer: Trainer,
        split: str,
        stem: str,
        outputs: dict[str, Tensor],
    ) -> None:
        if not trainer.is_global_zero or self._log_dir is None:
            return

        tensorboard_loggers = [
            logger
            for logger in trainer.loggers
            if isinstance(logger, TensorBoardLogger)
        ]

        directory = Path(self._log_dir) / "visualizations" / split
        directory.mkdir(parents=True, exist_ok=True)
        count = min(self.max_samples, outputs["target_types"].size(0))
        target_outlines = outlines_from_tensors(
            outputs["target_types"][:count],
            outputs["target_coords"][:count],
            representation=self._representation,
            enforce_g1=False,
        )
        prediction_outlines = outlines_from_tensors(
            outputs["prediction_types"][:count],
            outputs["prediction_coords"][:count],
            representation=self._representation,
        )
        for index in range(count):
            target = _outline_path(target_outlines[index])
            prediction = _outline_path(prediction_outlines[index])
            with sns.axes_style("white"):
                figure, ax = plt.subplots(figsize=(2.0, 2.0))
            draw_reconstruction(ax, target, prediction)
            figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
            figure.savefig(directory / f"{stem}_{index:04d}.svg")
            for logger in tensorboard_loggers:
                logger.experiment.add_figure(
                    f"reconstruction/{split}/{index:04d}",
                    figure,
                    global_step=trainer.global_step,
                    close=False,
                )
            plt.close(figure)

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: tuple[Tensor, Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del pl_module, batch, dataloader_idx
        if trainer.sanity_checking or not trainer.is_global_zero or batch_idx != 0:
            return
        reconstruction = self._prepare(
            cast("dict[str, Tensor]", outputs), self.max_samples
        )
        stem = f"epoch_{trainer.current_epoch:04d}_step_{trainer.global_step:08d}"
        self._save(trainer, "val", stem, reconstruction)

    def on_test_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del trainer, pl_module
        self._test_batches = [[] for _ in self.splits]

    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del pl_module, batch, batch_idx
        if not trainer.is_global_zero:
            return
        batches = self._test_batches[dataloader_idx]
        collected = sum(batch["target_types"].size(0) for batch in batches)
        if collected >= self.max_samples:
            return
        take = self.max_samples - collected
        result = cast("dict[str, Tensor]", outputs)
        batches.append(self._prepare(result, take))

    def on_test_epoch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        del pl_module
        for split, batches in zip(self.splits, self._test_batches, strict=True):
            if not batches:
                continue
            combined = {
                key: torch.cat([batch[key] for batch in batches]) for key in batches[0]
            }
            directory = f"test/{split}" if split else "test"
            self._save(trainer, directory, "overview", combined)
        self._test_batches.clear()
