from typing import Literal

import torch
from lightning.pytorch import LightningModule
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer
from torchfont.nn import OutlineLoss

from flowvecfont.common.evaluation import (
    _prepare_evaluation,
    chamfer_distance,
    outlines_from_tensors,
)
from flowvecfont.common.nodes import NodeOutlineLoss
from flowvecfont.common.optim import (
    preallocate_grad_buffers,
    uses_compiled_grad_accumulation,
)
from flowvecfont.vae.data import TEST_SPLITS
from flowvecfont.vae.model import VAE


class LitVAE(LightningModule):
    def __init__(
        self,
        *,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_layers: int,
        max_len: int = 256,
        num_latent_tokens: int = 32,
        latent_dim: int = 16,
        representation: Literal["svg", "node"] = "svg",
        kl_weight: float = 1e-4,
        lr: float = 1e-4,
        compile_model: bool = True,
        compile_mode: str = "max-autotune",
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["compile_model", "compile_mode"])
        self.representation = representation
        self.model = VAE(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_layers=num_layers,
            max_len=max_len,
            num_latent_tokens=num_latent_tokens,
            latent_dim=latent_dim,
            representation=representation,
        )
        self.loss: nn.Module = (
            NodeOutlineLoss(
                coordinate_loss="l1",
                type_weight=1.0,
                coordinate_weight=3.0,
            )
            if representation == "node"
            else OutlineLoss(
                coordinate_loss="l1",
                type_weight=1.0,
                coordinate_weight=3.0,
                reduction="none",
            )
        )
        self.kl_weight = kl_weight
        self.lr = lr
        self.compile_model = compile_model

        if self.compile_model:
            torch.compiler.config.force_cudagraph_gc = True
            self.model.encoder.compile(fullgraph=True, mode=compile_mode)
            self.model.decoder.compile(fullgraph=True, mode=compile_mode)

    def forward(
        self,
        types: Tensor,
        coords: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.model(types, coords)

    def _shared_step(
        self, batch: tuple[Tensor, Tensor], stage: str
    ) -> dict[str, Tensor]:
        types, coords = batch
        type_logits, coord_pred, mu, logvar = self(types, coords)

        recon_loss = self.loss(type_logits, coord_pred, types, coords).mean()
        kl_loss = (
            0.5 * (mu.square() + logvar.exp() - 1.0 - logvar).sum(dim=(1, 2))
        ).mean()
        loss = recon_loss + self.kl_weight * kl_loss

        sync_dist = stage != "train"
        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=True,
            sync_dist=sync_dist,
            add_dataloader_idx=False,
        )
        self.log_dict(
            {f"{stage}/recon_loss": recon_loss, f"{stage}/kl_loss": kl_loss},
            sync_dist=sync_dist,
            add_dataloader_idx=False,
        )
        return {
            "loss": loss,
            "logits": type_logits,
            "predicted_coords": coord_pred,
            "types": types,
            "coords": coords,
        }

    def on_train_start(self) -> None:
        if uses_compiled_grad_accumulation(
            compile_model=self.compile_model, trainer=self._trainer
        ):
            preallocate_grad_buffers(self.model)

    def optimizer_zero_grad(
        self,
        epoch: int,  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
        optimizer: Optimizer,
    ) -> None:
        set_to_none = not uses_compiled_grad_accumulation(
            compile_model=self.compile_model, trainer=self._trainer
        )
        optimizer.zero_grad(set_to_none=set_to_none)

    def on_train_batch_start(
        self,
        batch: tuple[Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def on_validation_batch_start(
        self,
        batch: tuple[Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def on_test_batch_start(
        self,
        batch: tuple[Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def training_step(
        self,
        batch: tuple[Tensor, Tensor],
        batch_idx: int,  # noqa: ARG002
    ) -> Tensor:
        return self._shared_step(batch, "train")["loss"]

    def validation_step(
        self,
        batch: tuple[Tensor, Tensor],
        batch_idx: int,
    ) -> dict[str, Tensor]:
        out = self._shared_step(batch, "val")
        if batch_idx == 0:
            pred_outlines = outlines_from_tensors(
                out["logits"].argmax(-1),
                out["predicted_coords"],
                representation=self.representation,
            )
            gt_outlines = outlines_from_tensors(
                out["types"],
                out["coords"],
                representation=self.representation,
                enforce_g1=False,
            )
            images, clouds, failures = _prepare_evaluation(pred_outlines, gt_outlines)
            metrics: dict[str, Tensor] = {}
            if failures.numel():
                metrics["val/evaluation_failure_rate"] = failures.to(
                    device=self.device, dtype=torch.float32
                ).mean()
            if images.size(0):
                prediction, target = images.to(self.device).unbind(1)
                predicted_points, target_points = clouds.to(self.device).unbind(1)
                metrics["val/chamfer_distance"] = chamfer_distance(
                    predicted_points, target_points
                ).mean()
                metrics["val/l1"] = (
                    prediction.float() / 255.0 - target.float() / 255.0
                ).abs().mean()
            if metrics:
                self.log_dict(metrics, sync_dist=True, add_dataloader_idx=False)
        return out

    def test_step(
        self,
        batch: tuple[Tensor, Tensor],
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,
    ) -> dict[str, Tensor]:
        return self._shared_step(batch, f"test/{TEST_SPLITS[dataloader_idx]}")

    def configure_optimizers(self) -> AdamW:
        params = list(self.named_parameters())
        decay_params = [
            p
            for name, p in params
            if p.requires_grad and p.ndim > 1 and not name.endswith(".bias")
        ]
        nodecay_params = [
            p
            for name, p in params
            if p.requires_grad and (p.ndim <= 1 or name.endswith(".bias"))
        ]

        return AdamW(
            [
                {"params": decay_params},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=self.lr,
        )
