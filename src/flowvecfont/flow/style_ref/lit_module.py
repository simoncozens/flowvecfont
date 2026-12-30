import ast
from pathlib import Path
from typing import Any, Literal, cast

import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import Tensor
from torch.optim import Optimizer

from flowvecfont.common.alignment import (
    DEFAULT_ALIGN_HUBER_BETA,
    DEFAULT_ALIGN_SIGMA_FLOOR,
    compute_flow_alignment_loss,
    validate_alignment_hparams,
)
from flowvecfont.common.evaluation import (
    _outlines,
    _prepare_evaluation,
    chamfer_distance,
)
from flowvecfont.common.optim import (
    configure_flow_optimizers,
    preallocate_grad_buffers,
    resolve_total_steps,
    uses_compiled_grad_accumulation,
    validate_optim_hparams,
)
from flowvecfont.flow.style_ref.data import TEST_SPLITS, ReferenceBatch
from flowvecfont.flow.style_ref.model import Flow
from flowvecfont.vae.lit_module import LitVAE
from flowvecfont.vae.model import VAE


class LitFlow(LightningModule):
    def __init__(
        self,
        *,
        vae_checkpoint: str | Path | dict[str, Any] | None = None,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_layers: int,
        num_references: int,
        num_characters: int,
        dropout: float = 0.0,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        lr_schedule: Literal["constant", "cosine"] = "constant",
        lr_warmup_steps: int = 0,
        lr_min_ratio: float = 0.01,
        compile_model: bool = True,
        compile_mode: str = "max-autotune",
        num_train_timesteps: int = 1000,
        align_loss_weight: float = 0.5,
        align_min_t: float = 0.80,
        align_huber_beta: float = DEFAULT_ALIGN_HUBER_BETA,
        align_sigma_floor: float = DEFAULT_ALIGN_SIGMA_FLOOR,
    ) -> None:
        super().__init__()
        if vae_checkpoint is None:
            msg = "vae_checkpoint is required unless loading from a checkpoint"
            raise ValueError(msg)
        validate_optim_hparams(
            dropout=dropout,
            weight_decay=weight_decay,
            lr_schedule=lr_schedule,
            lr_warmup_steps=lr_warmup_steps,
            lr_min_ratio=lr_min_ratio,
        )
        validate_alignment_hparams(
            align_loss_weight=align_loss_weight,
            align_min_t=align_min_t,
            align_huber_beta=align_huber_beta,
            align_sigma_floor=align_sigma_floor,
        )
        self.save_hyperparameters(ignore=["compile_model", "compile_mode"])
        if isinstance(vae_checkpoint, str) and vae_checkpoint.lstrip().startswith("{"):
            parsed = ast.literal_eval(vae_checkpoint)
            if isinstance(parsed, dict):
                vae_checkpoint = parsed
                self.save_hyperparameters({"vae_checkpoint": vae_checkpoint})
        if isinstance(vae_checkpoint, dict):
            self.vae = VAE(**vae_checkpoint)
        else:
            self.vae = LitVAE.load_from_checkpoint(
                vae_checkpoint, map_location="cpu", compile_model=False
            ).model
            config = self.vae.encoder.transformer.config
            self.save_hyperparameters(
                {
                    "vae_checkpoint": {
                        "d_model": self.vae.d_model,
                        "nhead": config.num_attention_heads,
                        "dim_feedforward": config.intermediate_size,
                        "num_layers": config.num_hidden_layers,
                        "max_len": self.vae.max_len,
                        "num_latent_tokens": self.vae.num_latent_tokens,
                        "latent_dim": self.vae.latent_dim,
                    },
                },
            )

        self.vae.requires_grad_(requires_grad=False)
        self.vae.eval()

        self.model = Flow(
            latent_dim=self.vae.latent_dim,
            num_latent_tokens=self.vae.num_latent_tokens,
            num_references=num_references,
            num_characters=num_characters,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.noise_scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=num_train_timesteps
        )
        self.num_references = num_references
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.lr_schedule = lr_schedule
        self.lr_warmup_steps = lr_warmup_steps
        self.lr_min_ratio = lr_min_ratio
        self.compile_model = compile_model
        self.num_train_timesteps = num_train_timesteps
        self.align_loss_weight = align_loss_weight
        self.align_min_t = align_min_t
        self.align_huber_beta = align_huber_beta
        self.align_sigma_floor = align_sigma_floor

        if self.compile_model:
            torch.compiler.config.force_cudagraph_gc = True
            self.vae.encoder.compile(fullgraph=True, mode=compile_mode)
            self.vae.decoder.compile(fullgraph=True, mode=compile_mode)
            self.model.compile(fullgraph=True, mode=compile_mode)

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

    def train(self, mode: bool = True) -> LitFlow:  # noqa: FBT001, FBT002
        super().train(mode)
        self.vae.eval()
        return self

    def forward(
        self,
        sample: Tensor,
        timestep: Tensor,
        style_refs: Tensor,
        char_ids: Tensor,
        *,
        drop_condition: Tensor | None = None,
    ) -> Tensor:
        return self.model(
            sample, timestep, style_refs, char_ids, drop_condition=drop_condition
        )

    def _compute_alignment_loss(
        self,
        noisy_data: Tensor,
        sigma: Tensor,
        predicted_velocity: Tensor,
        target_types: Tensor,
        char_ids: Tensor,
        x_group_ids: Tensor,
        y_group_ids: Tensor,
        tan_thetas: Tensor,
    ) -> Tensor:
        return compute_flow_alignment_loss(
            self.vae.decoder,
            noisy_data,
            sigma,
            predicted_velocity,
            target_types,
            char_ids >= 0,
            x_group_ids,
            y_group_ids,
            tan_thetas,
            align_min_t=self.align_min_t,
            huber_beta=self.align_huber_beta,
            sigma_floor=self.align_sigma_floor,
            compile_model=self.compile_model,
            representation=self.vae.representation,
        )

    def _shared_step(
        self,
        batch: ReferenceBatch | tuple[Tensor, Tensor, Tensor],
        stage: str,
    ) -> tuple[Tensor, Tensor]:
        types, coords, char_ids = batch[0], batch[1], batch[2]
        with torch.no_grad():
            mu, logvar = self.vae.encoder(types.flatten(0, 1), coords.flatten(0, 1))
            mu = mu.unflatten(0, (types.size(0), 1 + self.num_references))
            logvar = logvar.unflatten(0, (types.size(0), 1 + self.num_references))
            data = self.vae.sample_posterior(mu[:, 0], logvar[:, 0])
            style_refs = mu[:, 1:]

        noise = torch.randn_like(data)
        sigma = torch.rand(data.size(0), 1, 1, device=data.device)
        noisy_data = torch.lerp(data, noise, sigma.to(data.dtype))

        predicted_velocity = self(
            noisy_data,
            sigma.flatten() * self.num_train_timesteps,
            style_refs,
            char_ids,
            drop_condition=char_ids < 0,
        )
        flow_loss = torch.nn.functional.mse_loss(predicted_velocity, noise - data)
        if self.align_loss_weight > 0.0 and len(batch) == 6:  # noqa: PLR2004
            x_group_ids, y_group_ids, tan_thetas = batch[3], batch[4], batch[5]
            align_loss = self._compute_alignment_loss(
                noisy_data,
                sigma,
                predicted_velocity,
                types[:, 0],
                char_ids,
                x_group_ids,
                y_group_ids,
                tan_thetas,
            )
            loss = flow_loss + self.align_loss_weight * align_loss
        else:
            align_loss = flow_loss.new_zeros(())
            loss = flow_loss

        sync_dist = stage != "train"
        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=True,
            sync_dist=sync_dist,
            add_dataloader_idx=False,
        )
        self.log_dict(
            {f"{stage}/flow_loss": flow_loss, f"{stage}/align_loss": align_loss},
            sync_dist=sync_dist,
            add_dataloader_idx=False,
        )
        return loss, style_refs

    def on_train_batch_start(
        self,
        batch: ReferenceBatch | tuple[Tensor, Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def on_validation_batch_start(
        self,
        batch: ReferenceBatch | tuple[Tensor, Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def on_test_batch_start(
        self,
        batch: ReferenceBatch | tuple[Tensor, Tensor, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,  # noqa: ARG002
    ) -> None:
        if self.compile_model:
            torch.compiler.cudagraph_mark_step_begin()

    def training_step(
        self,
        batch: ReferenceBatch | tuple[Tensor, Tensor, Tensor],
        batch_idx: int,  # noqa: ARG002
    ) -> Tensor:
        loss, _ = self._shared_step(batch, "train")
        return loss

    def validation_step(
        self,
        batch: ReferenceBatch | tuple[Tensor, Tensor, Tensor],
        batch_idx: int,
    ) -> dict[str, Tensor] | None:
        _, style_refs = self._shared_step(batch, "val")
        if batch_idx != 0:
            return None

        types, coords, char_ids = batch[0], batch[1], batch[2]
        generator = torch.Generator(device=self.device).manual_seed(0)
        latent = self.sample_latents(style_refs, char_ids, generator=generator)
        logits, predicted_coords = self.vae.decoder(latent)

        images, clouds, failures = _prepare_evaluation(
            _outlines(logits.argmax(-1), predicted_coords),
            _outlines(types[:, 0], coords[:, 0]),
        )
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

        return {
            "logits": logits,
            "predicted_coords": predicted_coords,
            "types": types[:, 0],
            "coords": coords[:, 0],
        }

    def test_step(
        self,
        batch: ReferenceBatch | tuple[Tensor, Tensor, Tensor],
        batch_idx: int,  # noqa: ARG002
        dataloader_idx: int = 0,
    ) -> dict[str, Tensor]:
        _, style_refs = self._shared_step(batch, f"test/{TEST_SPLITS[dataloader_idx]}")
        types, coords, char_ids = batch[0], batch[1], batch[2]
        latent = self.sample_latents(style_refs, char_ids)
        logits, predicted_coords = self.vae.decoder(latent)
        return {
            "logits": logits,
            "predicted_coords": predicted_coords,
            "types": types[:, 0],
            "coords": coords[:, 0],
        }

    @torch.no_grad()
    def sample_latents(
        self,
        style_refs: Tensor,
        char_ids: Tensor,
        *,
        num_inference_steps: int = 32,
        guidance_scale: float = 3.0,
        cfg_min_sigma: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if not 0.0 <= cfg_min_sigma <= 1.0:
            msg = f"cfg_min_sigma must be in [0, 1], got {cfg_min_sigma}"
            raise ValueError(msg)
        parameter = next(self.model.parameters())
        device, dtype = parameter.device, parameter.dtype
        style_refs = style_refs.to(device=device, dtype=dtype)
        char_ids = char_ids.to(device=device, dtype=torch.long)
        batch_size = style_refs.size(0)
        sample = torch.randn(
            batch_size,
            self.model.num_latent_tokens,
            self.model.latent_embedding.in_features,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        self.noise_scheduler.set_timesteps(num_inference_steps, device=device)

        use_cfg_any = guidance_scale != 1.0 and cfg_min_sigma < 1.0
        cfg_style_refs = torch.cat([style_refs, style_refs]) if use_cfg_any else None
        cfg_char_ids = torch.cat([char_ids, char_ids]) if use_cfg_any else None
        drop_condition = (
            torch.cat(
                [
                    torch.ones(batch_size, device=device, dtype=torch.bool),
                    torch.zeros(batch_size, device=device, dtype=torch.bool),
                ]
            )
            if use_cfg_any
            else None
        )
        was_training = self.model.training
        self.model.eval()
        try:
            for timestep in cast("Tensor", self.noise_scheduler.timesteps):
                sigma = float(timestep.item()) / float(self.num_train_timesteps)
                apply_cfg = use_cfg_any and sigma >= cfg_min_sigma
                if apply_cfg:
                    model_input = torch.cat([sample, sample])
                    velocity = self(
                        model_input,
                        timestep.expand(model_input.size(0)),
                        cast("Tensor", cfg_style_refs),
                        cast("Tensor", cfg_char_ids),
                        drop_condition=drop_condition,
                    )
                    unconditional, conditional = velocity.chunk(2)
                    velocity = unconditional + guidance_scale * (
                        conditional - unconditional
                    )
                else:
                    velocity = self(
                        sample,
                        timestep.expand(batch_size),
                        style_refs,
                        char_ids,
                        drop_condition=None,
                    )
                sample = self.noise_scheduler.step(
                    velocity,
                    timestep,
                    sample,  # ty: ignore[invalid-argument-type]
                    return_dict=False,
                )[0]
        finally:
            self.model.train(was_training)
        return sample

    @torch.no_grad()
    def sample(
        self,
        style_ref_types: Tensor,
        style_ref_coords: Tensor,
        char_ids: Tensor,
        *,
        num_inference_steps: int = 32,
        guidance_scale: float = 3.0,
        cfg_min_sigma: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        style_refs, _ = self.vae.encoder(
            style_ref_types.flatten(0, 1), style_ref_coords.flatten(0, 1)
        )
        style_refs = style_refs.unflatten(
            0, (style_ref_types.size(0), self.num_references)
        )

        latent = self.sample_latents(
            style_refs,
            char_ids,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            cfg_min_sigma=cfg_min_sigma,
            generator=generator,
        )
        return self.vae.decoder(latent)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return configure_flow_optimizers(
            self.model,
            lr=self.lr,
            weight_decay=self.weight_decay,
            lr_schedule=self.lr_schedule,
            lr_warmup_steps=self.lr_warmup_steps,
            lr_min_ratio=self.lr_min_ratio,
            total_steps=resolve_total_steps(self._trainer),
        )
