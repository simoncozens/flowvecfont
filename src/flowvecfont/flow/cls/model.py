from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.embeddings import (
    TimestepEmbedding,
    Timesteps,
    get_1d_sincos_pos_embed_from_grid,
)
from diffusers.models.normalization import AdaLayerNormContinuous, AdaLayerNormZero
from torch import Tensor, nn

if TYPE_CHECKING:
    from collections.abc import Sequence


class _AdaLayerNormZeroAdapter(AdaLayerNormZero):
    def forward(
        self,
        x: Tensor,
        timestep: Tensor | None = None,
        class_labels: Tensor | None = None,
        hidden_dtype: torch.dtype | None = None,
        emb: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        del class_labels, hidden_dtype
        return super().forward(x, emb=timestep if emb is None else emb)


class MetricEmbedding(nn.Module):
    """Embed z-scored continuous fontquant metrics and their validity mask."""

    metric_mean: Tensor
    metric_std: Tensor

    def __init__(
        self,
        num_metrics: int,
        d_model: int,
        *,
        metric_means: Sequence[float] | None = None,
        metric_stds: Sequence[float] | None = None,
        clamp_std: float = 5.0,
    ) -> None:
        super().__init__()
        if num_metrics <= 0:
            msg = f"num_metrics must be positive, got {num_metrics}"
            raise ValueError(msg)
        self.num_metrics = num_metrics
        self.clamp_std = clamp_std

        means = (
            torch.tensor(list(metric_means), dtype=torch.float32)
            if metric_means is not None and len(metric_means) > 0
            else torch.zeros(num_metrics, dtype=torch.float32)
        )
        stds = (
            torch.tensor(list(metric_stds), dtype=torch.float32)
            if metric_stds is not None and len(metric_stds) > 0
            else torch.ones(num_metrics, dtype=torch.float32)
        )
        if means.shape != (num_metrics,) or stds.shape != (num_metrics,):
            msg = (
                f"Expected metric_means/stds of length {num_metrics}, "
                f"got {tuple(means.shape)} and {tuple(stds.shape)}"
            )
            raise ValueError(msg)
        stds = stds.clamp_min(1e-6)
        self.register_buffer("metric_mean", means)
        self.register_buffer("metric_std", stds)

        self.linear_1 = nn.Linear(2 * num_metrics, d_model)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(d_model, d_model)

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        metrics: Tensor,
        metrics_mask: Tensor | None = None,
        *,
        dtype: torch.dtype,
    ) -> Tensor:
        norm = ((metrics.float() - self.metric_mean) / self.metric_std).clamp(
            -self.clamp_std, self.clamp_std
        )
        if metrics_mask is None:
            valid = torch.isfinite(norm)
        else:
            valid = metrics_mask.to(device=norm.device, dtype=torch.bool) & (
                torch.isfinite(norm)
            )
        norm = torch.where(valid, norm, torch.zeros_like(norm))
        features = torch.cat([norm, valid.to(norm.dtype)], dim=-1).to(dtype=dtype)
        return self.linear_2(self.act(self.linear_1(features)))


class Flow(nn.Module):
    position_embedding: Tensor

    def __init__(
        self,
        *,
        latent_dim: int,
        num_latent_tokens: int,
        num_fonts: int,
        num_characters: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_layers: int,
        dropout: float = 0.0,
        num_metrics: int = 0,
        metric_means: Sequence[float] | None = None,
        metric_stds: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            msg = f"d_model ({d_model}) must be divisible by nhead ({nhead})"
            raise ValueError(msg)
        if num_metrics < 0:
            msg = f"num_metrics must be non-negative, got {num_metrics}"
            raise ValueError(msg)
        self.num_latent_tokens = num_latent_tokens
        self.num_fonts = num_fonts
        self.num_characters = num_characters
        self.num_metrics = num_metrics

        self.time_projection = Timesteps(
            num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.time_embedding = TimestepEmbedding(256, d_model)
        self.latent_embedding = nn.Linear(latent_dim, d_model)
        self.font_embedding = nn.Embedding(num_fonts + 1, d_model)
        self.character_embedding = nn.Embedding(num_characters + 1, d_model)
        self.metric_embedding: MetricEmbedding | None = (
            MetricEmbedding(
                num_metrics,
                d_model,
                metric_means=metric_means,
                metric_stds=metric_stds,
            )
            if num_metrics > 0
            else None
        )

        position_embedding = get_1d_sincos_pos_embed_from_grid(
            d_model,
            torch.arange(num_latent_tokens),
            output_type="pt",
            dtype=torch.float32,
        )
        self.register_buffer("position_embedding", position_embedding.unsqueeze(0))
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            block = BasicTransformerBlock(
                dim=d_model,
                num_attention_heads=nhead,
                attention_head_dim=d_model // nhead,
                dropout=dropout,
                ff_inner_dim=dim_feedforward,
                norm_type="ada_norm_zero",
                num_embeds_ada_norm=1,
                attention_bias=True,
                norm_elementwise_affine=False,
                norm_eps=1e-6,
                activation_fn="gelu-approximate",
            )
            block.norm1 = _AdaLayerNormZeroAdapter(d_model)
            self.blocks.append(block)

        self.norm_out = AdaLayerNormContinuous(
            d_model, d_model, elementwise_affine=False, eps=1e-6
        )
        self.projection = nn.Linear(d_model, latent_dim)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        def init_linear(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(init_linear)
        nn.init.normal_(self.font_embedding.weight, std=0.02)
        nn.init.normal_(self.character_embedding.weight, std=0.02)
        nn.init.normal_(self.time_embedding.linear_1.weight, std=0.02)
        nn.init.normal_(self.time_embedding.linear_2.weight, std=0.02)
        if self.metric_embedding is not None:
            nn.init.normal_(self.metric_embedding.linear_1.weight, std=0.02)
            nn.init.normal_(self.metric_embedding.linear_2.weight, std=0.02)

        for block in self.blocks:
            norm = cast("_AdaLayerNormZeroAdapter", block.norm1)
            nn.init.zeros_(norm.linear.weight)
            nn.init.zeros_(norm.linear.bias)

        nn.init.zeros_(self.norm_out.linear.weight)
        nn.init.zeros_(self.norm_out.linear.bias)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        sample: Tensor,
        timestep: Tensor,
        font_ids: Tensor,
        char_ids: Tensor,
        metrics: Tensor | None = None,
        metrics_mask: Tensor | None = None,
    ) -> Tensor:
        if timestep.ndim == 0:
            timestep = timestep.expand(sample.size(0))
        timestep = timestep.to(device=sample.device)
        time = self.time_projection(timestep).to(dtype=sample.dtype)
        condition = (
            self.time_embedding(time)
            + self.font_embedding(font_ids)
            + self.character_embedding(char_ids)
        )
        if self.metric_embedding is not None:
            if metrics is None:
                metrics = torch.zeros(
                    (sample.size(0), self.num_metrics),
                    device=sample.device,
                    dtype=torch.float32,
                )
                metrics_mask = torch.zeros(
                    (sample.size(0), self.num_metrics),
                    device=sample.device,
                    dtype=torch.bool,
                )
            condition = condition + self.metric_embedding(
                metrics, metrics_mask, dtype=condition.dtype
            )

        tokens = self.latent_embedding(sample)
        tokens = tokens + self.position_embedding.to(tokens.dtype)

        for block in self.blocks:
            tokens = block(tokens, timestep=condition)

        tokens = self.norm_out(tokens, condition)
        return self.projection(tokens)
