from typing import cast

import torch
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.embeddings import (
    TimestepEmbedding,
    Timesteps,
    get_1d_sincos_pos_embed_from_grid,
)
from diffusers.models.normalization import AdaLayerNormContinuous, AdaLayerNormZero
from torch import Tensor, nn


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


class Flow(nn.Module):
    position_embedding: Tensor

    def __init__(
        self,
        *,
        latent_dim: int,
        num_latent_tokens: int,
        num_references: int,
        num_characters: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_layers: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            msg = f"d_model ({d_model}) must be divisible by nhead ({nhead})"
            raise ValueError(msg)
        self.num_latent_tokens = num_latent_tokens
        self.num_characters = num_characters

        self.time_projection = Timesteps(
            num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.time_embedding = TimestepEmbedding(256, d_model)
        self.latent_embedding = nn.Linear(latent_dim, d_model)
        self.role_embedding = nn.Parameter(torch.empty(2, d_model))
        self.reference_embedding = nn.Parameter(torch.empty(num_references, d_model))
        self.null_reference = nn.Parameter(torch.empty(1, d_model))
        self.character_embedding = nn.Embedding(num_characters + 1, d_model)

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
        nn.init.normal_(self.role_embedding, std=0.02)
        nn.init.normal_(self.reference_embedding, std=0.02)
        nn.init.normal_(self.null_reference, std=0.02)
        nn.init.normal_(self.character_embedding.weight, std=0.02)
        nn.init.normal_(self.time_embedding.linear_1.weight, std=0.02)
        nn.init.normal_(self.time_embedding.linear_2.weight, std=0.02)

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
        style_refs: Tensor,
        char_ids: Tensor,
        *,
        drop_condition: Tensor | None = None,
    ) -> Tensor:
        if timestep.ndim == 0:
            timestep = timestep.expand(sample.size(0))
        timestep = timestep.to(device=sample.device)
        time = self.time_projection(timestep).to(dtype=sample.dtype)
        condition = self.time_embedding(time)
        char_ids = char_ids.masked_fill(char_ids < 0, self.num_characters)
        if drop_condition is not None:
            char_ids = char_ids.masked_fill(drop_condition, self.num_characters)
        condition = condition + self.character_embedding(char_ids)

        refs = self.latent_embedding(style_refs)
        if drop_condition is not None:
            refs = torch.where(
                drop_condition[:, None, None, None],
                self.null_reference[None, None].to(refs.dtype),
                refs,
            )
        refs = refs + self.position_embedding.to(refs.dtype)
        refs = refs + self.role_embedding[1].to(refs.dtype)
        refs = refs + self.reference_embedding[None, :, None].to(refs.dtype)

        tokens = self.latent_embedding(sample)
        tokens = tokens + self.position_embedding.to(tokens.dtype)
        tokens = tokens + self.role_embedding[0].to(tokens.dtype)
        tokens = torch.cat([tokens, refs.flatten(1, 2)], dim=1)

        for block in self.blocks:
            tokens = block(tokens, timestep=condition)

        tokens = self.norm_out(tokens[:, : self.num_latent_tokens], condition)
        return self.projection(tokens)
