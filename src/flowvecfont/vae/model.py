import torch
from torch import Tensor, nn
from torchfont import ElementType
from torchfont.nn import OutlineEmbedding
from transformers.models.modernbert.configuration_modernbert import ModernBertConfig
from transformers.models.modernbert.modeling_modernbert import ModernBertModel

from flowvecfont.common.nodes import NodeOutlineEmbedding, NodeType, Representation


class Unembedding(nn.Module):
    def __init__(self, d_model: int, *, num_types: int = len(ElementType)) -> None:
        super().__init__()
        self.type_head = nn.Linear(d_model, num_types)
        self.coord_head = nn.Linear(d_model, 6)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:  # ty: ignore[invalid-mutable-override]
        return self.type_head(tokens), self.coord_head(tokens)


class Encoder(nn.Module):
    def __init__(
        self,
        config: ModernBertConfig,
        num_latent_tokens: int,
        latent_dim: int,
        *,
        representation: Representation = "svg",
    ) -> None:
        super().__init__()
        self.num_latent_tokens = num_latent_tokens
        self.representation = representation
        self.pad_id = (
            NodeType.PAD.value if representation == "node" else ElementType.PAD.value
        )
        self.latent_token = nn.Parameter(
            torch.zeros(1, num_latent_tokens, config.hidden_size)
        )
        self.embed: nn.Module = (
            NodeOutlineEmbedding(config.hidden_size)
            if representation == "node"
            else OutlineEmbedding(config.hidden_size)
        )
        self.transformer = ModernBertModel(config)
        self.transformer.embeddings.tok_embeddings.weight.requires_grad = False
        self.to_moments = nn.Linear(config.hidden_size, 2 * latent_dim)

    def forward(self, types: Tensor, coords: Tensor) -> tuple[Tensor, Tensor]:  # ty: ignore[invalid-mutable-override]
        batch_size = types.size(0)
        latent_tokens = self.latent_token.expand(batch_size, -1, -1)
        source = torch.cat([latent_tokens, self.embed(types, coords)], dim=1)

        token_attend = types != self.pad_id
        latent_attend = token_attend.new_ones(batch_size, self.num_latent_tokens)
        attention_mask = torch.cat([latent_attend, token_attend], dim=1)

        encoded = self.transformer(inputs_embeds=source, attention_mask=attention_mask)
        moments = self.to_moments(
            encoded.last_hidden_state[:, : self.num_latent_tokens]
        )
        mu, logvar = moments.chunk(2, dim=-1)
        return mu, logvar.clamp(-30.0, 20.0)


class Decoder(nn.Module):
    def __init__(
        self,
        config: ModernBertConfig,
        max_len: int,
        num_latent_tokens: int,
        latent_dim: int,
        *,
        num_types: int = len(ElementType),
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.num_latent_tokens = num_latent_tokens
        self.from_latent = nn.Linear(latent_dim, config.hidden_size)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.transformer = ModernBertModel(config)
        self.transformer.embeddings.tok_embeddings.weight.requires_grad = False
        self.unembed = Unembedding(config.hidden_size, num_types=num_types)

    def forward(self, latent: Tensor) -> tuple[Tensor, Tensor]:  # ty: ignore[invalid-mutable-override]
        batch_size = latent.size(0)
        mask_tokens = self.mask_token.expand(batch_size, self.max_len, -1)
        target = torch.cat([self.from_latent(latent), mask_tokens], dim=1)
        decoded = self.transformer(inputs_embeds=target).last_hidden_state
        return self.unembed(decoded[:, self.num_latent_tokens :])


class VAE(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_layers: int,
        max_len: int = 256,
        num_latent_tokens: int = 32,
        latent_dim: int = 16,
        representation: Representation = "svg",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.num_latent_tokens = num_latent_tokens
        self.latent_dim = latent_dim
        self.representation = representation
        num_types = len(NodeType) if representation == "node" else len(ElementType)
        pad_id = (
            NodeType.PAD.value if representation == "node" else ElementType.PAD.value
        )

        config = ModernBertConfig(
            hidden_size=d_model,
            num_hidden_layers=num_layers,
            num_attention_heads=nhead,
            intermediate_size=dim_feedforward,
            max_position_embeddings=num_latent_tokens + max_len,
            layer_types=["full_attention"] * num_layers,
            rope_parameters={
                "full_attention": {"rope_type": "default", "rope_theta": 10000.0}
            },
            vocab_size=1,
            pad_token_id=pad_id,
            bos_token_id=None,
            eos_token_id=None,
            cls_token_id=None,
            sep_token_id=None,
        )

        self.encoder = Encoder(
            config, num_latent_tokens, latent_dim, representation=representation
        )
        self.decoder = Decoder(
            config, max_len, num_latent_tokens, latent_dim, num_types=num_types
        )

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        types: Tensor,
        coords: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, logvar = self.encoder(types, coords)
        latent = self.sample_posterior(mu, logvar) if self.training else mu
        type_logits, coord_pred = self.decoder(latent)
        return type_logits, coord_pred, mu, logvar

    @staticmethod
    def sample_posterior(mu: Tensor, logvar: Tensor) -> Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
