"""Small causal models for the GOAT copy-mixture reproduction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from goat import GoatAttention


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 32
    seq_len: int = 64
    d_model: int = 96
    n_layers: int = 2
    n_heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.0
    goat_pos_rank: int = 4
    goat_abs_rank: int = 4
    goat_prior_init: str = "seeded"
    routing_only: bool = False


class StandardCausalAttention(nn.Module):
    """Uniform-prior scaled dot-product attention baseline."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        if self.head_dim * cfg.n_heads != cfg.d_model:
            raise ValueError("d_model must be divisible by n_heads.")
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.out_proj(y)


class GoatCausalAttention(nn.Module):
    """GOAT attention using the paper's released implementation."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn = GoatAttention.for_gpt(
            embed_dim=cfg.d_model,
            num_heads=cfg.n_heads,
            dropout=cfg.dropout,
            pos_rank=cfg.goat_pos_rank,
            abs_rank=cfg.goat_abs_rank,
            enable_key_bias=True,
            init_scale_prior=3e-3,
            training_seq_len=cfg.seq_len,
            prior_init=cfg.goat_prior_init,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.attn(x, x, x, is_causal=True, need_weights=False)
        return out[0] if isinstance(out, tuple) else out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, variant: str) -> None:
        super().__init__()
        self.routing_only = cfg.routing_only
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.attn = GoatCausalAttention(cfg) if variant == "goat" else StandardCausalAttention(cfg)
        hidden = int(cfg.d_model * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, cfg.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.attn(self.ln1(x))
        if self.routing_only:
            return attn_out
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class CopyMixtureLM(nn.Module):
    def __init__(self, cfg: ModelConfig, variant: str) -> None:
        super().__init__()
        if variant not in {"goat", "standard"}:
            raise ValueError(f"Unknown variant {variant!r}.")
        self.cfg = cfg
        self.variant = variant
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, variant) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.token_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(input_ids) * math.sqrt(self.cfg.d_model)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    def first_goat_attention(self) -> GoatAttention | None:
        for module in self.modules():
            if isinstance(module, GoatAttention):
                return module
        return None


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
