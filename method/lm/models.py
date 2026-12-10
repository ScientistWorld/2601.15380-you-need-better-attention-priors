"""Byte-level GPT-style language models with interchangeable attention priors.

Variants (all share the same pre-norm decoder shell, sizes and initialisation):

* ``goat``  - GOAT attention: content logits plus a learned log-prior made of a
  relative Fourier term, a key-only sink term u(j) and a key-linear recency
  slope, all inside one SDPA call (paper Sec. 4, Algorithm 1). Training uses
  the paper's released implementation (``method/goat``); export uses
  ``GoatAttentionTS``, a TorchScript-compatible transcription of the same
  causal 1-D forward pass that is checked numerically against it.
* ``alibi`` - fixed linear distance bias (Press et al.), dense additive mask.
* ``rope``  - rotary position embedding (Su et al.).
* ``nope``  - standard causal attention with no positional term (uniform prior).
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat import GoatAttention  # noqa: E402  (paper's released implementation)

VOCAB = 256


@dataclass
class LMConfig:
    variant: str = "goat"
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    mlp_ratio: int = 4
    train_context: int = 512
    goat_pos_rank: int = 2      # paper Table 1: "Pos Rank 2"
    goat_abs_rank: int = 8      # paper Table 1: "Abs Rank 8"
    goat_key_bias: bool = True  # paper Table 1: "Key Bias enabled"
    goat_prior_init: str = "seeded"
    rope_base: float = 10000.0

    def to_dict(self) -> dict:
        return asdict(self)


def alibi_slopes(n_heads: int) -> torch.Tensor:
    def power_of_2(n: int) -> List[float]:
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * (start**i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        slopes = power_of_2(n_heads)
    else:
        closest = 2 ** math.floor(math.log2(n_heads))
        slopes = power_of_2(closest) + alibi_slopes(2 * closest)[0::2].tolist()[: n_heads - closest]
    return torch.tensor(slopes, dtype=torch.float32)


class _QKVAttention(nn.Module):
    """Shared projections: fused qkv (d -> 3d) and output projection."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.in_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)


class NoPEAttention(_QKVAttention):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, e = x.shape[0], x.shape[1], x.shape[2]
        qkv = self.in_proj(x)
        q = qkv[:, :, :e].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        k = qkv[:, :, e : 2 * e].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        v = qkv[:, :, 2 * e :].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape([b, n, e]))


class RoPEAttention(_QKVAttention):
    def __init__(self, d_model: int, n_heads: int, base: float = 10000.0) -> None:
        super().__init__(d_model, n_heads)
        half = self.head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / self.head_dim))
        self.register_buffer("inv_freq", inv_freq)
        self.half = half

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : self.half]
        x2 = x[..., self.half :]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, e = x.shape[0], x.shape[1], x.shape[2]
        qkv = self.in_proj(x)
        q = qkv[:, :, :e].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        k = qkv[:, :, e : 2 * e].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        v = qkv[:, :, 2 * e :].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        t = torch.arange(n, device=x.device, dtype=torch.float32)
        phases = t[:, None] * self.inv_freq[None, :]
        cos = torch.cos(phases).to(q.dtype)
        sin = torch.sin(phases).to(q.dtype)
        q = self._rotate(q, cos, sin)
        k = self._rotate(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape([b, n, e]))


class ALiBiAttention(_QKVAttention):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__(d_model, n_heads)
        self.register_buffer("slopes", alibi_slopes(n_heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, e = x.shape[0], x.shape[1], x.shape[2]
        qkv = self.in_proj(x)
        q = qkv[:, :, :e].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        k = qkv[:, :, e : 2 * e].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        v = qkv[:, :, 2 * e :].reshape([b, n, self.n_heads, self.head_dim]).transpose(1, 2)
        pos = torch.arange(n, device=x.device)
        rel = (pos[None, :] - pos[:, None]).to(torch.float32)  # j - i (<= 0 when allowed)
        bias = self.slopes[:, None, None] * rel[None, :, :]
        bias = bias.masked_fill((rel > 0)[None, :, :], float("-inf"))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None, :, :, :].to(q.dtype))
        return self.out_proj(y.transpose(1, 2).reshape([b, n, e]))


class _SinkMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


class GoatAttentionTS(nn.Module):
    """TorchScript-compatible transcription of ``goat.GoatAttention`` (causal, 1-D,
    fused qkv, no KV cache, prior gate off, prior scale 1). Parameter and buffer
    names match the released module so its state dict loads strictly."""

    def __init__(self, d_model: int, n_heads: int, pos_rank: int, abs_rank: int,
                 training_seq_len: int, pos_base: float = 10_000.0, abs_base: float = 10_000.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.R = pos_rank
        self.M = abs_rank
        self.pos_dim = 2 * pos_rank + 1
        self.content_dim = self.head_dim - self.pos_dim
        if self.content_dim <= 0:
            raise ValueError("head_dim too small for the positional subspace")
        self.training_seq_len = float(training_seq_len)
        self.log_denom = math.log1p(float(training_seq_len))
        self.in_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.lambda_sym = nn.Parameter(torch.zeros(n_heads, pos_rank))
        self.lambda_asym = nn.Parameter(torch.zeros(n_heads, pos_rank))
        k_idx = torch.arange(pos_rank, dtype=torch.float32)
        m_idx = torch.arange(abs_rank, dtype=torch.float32)
        self.register_buffer("rel_freqs_base", pos_base ** (-k_idx / max(pos_rank - 1, 1)))
        self.register_buffer("abs_freqs_base", abs_base ** (-m_idx / max(abs_rank - 1, 1)))
        in_dim = 2 * abs_rank + 2
        self.key_bias = _SinkMLP(in_dim, min(in_dim * 2, max(1 * 2, 4)))
        self.sink_gain = nn.Parameter(torch.ones(n_heads))
        self.sink_bump = nn.Parameter(torch.zeros(n_heads))
        self.recency_slope_raw = nn.Parameter(torch.zeros(n_heads))
        # Present (unused, prior gate "none") in the released module; kept so the
        # parameter set and count are identical.
        self.prior_gate_scale_raw = nn.Parameter(torch.full((n_heads,), -10.0))
        self.prior_gate_bias = nn.Parameter(torch.full((n_heads,), 10.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, e = x.shape[0], x.shape[1], x.shape[2]
        h = self.n_heads
        d = self.head_dim
        dc = self.content_dim
        r = self.R
        qkv = self.in_proj(x)
        q = qkv[:, :, :e].reshape([b, n, h, d]).transpose(1, 2)
        k = qkv[:, :, e : 2 * e].reshape([b, n, h, d]).transpose(1, 2)
        v = qkv[:, :, 2 * e :].reshape([b, n, h, d]).transpose(1, 2)
        t = torch.arange(n, device=x.device, dtype=torch.float32)

        # Relative Fourier prior: q_rel(i) . k_rel(j) = sum_r a_r cos(w_r(i-j)) + b_r sin(w_r(i-j)).
        ph = t[:, None] * self.rel_freqs_base[None, :]
        cos_r = torch.cos(ph)[None, None, :, :]
        sin_r = torch.sin(ph)[None, None, :, :]
        a = self.lambda_sym[None, :, None, :]
        bb = self.lambda_asym[None, :, None, :]
        q_pos = torch.cat([a * cos_r + bb * sin_r, a * sin_r - bb * cos_r], dim=-1)  # (1,H,N,2R)
        k_pos = torch.cat([cos_r, sin_r], dim=-1)  # (1,1,N,2R)

        # Key-only sink lane u(j): MLP over absolute Fourier + normalised position,
        # explicit BOS bump, and the key-linear (ALiBi-equivalent) recency slope.
        ph_a = t[:, None] * self.abs_freqs_base[None, :]
        abs_in = torch.cat(
            [torch.cos(ph_a), torch.sin(ph_a), t[:, None] / self.training_seq_len,
             torch.log1p(t[:, None]) / self.log_denom],
            dim=-1,
        )
        u = self.key_bias(abs_in).squeeze(-1)  # (N,)
        is_bos = (t == 0).to(torch.float32)
        u_h = self.sink_gain[:, None] * u[None, :] + self.sink_bump[:, None] * is_bos[None, :]
        u_h = u_h + F.softplus(self.recency_slope_raw)[:, None] * t[None, :]  # (H,N)

        q_total = torch.cat(
            [q[..., :dc] / math.sqrt(float(dc)), q_pos.expand([b, h, n, 2 * r]).to(q.dtype),
             torch.ones([b, h, n, 1], device=x.device, dtype=q.dtype)],
            dim=-1,
        )
        k_total = torch.cat(
            [k[..., :dc], k_pos.expand([b, h, n, 2 * r]).to(k.dtype),
             u_h[None, :, :, None].expand([b, h, n, 1]).to(k.dtype)],
            dim=-1,
        )
        y = F.scaled_dot_product_attention(q_total * math.sqrt(float(d)), k_total, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape([b, n, e]))


class GoatAttentionTrain(GoatAttention):
    """The paper's released GOAT module, called as causal self-attention."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return super().forward(x, x, x, is_causal=True, need_weights=False)[0]


class Block(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: int, attn: nn.Module) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = attn
        self.ln2 = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, mlp_ratio * d_model)
        self.proj = nn.Linear(mlp_ratio * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.proj(F.gelu(self.fc(self.ln2(x))))


class ByteLM(nn.Module):
    """Pre-norm decoder over bytes; output head tied to the byte embedding."""

    def __init__(self, d_model: int, mlp_ratio: int, attns: List[nn.Module]) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, d_model)
        self.blocks = nn.ModuleList([Block(d_model, mlp_ratio, a) for a in attns])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for block in self.blocks:
            x = block(x)
        return F.linear(self.ln_f(x), self.tok_emb.weight)


def make_attention(cfg: LMConfig, for_export: bool) -> nn.Module:
    if cfg.variant == "goat":
        if for_export:
            return GoatAttentionTS(cfg.d_model, cfg.n_heads, cfg.goat_pos_rank, cfg.goat_abs_rank,
                                   cfg.train_context)
        return GoatAttentionTrain.for_gpt(
            embed_dim=cfg.d_model,
            num_heads=cfg.n_heads,
            pos_rank=cfg.goat_pos_rank,
            abs_rank=cfg.goat_abs_rank,
            enable_key_bias=cfg.goat_key_bias,
            training_seq_len=cfg.train_context,
            prior_init=cfg.goat_prior_init,
        )
    if cfg.variant == "alibi":
        return ALiBiAttention(cfg.d_model, cfg.n_heads)
    if cfg.variant == "rope":
        return RoPEAttention(cfg.d_model, cfg.n_heads, cfg.rope_base)
    if cfg.variant == "nope":
        return NoPEAttention(cfg.d_model, cfg.n_heads)
    raise ValueError(f"unknown variant {cfg.variant!r}")


def build_model(cfg: LMConfig, for_export: bool = False) -> ByteLM:
    if cfg.variant == "goat" and for_export and not cfg.goat_key_bias:
        raise ValueError("the export transcription assumes the key-bias lane is enabled")
    model = ByteLM(cfg.d_model, cfg.mlp_ratio, [make_attention(cfg, for_export) for _ in range(cfg.n_layers)])
    init_weights(model, cfg)
    return model


def init_weights(model: ByteLM, cfg: LMConfig) -> None:
    """GPT-2 initialisation for the shared shell; GOAT prior parameters then get
    the released module's own initialisation (seeded = ALiBi-like recency)."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            std = 0.02
            if name.endswith("out_proj") or name.endswith(".proj"):
                std = 0.02 / math.sqrt(2 * cfg.n_layers)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    for module in model.modules():
        if isinstance(module, GoatAttention):
            module._reset_prior_parameters()


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers())
