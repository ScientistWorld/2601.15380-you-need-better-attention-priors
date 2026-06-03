"""Passkey retrieval data for long-context extrapolation experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PasskeyConfig:
    seq_len: int = 64
    vocab_size: int = 32
    key_len: int = 4
    digit_base: int = 20
    num_digits: int = 10
    passkey_token: int = 16
    query_token: int = 17
    filler_low: int = 0
    filler_high: int = 16
    min_prefix: int = 2


def generate_passkey_batch(
    batch_size: int,
    cfg: PasskeyConfig,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
    fixed_depth: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate sequences and answer-token masks.

    Each sequence contains a marker followed by a random digit span. A query
    marker at the end asks the model to reproduce that span. The mask marks the
    next-token positions corresponding to the answer digits.
    """

    min_len = cfg.min_prefix + 1 + cfg.key_len + 1 + cfg.key_len
    if cfg.seq_len < min_len:
        raise ValueError(f"seq_len={cfg.seq_len} too small for key_len={cfg.key_len}.")
    if cfg.digit_base + cfg.num_digits > cfg.vocab_size:
        raise ValueError("Digit token range exceeds vocabulary.")

    seq = torch.randint(
        cfg.filler_low,
        cfg.filler_high,
        (batch_size, cfg.seq_len),
        device=device,
        generator=generator,
    )
    digits = torch.randint(
        0,
        cfg.num_digits,
        (batch_size, cfg.key_len),
        device=device,
        generator=generator,
    ) + cfg.digit_base

    query_pos = cfg.seq_len - cfg.key_len - 1
    max_start = query_pos - cfg.key_len - 1
    if fixed_depth is None:
        starts = torch.randint(
            cfg.min_prefix,
            max_start + 1,
            (batch_size,),
            device=device,
            generator=generator,
        )
    else:
        depth = min(max(float(fixed_depth), 0.0), 1.0)
        start = cfg.min_prefix + round(depth * (max_start - cfg.min_prefix))
        starts = torch.full((batch_size,), int(start), device=device)

    for row in range(batch_size):
        pos = int(starts[row].item())
        seq[row, pos] = cfg.passkey_token
        seq[row, pos + 1 : pos + 1 + cfg.key_len] = digits[row]

    seq[:, query_pos] = cfg.query_token
    seq[:, query_pos + 1 : query_pos + 1 + cfg.key_len] = digits

    answer_mask = torch.zeros((batch_size, cfg.seq_len - 1), dtype=torch.bool, device=device)
    answer_mask[:, query_pos : query_pos + cfg.key_len] = True
    return seq, answer_mask


def inputs_targets_mask(seq: torch.Tensor, answer_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return seq[:, :-1], seq[:, 1:], answer_mask
