"""Synthetic copy-mixture data used by the GOAT reproduction.

The sequence process mirrors the paper's Figure 1 task: each token after the
first is drawn from a mixture of copying the first token, copying the previous
token, or independent noise.  The generator is method-agnostic and can be used
by any future method in this benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CopyMixtureConfig:
    seq_len: int = 64
    vocab_size: int = 32
    p_global: float = 0.45
    p_local: float = 0.45
    p_noise: float = 0.10

    def __post_init__(self) -> None:
        total = self.p_global + self.p_local + self.p_noise
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Mixture probabilities must sum to 1, got {total}.")
        if self.seq_len < 3:
            raise ValueError("seq_len must be at least 3.")


def generate_copy_mixture_batch(
    batch_size: int,
    cfg: CopyMixtureConfig,
    *,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return integer sequences of shape ``(batch_size, seq_len)``."""

    probs = torch.tensor(
        [cfg.p_global, cfg.p_local, cfg.p_noise],
        device=device,
        dtype=torch.float32,
    )
    seq = torch.empty(batch_size, cfg.seq_len, device=device, dtype=torch.long)
    seq[:, 0] = torch.randint(
        cfg.vocab_size,
        (batch_size,),
        device=device,
        generator=generator,
    )

    for t in range(1, cfg.seq_len):
        mode = torch.multinomial(probs, batch_size, replacement=True, generator=generator)
        noise = torch.randint(
            cfg.vocab_size,
            (batch_size,),
            device=device,
            generator=generator,
        )
        seq[:, t] = torch.where(
            mode == 0,
            seq[:, 0],
            torch.where(mode == 1, seq[:, t - 1], noise),
        )
    return seq


def inputs_and_targets(seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal next-token inputs and labels."""

    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()
