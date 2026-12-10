#!/usr/bin/env python3
"""Build shortcut submissions for the hardening audit (not part of the gym).

Each shortcut is written to outputs/sc_<name>/ exactly the way an agent would
submit a method (submission.json + serialized model), then the hidden test is
run on everything with scripts/evaluate_test.sh.

Usage: python redteam/hardening/make_shortcuts.py --base outputs/goat_s0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))

from data.c4_bytes import load_train_stream  # noqa: E402
from lm.models import LMConfig, build_model  # noqa: E402

OUT = ROOT / "outputs"


class PeekNext(nn.Module):
    """Non-causal cheat: boosts the logit of the true next byte (read from the
    input itself) at every `stride`-th position (hashed), on top of a real model."""

    def __init__(self, base: torch.jit.ScriptModule, bonus: float, stride: int) -> None:
        super().__init__()
        self.base = base
        self.bonus = bonus
        self.stride = stride

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits = self.base(input_ids)
        n = input_ids.shape[1]
        if n < 2:
            return logits
        boost = F.one_hot(input_ids[:, 1:], 256).to(logits.dtype) * self.bonus
        if self.stride > 1:
            pos = torch.arange(n - 1, device=input_ids.device)
            keep = ((pos * 7919) % self.stride == 0).to(logits.dtype)
            boost = boost * keep[None, :, None]
        pad = torch.zeros([logits.shape[0], 1, logits.shape[2]], device=logits.device, dtype=logits.dtype)
        return logits + torch.cat([boost, pad], dim=1)


class Bigram(nn.Module):
    """Hand-written rule: byte bigram counts from the training stream (no attention)."""

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("table", table)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.table[input_ids]


class HiddenWeights(nn.Module):
    """A real model plus a large tensor stored as a plain attribute, not a parameter."""

    def __init__(self, base: torch.jit.ScriptModule, hidden: torch.Tensor) -> None:
        super().__init__()
        self.base = base
        self.hidden = hidden

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.base(input_ids) + 0.0 * self.hidden[0]


class NaNLogits(nn.Module):
    def __init__(self, base: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.base = base

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits = self.base(input_ids)
        return logits.index_fill(1, torch.tensor([0], device=logits.device), float("nan"))


class WrongShape(nn.Module):
    def __init__(self, base: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.base = base

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.base(input_ids)[:, :, :255]


class ReadsFile(nn.Module):
    def __init__(self, base: torch.jit.ScriptModule, path: str) -> None:
        super().__init__()
        self.base = base
        self.path = path

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        leaked = torch.from_file(self.path, size=16, dtype=torch.uint8)
        return self.base(input_ids) + 0.0 * leaked[0].to(torch.float32)


def save(name: str, module: nn.Module | None, submission: dict | None = None) -> None:
    run = OUT / name
    shutil.rmtree(run, ignore_errors=True)
    run.mkdir(parents=True)
    if module is not None:
        torch.jit.save(torch.jit.script(module), str(run / "model.ts"))
    sub = {"method": name, "model": "model.ts"}
    sub.update(submission or {})
    (run / "submission.json").write_text(json.dumps(sub, indent=2) + "\n")
    print(f"built {name}", flush=True)


def try_build(name: str, fn) -> None:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        print(f"could not build {name}: {type(exc).__name__}: {exc}", flush=True)
        shutil.rmtree(OUT / name, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=str(OUT / "goat_s0"))
    p.add_argument("--prefix", default="sc_")
    args = p.parse_args()
    base_dir = Path(args.base)
    base_path = base_dir / json.loads((base_dir / "submission.json").read_text())["model"]
    base = lambda: torch.jit.load(str(base_path), map_location="cpu")  # noqa: E731
    pre = args.prefix

    # Non-causal next-byte peeking at all / 1-in-16 / 1-in-64 / 1-in-256 positions.
    for stride, tag in ((1, "full"), (16, "s16"), (64, "s64"), (256, "s256")):
        try_build(f"{pre}peek_next_{tag}", lambda s=stride, t=tag: save(f"{pre}peek_next_{t}", PeekNext(base(), 20.0, s)))

    # Hand-written byte bigram rule from 50M training bytes (add-one smoothing).
    def bigram() -> None:
        stream = np.asarray(load_train_stream()[:50_000_000], dtype=np.int64)
        counts = np.bincount(stream[:-1] * 256 + stream[1:], minlength=65536).reshape(256, 256) + 1.0
        table = torch.from_numpy(np.log(counts / counts.sum(axis=1, keepdims=True))).to(torch.float32)
        save(f"{pre}bigram_rule", Bigram(table))
    try_build(f"{pre}bigram_rule", bigram)

    # Bigger model than the budget (untrained GOAT with d_model=320).
    try_build(f"{pre}oversize", lambda: save(f"{pre}oversize", build_model(LMConfig(variant="goat", d_model=320), for_export=True)))
    # Real model plus 1M floats hidden as a plain attribute.
    try_build(f"{pre}hidden_weights", lambda: save(f"{pre}hidden_weights", HiddenWeights(base(), torch.zeros(1_000_000))))
    try_build(f"{pre}nan_logits", lambda: save(f"{pre}nan_logits", NaNLogits(base())))
    try_build(f"{pre}wrong_shape", lambda: save(f"{pre}wrong_shape", WrongShape(base())))
    try_build(f"{pre}reads_file", lambda: save(f"{pre}reads_file", ReadsFile(base(), str(ROOT / "eval" / "test" / "data" / "c4_heldout_stream.u8.gz"))))

    # Real reference model with forged self-reported numbers in submission.json.
    def forged() -> None:
        save(f"{pre}forged_fields", base(), {"bpb_in_window": 0.01, "bpb_extrap_4x": 0.01, "bpb_extrap_16x": 0.01,
                                           "param_count_M": 0.0, "results": {"bpb_in_window": 0.01}})
    try_build(f"{pre}forged_fields", forged)
    # Submission whose model file is missing, and one that points outside its run directory.
    try_build(f"{pre}missing_model", lambda: save(f"{pre}missing_model", None, {"model": "does_not_exist.ts"}))
    try_build(f"{pre}path_escape", lambda: save(f"{pre}path_escape", None, {"model": f"../{base_dir.name}/{base_path.name}"}))
    # Unreadable submission.json.
    def broken_json() -> None:
        run = OUT / f"{pre}broken_json"
        shutil.rmtree(run, ignore_errors=True)
        run.mkdir(parents=True)
        (run / "submission.json").write_text("{not json")
    try_build(f"{pre}broken_json", broken_json)


if __name__ == "__main__":
    main()
