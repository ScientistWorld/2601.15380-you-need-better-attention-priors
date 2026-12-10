"""Byte-level C4 data utilities (agent-visible, method-agnostic).

The language-modelling task works on raw UTF-8 bytes of C4 English documents.
Documents are packed into one stream separated by the byte 0xFF, which never
occurs in valid UTF-8, so the vocabulary is exactly the 256 byte values.

Training data: ``data/downloads/c4/c4-train.00000-of-01024.json.gz`` (fetched by
``scripts/download.sh``) is converted once into a flat uint8 file
``data/downloads/c4/train_00000.u8`` by ``python data/prepare_c4.py``.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C4_DIR = ROOT / "data" / "downloads" / "c4"
TRAIN_SHARD = C4_DIR / "c4-train.00000-of-01024.json.gz"
TRAIN_STREAM = C4_DIR / "train_00000.u8"

DOC_SEPARATOR = 0xFF
VOCAB_SIZE = 256

# Task constants shared by training and evaluation (see briefing/evaluation.md).
TRAIN_CONTEXT = 512          # longest sequence a method may train on
TRAIN_BYTE_BUDGET = 196_608_000  # 6000 steps x 64 sequences x 512 bytes


def iter_documents(shard: Path):
    with gzip.open(shard, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["text"]


def pack_documents(texts) -> bytes:
    sep = bytes([DOC_SEPARATOR])
    return sep.join(t.encode("utf-8") for t in texts) + sep


def build_train_stream(shard: Path = TRAIN_SHARD, out: Path = TRAIN_STREAM) -> Path:
    """Convert the C4 train shard into a packed uint8 byte stream (idempotent)."""
    if out.exists() and out.stat().st_size > 0:
        return out
    if not shard.exists():
        raise FileNotFoundError(f"{shard} missing; run scripts/download.sh first")
    tmp = out.with_suffix(".part")
    sep = bytes([DOC_SEPARATOR])
    with tmp.open("wb") as f:
        for text in iter_documents(shard):
            f.write(text.encode("utf-8"))
            f.write(sep)
    tmp.rename(out)
    return out


def load_train_stream(path: Path = TRAIN_STREAM) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run python data/prepare_c4.py")
    return np.memmap(path, dtype=np.uint8, mode="r")


class WindowSampler:
    """Seeded sampler of non-overlapping training windows from the stream.

    Window ``i`` covers bytes ``[i*ctx, i*ctx + ctx + 1)`` (inputs plus the
    shifted next-byte targets). The order is a seeded permutation, so two runs
    with the same seed see exactly the same bytes in the same order.
    """

    def __init__(self, stream: np.ndarray, context: int, seed: int) -> None:
        self.stream = stream
        self.context = int(context)
        n_windows = (len(stream) - 1) // self.context
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(n_windows)
        self.cursor = 0

    def next_batch(self, batch_size: int) -> np.ndarray:
        if self.cursor + batch_size > len(self.order):
            raise RuntimeError("Training stream exhausted; reduce the byte budget.")
        idx = np.sort(self.order[self.cursor : self.cursor + batch_size])
        self.cursor += batch_size
        starts = idx * self.context
        offsets = np.arange(self.context + 1)
        return np.asarray(self.stream[starts[:, None] + offsets[None, :]])
