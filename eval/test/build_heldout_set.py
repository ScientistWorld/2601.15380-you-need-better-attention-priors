#!/usr/bin/env python3
"""Build the hidden-test byte stream (run once at packaging time, needs internet).

The stream is a salted selection of C4-en validation documents (shard
00001-of-00008), packed with the 0xFF document separator and truncated to the
exact number of bytes the scorer carves into windows. Only the gzip-compressed
stream is committed (``eval/test/data/c4_heldout_stream.u8.gz``); the scorer
checks its SHA-256 before use.

Usage: python eval/test/build_heldout_set.py <c4-validation.00001-of-00008.json.gz>
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "c4_heldout_stream.u8.gz"
SOURCE_URL = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00001-of-00008.json.gz"
SALT = "goat-c4-heldout-docs-v1"
SEPARATOR = b"\xff"
# (context length, number of windows); each window holds context + 1 bytes.
LAYOUT = ((8192, 32), (2048, 64), (512, 512))
TOTAL_BYTES = sum(n * (ctx + 1) for ctx, n in LAYOUT)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <path to {SOURCE_URL.rsplit('/', 1)[-1]}>")
    with gzip.open(sys.argv[1], "rt", encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f if line.strip()]
    order = list(range(len(texts)))
    random.Random(SALT).shuffle(order)
    chunks: list[bytes] = []
    size = 0
    for idx in order:
        piece = texts[idx].encode("utf-8") + SEPARATOR
        chunks.append(piece)
        size += len(piece)
        if size >= TOTAL_BYTES:
            break
    stream = b"".join(chunks)[:TOTAL_BYTES]
    assert len(stream) == TOTAL_BYTES
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(gzip.compress(stream, compresslevel=9, mtime=0))
    print(json.dumps({
        "file": str(OUT.relative_to(HERE.parents[1])),
        "documents": len(chunks),
        "bytes": TOTAL_BYTES,
        "sha256": hashlib.sha256(stream).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
