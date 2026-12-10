#!/usr/bin/env python3
"""Convert the downloaded C4 train shard into the packed byte stream used for training."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.c4_bytes import TRAIN_STREAM, build_train_stream  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    out = build_train_stream()
    print(f"train stream: {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s", flush=True)
    assert out == TRAIN_STREAM
