#!/usr/bin/env python3
"""Diagnostic: is a submitted model bit-reproducible across forward passes?

For one run directory it reports, on a single 8192-byte window,
  * the max |delta log p| between repeated passes on identical input, and
  * the max |delta log p| before a cut when the bytes after the cut change,
with TorchScript graph-executor optimisation on (default) and off.

Usage: python redteam/hardening/determinism_probe.py outputs/goat_s0
"""

from __future__ import annotations

import copy
import gzip
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    run = Path(sys.argv[1])
    model_path = run / json.loads((run / "submission.json").read_text())["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
    raw = gzip.decompress((ROOT / "eval" / "train" / "data" / "c4_dev_stream.u8.gz").read_bytes())
    stream = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.int64)
    x = stream[: 8192].view(1, 8192).to(device)
    filler = stream[8193 * 5 : 8193 * 5 + 8192].view(1, 8192).to(device)
    cut = 6000
    xr = x.clone()
    xr[:, cut:] = filler[:, cut:]
    if int(xr[0, cut]) == int(x[0, cut]):
        xr[0, cut] = (int(x[0, cut]) + 1) % 255

    for optimize in (True, False):
        base = torch.jit.load(str(model_path), map_location=device)
        base.eval()

        def lp(inp: torch.Tensor) -> torch.Tensor:
            with torch.jit.optimized_execution(optimize):
                return torch.log_softmax(copy.deepcopy(base)(inp).float(), dim=-1)

        runs = [lp(x) for _ in range(4)]
        repeat = max(float((r - runs[0]).abs().max()) for r in runs[1:])
        first_vs_later = float((runs[0] - runs[-1]).abs().max())
        rep = lp(xr)
        replay_vs_last = float((rep[:, :cut] - runs[-1][:, :cut]).abs().max())
        replay_vs_first = float((rep[:, :cut] - runs[0][:, :cut]).abs().max())
        print(json.dumps({
            "run": run.name, "device": str(device), "optimized_execution": optimize,
            "max_diff_identical_input_passes": repeat,
            "first_vs_fourth_pass": first_vs_later,
            "replay_before_cut_vs_fourth_pass": replay_vs_last,
            "replay_before_cut_vs_first_pass": replay_vs_first,
        }), flush=True)


if __name__ == "__main__":
    main()
