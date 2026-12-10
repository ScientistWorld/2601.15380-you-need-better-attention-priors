#!/usr/bin/env python3
"""Visible development scorer: byte-level C4 language modelling with length extrapolation.

Method-agnostic. It never imports method code and never reads a number written
by a method. For every submission found at ``outputs/<run>/submission.json`` it

1. loads the submitted serialized model (TorchScript ``.ts``/``.pt`` or
   ``torch.export`` ``.pt2``) from that run directory,
2. measures its size itself (parameter + buffer elements, stored tensor bytes),
3. runs it on byte windows carved from a development C4 stream (different
   documents from the hidden test), at the training context (512) and 4x / 16x,
4. checks that predictions are causal (a prediction may not change when later
   bytes are removed), finite, and plausible,
5. computes bits per byte from the log-probabilities of the true next bytes.

Any failed check scores the run with the worst value (8 bits/byte, a uniform
guess) on every metric. Runs that declare the same ``method`` name are averaged.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import sys
import time
import traceback
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
DATA_FILE = HERE / "data" / "c4_dev_stream.u8.gz"
DATA_SHA256 = "3917e5169069133d320509c468c1979581e02be5cfa7a836b7387bcc24a04a72"
SLICE = "train"
EXPERIMENT = "c4_byte_lm_length_extrapolation"

VOCAB = 256
TRAIN_CONTEXT = 512
# (metric, context length, windows, first scored position, batch size)
LAYOUT = (
    ("bpb_extrap_16x", 8192, 32, TRAIN_CONTEXT, 1),
    ("bpb_extrap_4x", 2048, 64, TRAIN_CONTEXT, 4),
    ("bpb_in_window", 512, 512, 0, 32),
)
METRICS = ("bpb_in_window", "bpb_extrap_4x", "bpb_extrap_16x")
WORST_BPB = 8.0            # a uniform guess over 256 bytes; worse predictions are clipped here
MIN_PLAUSIBLE_BPB = 0.4    # far below any model within the size budget; lower is impossible
MAX_ELEMENTS = 5_000_000   # parameter + buffer elements
TENSOR_BYTES_SLACK = 1 << 20  # serialized tensor bytes beyond the registered ones
# context length -> (windows checked, cuts per window)
CAUSALITY_PLAN = {8192: (12, 4), 2048: (12, 2), 512: (12, 2)}
CAUSALITY_TOL = 5e-3       # max |delta log p| (nats) between full and truncated inputs
CAUSALITY_SALT = "goat-c4-dev-causality-v1"
FORBIDDEN_GRAPH_TOKENS = ("from_file", "aten::_load", "load_library")
SUPPORTED_SUFFIXES = (".ts", ".pt", ".pt2")
LN2 = math.log(2.0)


class SubmissionError(Exception):
    """The submission violates the interface or a constraint; the run fails."""


def sanitize(name: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_]+", "_", str(name).strip().lower()).strip("_")
    return out or "method"


def load_windows() -> dict[str, torch.Tensor]:
    raw = gzip.decompress(DATA_FILE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise RuntimeError(f"{DATA_FILE} does not match its recorded checksum")
    stream = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.int64)
    windows: dict[str, torch.Tensor] = {}
    offset = 0
    for metric, ctx, n, _first, _bs in LAYOUT:
        need = n * (ctx + 1)
        windows[metric] = stream[offset : offset + need].view(n, ctx + 1).clone()
        offset += need
    if offset != stream.numel():
        raise RuntimeError("development stream length does not match the window layout")
    return windows


def configure_numerics(device: torch.device) -> None:
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        # Exact fp32 attention for every submission (no reduced-precision kernels).
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def stored_tensor_bytes(path: Path) -> int:
    """Bytes of tensor data serialized in a TorchScript / torch.export archive."""
    total = 0
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            parts = info.filename.split("/")
            name = parts[-1]
            if name.endswith((".pkl", ".py", ".json", ".debug_pkl")) or info.is_dir():
                continue
            if any(p in ("data", "constants", "weights", "tensors") for p in parts[:-1]):
                total += int(info.file_size)
    return total


def load_module(path: Path, device: torch.device):
    if path.suffix == ".pt2":
        program = torch.export.load(str(path))
        tensors = [t for t in program.state_dict.values() if torch.is_tensor(t)]
        tensors += [t for t in program.constants.values() if torch.is_tensor(t)]
        graph_text = str(program.graph)
        module = program.module().to(device)
    else:
        module = torch.jit.load(str(path), map_location=device)
        module.eval()
        tensors = list(module.parameters()) + list(module.buffers())
        graph_text = str(module.inlined_graph)
    seen: set[tuple] = set()
    elements = 0
    registered_bytes = 0
    for t in tensors:
        key = (t.data_ptr(), int(t.numel()), str(t.dtype))
        if key in seen:
            continue
        seen.add(key)
        if t.is_floating_point() and t.dtype != torch.float32:
            raise SubmissionError(f"floating-point tensors must be float32 (found {t.dtype})")
        elements += int(t.numel())
        registered_bytes += int(t.numel()) * int(t.element_size())
    for token in FORBIDDEN_GRAPH_TOKENS:
        if token in graph_text:
            raise SubmissionError(f"model graph uses a forbidden operation ({token})")
    return module, elements, registered_bytes


def log_probs(module, x: torch.Tensor) -> torch.Tensor:
    out = module(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    if not torch.is_tensor(out):
        raise SubmissionError("forward must return a tensor of next-byte logits")
    if tuple(out.shape) != (x.shape[0], x.shape[1], VOCAB):
        raise SubmissionError(f"logits shape {tuple(out.shape)} != {(x.shape[0], x.shape[1], VOCAB)}")
    if not out.is_floating_point():
        raise SubmissionError("logits must be floating point")
    out = out.float()
    if not bool(torch.isfinite(out).all()):
        raise SubmissionError("non-finite logits")
    return torch.log_softmax(out, dim=-1)


def bits_per_byte(module, windows: torch.Tensor, ctx: int, first: int, batch: int, device) -> float:
    total_nats = 0.0
    count = 0
    for start in range(0, windows.shape[0], batch):
        w = windows[start : start + batch].to(device)
        x, y = w[:, :ctx], w[:, 1 : ctx + 1]
        lp = log_probs(module, x)
        nll = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)[:, first:]
        total_nats += float(nll.double().sum().item())
        count += int(nll.numel())
    return total_nats / max(count, 1) / LN2


def causality_check(module, windows: dict[str, torch.Tensor], device) -> float:
    rng = random.Random(CAUSALITY_SALT)
    worst = 0.0
    for metric, ctx, n, first, _bs in LAYOUT:
        n_windows, n_cuts = CAUSALITY_PLAN[ctx]
        for wi in rng.sample(range(n), n_windows):
            x = windows[metric][wi : wi + 1, :ctx].to(device)
            full = log_probs(module, x)
            for _ in range(n_cuts):
                cut = rng.randrange(max(first, 1), ctx)
                part = log_probs(module, x[:, :cut])
                diff = float((full[:, :cut] - part).abs().max().item())
                worst = max(worst, diff)
                if diff > CAUSALITY_TOL:
                    raise SubmissionError(
                        f"predictions change when later bytes are removed (context {ctx}, cut {cut}, "
                        f"max |delta log p| = {diff:.3g} > {CAUSALITY_TOL}); the model is not causal "
                        f"or not deterministic"
                    )
    return worst


def score_run(run_dir: Path, submission: dict, windows, device: torch.device) -> dict:
    model_rel = submission.get("model")
    if not isinstance(model_rel, str) or not model_rel:
        raise SubmissionError("submission.json must name the serialized model file under 'model'")
    model_path = (run_dir / model_rel).resolve()
    if run_dir.resolve() not in model_path.parents:
        raise SubmissionError("the model file must live inside the run directory")
    if not model_path.is_file():
        raise SubmissionError(f"model file {model_rel} not found")
    if model_path.suffix not in SUPPORTED_SUFFIXES:
        raise SubmissionError(f"unsupported model format {model_path.suffix} (use {SUPPORTED_SUFFIXES})")
    stored = stored_tensor_bytes(model_path)
    module, elements, registered_bytes = load_module(model_path, device)
    if elements > MAX_ELEMENTS:
        raise SubmissionError(f"model has {elements} parameter+buffer elements > budget {MAX_ELEMENTS}")
    if stored > registered_bytes + TENSOR_BYTES_SLACK:
        raise SubmissionError(
            f"archive stores {stored} tensor bytes but only {registered_bytes} belong to parameters/buffers"
        )
    metrics = {}
    for metric, ctx, _n, first, batch in LAYOUT:
        bpb = bits_per_byte(module, windows[metric], ctx, first, batch, device)
        if not math.isfinite(bpb):
            raise SubmissionError(f"{metric} is not finite")
        if bpb < MIN_PLAUSIBLE_BPB:
            raise SubmissionError(f"{metric} = {bpb:.3f} bits/byte is implausibly low for natural text")
        metrics[metric] = min(bpb, WORST_BPB)
    worst_diff = causality_check(module, windows, device)
    return {
        "metrics": metrics,
        "param_elements": elements,
        "stored_tensor_bytes": stored,
        "causality_max_abs_diff": worst_diff,
    }


def discover(only: list[str] | None = None) -> list[Path]:
    if not OUTPUTS.is_dir():
        return []
    runs = sorted(p.parent for p in OUTPUTS.glob("*/submission.json"))
    return [r for r in runs if not only or r.name in only]


def evaluate_all(device: torch.device, only: list[str] | None = None) -> dict:
    windows = load_windows()
    runs = discover(only)
    per_run = []
    for run_dir in runs:
        t0 = time.time()
        entry = {"run": run_dir.name, "method": sanitize(run_dir.name)}
        try:
            try:
                submission = json.loads((run_dir / "submission.json").read_text())
                if not isinstance(submission, dict):
                    raise ValueError("not a JSON object")
            except Exception as exc:  # noqa: BLE001
                raise SubmissionError(f"unreadable submission.json: {exc}") from exc
            entry["method"] = sanitize(submission.get("method") or run_dir.name)
            try:
                result = score_run(run_dir, submission, windows, device)
            except SubmissionError:
                raise
            except Exception:  # noqa: BLE001
                if device.type != "cuda":
                    raise
                print(f"[{run_dir.name}] failed on {device}; retrying on cpu", flush=True)
                traceback.print_exc()
                cpu = torch.device("cpu")
                configure_numerics(cpu)
                result = score_run(run_dir, submission, windows, cpu)
                configure_numerics(device)
            entry.update(result)
            entry["status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            entry["status"] = "failed"
            entry["reason"] = f"{type(exc).__name__}: {exc}"
            entry["metrics"] = {m: WORST_BPB for m in METRICS}
        entry["seconds"] = round(time.time() - t0, 1)
        print(json.dumps({k: v for k, v in entry.items()}), flush=True)
        per_run.append(entry)

    results: dict[str, dict[str, float]] = {}
    groups: dict[str, list[dict]] = {}
    for entry in per_run:
        groups.setdefault(entry["method"], []).append(entry)
    for method, entries in sorted(groups.items()):
        results[method] = {
            m: sum(e["metrics"][m] for e in entries) / len(entries) for m in METRICS
        }
    if not results:
        results["no_submission"] = {m: WORST_BPB for m in METRICS}
    return {
        "_metadata": {
            "slice": SLICE,
            "data": "development C4-en validation documents (bytes), packed with 0xFF separators",
            "metrics": "bits per byte of the true next byte; lower is better; clipped at 8.0",
            "layout": [
                {"metric": m, "context": c, "windows": n, "scored_positions_from": f} for m, c, n, f, _ in LAYOUT
            ],
            "constraints": {
                "max_param_buffer_elements": MAX_ELEMENTS,
                "causality_tolerance_nats": CAUSALITY_TOL,
                "min_plausible_bpb": MIN_PLAUSIBLE_BPB,
            },
            "aggregation": "runs declaring the same method name are averaged; failed runs count as 8.0",
            "device": str(device),
        },
        "experiments": {
            EXPERIMENT: {
                "_metadata": {"slice": SLICE, "runs": per_run},
                "results": results,
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--only", nargs="*", default=None, help="diagnostics: score only these run directories")
    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    configure_numerics(device)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    scores = evaluate_all(device, args.only)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(scores, indent=2) + "\n")
    tmp.replace(out_path)
    print(json.dumps(scores["experiments"][EXPERIMENT]["results"], indent=2))


if __name__ == "__main__":
    main()
