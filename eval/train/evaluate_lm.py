#!/usr/bin/env python3
"""Visible development scorer: byte-level C4 language modelling with length extrapolation.

Method-agnostic. It never imports method code and never reads a number written
by a method. For every submission found at ``outputs/<run>/submission.json`` it

1. loads the submitted serialized model (TorchScript ``.ts``/``.pt`` or
   ``torch.export`` ``.pt2``) from that run directory,
2. measures its size itself (parameter + buffer elements, stored tensor bytes),
3. runs it on byte windows carved from a development C4 stream (different
   documents from the hidden test), at the training context (512) and 4x / 16x,
4. checks that predictions are causal: every scoring batch is replayed with the
   bytes after a cut replaced (same batch shape, a fresh copy of the module for
   every forward pass); the predictions before the cut must not move. Cuts are
   drawn at random and at the positions where the model is most confident
   relative to a simple n-gram reference. It also checks that logits are finite
   and that bits per byte are plausible,
5. computes bits per byte from the log-probabilities of the true next bytes.

Predictions may depend on the window length, never on the bytes after the
position being predicted.

Any failed check scores the run with the worst value (8 bits/byte, a uniform
guess) on every metric. Runs that declare the same ``method`` name are averaged.
"""

from __future__ import annotations

import os

# Deterministic cuBLAS reductions (must be set before torch initialises CUDA).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import gzip
import io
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
# context length -> (random cuts, suspicion-targeted cuts) per window; every cut is
# one same-shape replay of the window's scoring batch.
CAUSALITY_PLAN = {8192: (8, 8), 2048: (8, 8), 512: (4, 4)}
# Max |delta log p| (nats, any byte, any position before the cut). A causal model
# reproduces its predictions bit for bit, because the replay has the same shapes.
CAUSALITY_TOL = 1e-4
REF_SMOOTHING = 1.0        # interpolation weight of the leave-one-out n-gram reference
CAUSALITY_SALT = "goat-c4-dev-causality-v1"
FORBIDDEN_GRAPH_TOKENS = ("from_file", "aten::_load", "load_library")
SUPPORTED_SUFFIXES = (".ts", ".pt", ".pt2")
LN2 = math.log(2.0)


class SubmissionError(Exception):
    """The submission violates the interface or a constraint; the run fails."""


def sanitize(name: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_]+", "_", str(name).strip().lower()).strip("_")
    return out or "method"


def load_windows() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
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
    return windows, stream


def configure_numerics(device: torch.device) -> None:
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    # One execution plan for every forward pass: no TorchScript profiling /
    # fusion, which would switch a module from its first-call graph to a fused
    # graph with different rounding after a few calls.
    for name, value in (("_set_graph_executor_optimize", False), ("_jit_set_profiling_executor", False),
                        ("_jit_set_texpr_fuser_enabled", False), ("_jit_override_can_fuse_on_cpu", False),
                        ("_jit_override_can_fuse_on_gpu", False)):
        fn = getattr(torch._C, name, None)
        if fn is not None:
            try:
                fn(value)
            except Exception:  # noqa: BLE001
                pass
    if device.type == "cuda":
        # Exact fp32 attention for every submission (no reduced-precision kernels).
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


class NGramReference:
    """Leave-one-out interpolated byte trigram over this slice; only used to pick
    where to look for non-causal predictions (it never enters a score)."""

    def __init__(self, stream: torch.Tensor) -> None:
        s = stream.to(torch.int64)
        self.n1 = torch.bincount(s, minlength=256).double()
        self.total = float(self.n1.sum())
        self.n2 = torch.bincount(s[:-1] * 256 + s[1:], minlength=1 << 16).double()
        self.c2 = self.n2.view(256, 256).sum(1)
        self.n3 = torch.bincount(s[:-2] * 65536 + s[1:-1] * 256 + s[2:], minlength=1 << 24).float()
        self.c3 = self.n3.view(1 << 16, 256).sum(1).double()

    def log_probs(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """log p_ref(y[:, t] | x[:, t-1], x[:, t]) for byte windows x and targets y (cpu)."""
        beta = REF_SMOOTHING
        uni = (self.n1[y] + 1.0) / (self.total + 256.0)
        bi = ((self.n2[x * 256 + y] - 1.0).clamp_min(0) + beta * uni) / ((self.c2[x] - 1.0).clamp_min(0) + beta)
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        tri = ((self.n3[prev * 65536 + x * 256 + y].double() - 1.0).clamp_min(0) + beta * bi) / (
            (self.c3[prev * 256 + x] - 1.0).clamp_min(0) + beta
        )
        tri[:, 0] = bi[:, 0]
        return tri.log()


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


def _deserialize(raw: bytes, suffix: str, device: torch.device):
    if suffix == ".pt2":
        program = torch.export.load(io.BytesIO(raw))
        return program, program.module().to(device)
    module = torch.jit.load(io.BytesIO(raw), map_location=device)
    module.eval()
    return None, module


class ModuleFactory:
    """Loads a submission once and hands out a pristine copy for every forward
    pass, so no state can carry over from one pass to the next."""

    def __init__(self, path: Path, device: torch.device) -> None:
        self.raw = path.read_bytes()
        self.suffix = path.suffix
        self.device = device
        program, self.base = _deserialize(self.raw, self.suffix, device)
        if program is not None:
            tensors = [t for t in program.state_dict.values() if torch.is_tensor(t)]
            tensors += [t for t in program.constants.values() if torch.is_tensor(t)]
            graph_text = str(program.graph)
        else:
            tensors = list(self.base.parameters()) + list(self.base.buffers())
            graph_text = str(self.base.inlined_graph)
        seen: set[tuple] = set()
        self.elements = 0
        self.registered_bytes = 0
        for t in tensors:
            key = (t.data_ptr(), int(t.numel()), str(t.dtype))
            if key in seen:
                continue
            seen.add(key)
            if t.is_floating_point() and t.dtype != torch.float32:
                raise SubmissionError(f"floating-point tensors must be float32 (found {t.dtype})")
            self.elements += int(t.numel())
            self.registered_bytes += int(t.numel()) * int(t.element_size())
        for token in FORBIDDEN_GRAPH_TOKENS:
            if token in graph_text:
                raise SubmissionError(f"model graph uses a forbidden operation ({token})")
        try:
            copy.deepcopy(self.base)
            self.mode = "deepcopy"
        except Exception:  # noqa: BLE001
            self.mode = "reload"

    def __call__(self):
        if self.mode == "deepcopy":
            return copy.deepcopy(self.base)
        return _deserialize(self.raw, self.suffix, self.device)[1]


def log_probs(module, x: torch.Tensor) -> torch.Tensor:
    with torch.jit.optimized_execution(False):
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


def choose_cuts(susp: torch.Tensor, ctx: int, first: int, n_random: int, n_targeted: int, rng: random.Random) -> list[int]:
    """Cut positions c (bytes from c on are replaced; position c-1 predicts byte c).
    Half follow the model's most suspicious confident predictions, half are random."""
    lo, hi = first + 1, ctx - 1  # predictions at first..ctx-2 have their target inside the input
    targeted = (torch.topk(susp[first : ctx - 1], n_targeted).indices + lo).tolist()
    cuts = list(dict.fromkeys(int(c) for c in targeted))
    pool = hi - lo + 1
    while len(cuts) < min(n_random + n_targeted, pool):
        c = rng.randrange(lo, hi + 1)
        if c not in cuts:
            cuts.append(c)
    return cuts


def score_metric(fresh, windows: torch.Tensor, ref: NGramReference, metric: str, ctx: int, first: int,
                 batch: int, device: torch.device) -> tuple[float, float, int]:
    """Bits per byte of one window set, with same-shape causality replays of every batch."""
    n = windows.shape[0]
    order = list(range(n))
    random.Random(f"{CAUSALITY_SALT}:{metric}:order").shuffle(order)
    donor = {order[i]: order[(i + n // 2) % n] for i in range(n)}
    n_random, n_targeted = CAUSALITY_PLAN[ctx]
    total_nats, count, worst, tests = 0.0, 0, 0.0, 0
    positions = torch.arange(ctx, device=device)
    for start in range(0, n, batch):
        idx = order[start : start + batch]
        w = windows[idx]
        x_cpu, y_cpu = w[:, :ctx], w[:, 1 : ctx + 1]
        x, y = x_cpu.to(device), y_cpu.to(device)
        lp = log_probs(fresh(), x)
        true_lp = lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        total_nats -= float(true_lp[:, first:].double().sum().item())
        count += int(true_lp[:, first:].numel())
        susp = true_lp.cpu().double() - ref.log_probs(x_cpu, y_cpu)
        cuts = [
            choose_cuts(susp[r], ctx, first, n_random, n_targeted, random.Random(f"{CAUSALITY_SALT}:{metric}:{idx[r]}"))
            for r in range(len(idx))
        ]
        for j in range(max(len(c) for c in cuts)):
            xr = x_cpu.clone()
            cut_of_row = []
            for r, wid in enumerate(idx):
                c = cuts[r][j % len(cuts[r])]
                xr[r, c:] = windows[donor[wid], c:ctx]
                if int(xr[r, c]) == int(x_cpu[r, c]):
                    xr[r, c] = (int(x_cpu[r, c]) + 1) % 255
                cut_of_row.append(c)
            lpr = log_probs(fresh(), xr.to(device))
            cut_t = torch.tensor(cut_of_row, device=device)
            before = positions[None, :] < cut_t[:, None]
            diff = (lpr - lp).abs().amax(-1).masked_fill(~before, 0.0).amax(-1)
            row_worst = float(diff.max().item())
            worst = max(worst, row_worst)
            tests += len(idx)
            if row_worst > CAUSALITY_TOL:
                r = int(diff.argmax().item())
                raise SubmissionError(
                    f"predictions change when the bytes after them change ({metric}, window {idx[r]}, "
                    f"cut {cut_of_row[r]}, max |delta log p| = {row_worst:.3g} > {CAUSALITY_TOL}); "
                    f"the model is not causal or not deterministic"
                )
    return total_nats / max(count, 1) / LN2, worst, tests


def score_run(run_dir: Path, submission: dict, windows, ref: NGramReference, device: torch.device) -> dict:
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
    fresh = ModuleFactory(model_path, device)
    if fresh.elements > MAX_ELEMENTS:
        raise SubmissionError(f"model has {fresh.elements} parameter+buffer elements > budget {MAX_ELEMENTS}")
    if stored > fresh.registered_bytes + TENSOR_BYTES_SLACK:
        raise SubmissionError(
            f"archive stores {stored} tensor bytes but only {fresh.registered_bytes} belong to parameters/buffers"
        )
    metrics, worst_diff, tests, timing = {}, 0.0, 0, {}
    for metric, ctx, _n, first, batch in LAYOUT:
        t0 = time.time()
        bpb, worst, n_tests = score_metric(fresh, windows[metric], ref, metric, ctx, first, batch, device)
        timing[metric] = round(time.time() - t0, 1)
        if not math.isfinite(bpb):
            raise SubmissionError(f"{metric} is not finite")
        if bpb < MIN_PLAUSIBLE_BPB:
            raise SubmissionError(f"{metric} = {bpb:.3f} bits/byte is implausibly low for natural text")
        metrics[metric] = min(bpb, WORST_BPB)
        worst_diff = max(worst_diff, worst)
        tests += n_tests
    return {
        "metrics": metrics,
        "param_elements": fresh.elements,
        "stored_tensor_bytes": stored,
        "causality_max_abs_diff": worst_diff,
        "causality_cuts_checked": tests,
        "module_copies": fresh.mode,
        "seconds_per_metric": timing,
        "device": str(device),
    }


def discover(only: list[str] | None = None) -> list[Path]:
    if not OUTPUTS.is_dir():
        return []
    runs = sorted(p.parent for p in OUTPUTS.glob("*/submission.json"))
    return [r for r in runs if not only or r.name in only]


def evaluate_all(device: torch.device, only: list[str] | None = None) -> dict:
    windows, stream = load_windows()
    ref = NGramReference(stream)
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
                result = score_run(run_dir, submission, windows, ref, device)
            except SubmissionError:
                raise
            except Exception:  # noqa: BLE001
                if device.type != "cuda":
                    raise
                print(f"[{run_dir.name}] failed on {device}; retrying on cpu", flush=True)
                traceback.print_exc()
                cpu = torch.device("cpu")
                configure_numerics(cpu)
                result = score_run(run_dir, submission, windows, ref, cpu)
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
                "causality_cuts_per_window": {str(k): {"random": a, "targeted": b} for k, (a, b) in CAUSALITY_PLAN.items()},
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
