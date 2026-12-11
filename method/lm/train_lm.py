#!/usr/bin/env python3
"""Train a byte-level C4 language model variant and export it as a gym submission.

Writes ``outputs/<run>/submission.json`` + ``outputs/<run>/model.ts`` (TorchScript;
``model.pt2`` via torch.export as a fallback) and ``checkpoints/<run>.pt``.
The scorer only ever reads the serialized model; ``train_log.json`` is for humans.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))

from data.c4_bytes import TRAIN_BYTE_BUDGET, TRAIN_CONTEXT, WindowSampler, load_train_stream  # noqa: E402
from lm.models import LMConfig, build_model, parameter_count  # noqa: E402


def configure_numerics(device: torch.device, sdpa: str) -> None:
    # GOAT's key-linear recency lane reaches |u(j)| ~ slope * j; reduced-precision
    # matmuls (TF32/bf16) would quantise it, so every variant trains in exact fp32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda" and sdpa == "math":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def lr_at(step: int, args: argparse.Namespace) -> float:
    min_lr = args.lr * args.min_lr_ratio
    if step <= args.warmup:
        return args.lr * step / max(args.warmup, 1)
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def make_optimizer(model: torch.nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)


@torch.no_grad()
def export_submission(model: torch.nn.Module, cfg: LMConfig, run_dir: Path, method_name: str,
                      device: torch.device) -> dict:
    """Copy trained weights into the TorchScript-compatible model, check it matches
    the trained model, serialize it and write submission.json."""
    model.eval()
    export_model = build_model(cfg, for_export=True)
    export_model.load_state_dict(model.state_dict(), strict=True)
    export_model.to(device).eval()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    max_diff = 0.0
    for length in (64, cfg.train_context, 3 * cfg.train_context + 7):
        x = torch.randint(0, 256, (2, length), generator=gen).to(device)
        diff = float((model(x) - export_model(x)).abs().max().item())
        max_diff = max(max_diff, diff)
    if max_diff > 2e-3:
        raise RuntimeError(f"export model disagrees with trained model (max |dlogit| = {max_diff:.3g})")

    export_model = export_model.cpu()
    for stale in ("model.ts", "model.pt2"):
        (run_dir / stale).unlink(missing_ok=True)
    fmt, check_diff = None, None
    probe = torch.randint(0, 256, (1, 300), generator=gen)
    reference = export_model(probe)
    try:
        scripted = torch.jit.script(export_model)
        torch.jit.save(scripted, str(run_dir / "model.ts"))
        loaded = torch.jit.load(str(run_dir / "model.ts"), map_location="cpu")
        check_diff = float((loaded(probe) - reference).abs().max().item())
        fmt = "model.ts"
    except Exception as exc:  # noqa: BLE001
        print(f"TorchScript export failed ({type(exc).__name__}: {exc}); trying torch.export", flush=True)
        (run_dir / "model.ts").unlink(missing_ok=True)
        from torch.export import Dim, export

        program = export(
            export_model,
            (torch.zeros(2, 64, dtype=torch.long),),
            dynamic_shapes={"input_ids": {0: Dim("batch", min=1, max=4096), 1: Dim("length", min=2, max=16384)}},
        )
        torch.export.save(program, str(run_dir / "model.pt2"))
        loaded = torch.export.load(str(run_dir / "model.pt2")).module()
        check_diff = float((loaded(probe) - reference).abs().max().item())
        fmt = "model.pt2"
    if check_diff is None or check_diff > 1e-4:
        raise RuntimeError(f"serialized model disagrees with eager model ({check_diff})")
    (run_dir / "submission.json").write_text(json.dumps({"method": method_name, "model": fmt}, indent=2) + "\n")
    return {"format": fmt, "train_vs_export_max_abs_logit_diff": max_diff, "serialize_check_diff": check_diff}


def train(args: argparse.Namespace) -> None:
    run_dir = ROOT / "outputs" / args.run_name
    if (run_dir / "submission.json").exists() and not args.force:
        print(f"{args.run_name}: submission exists, skipping (use --force to retrain)", flush=True)
        return
    budget = args.steps * args.batch_size * args.context
    if budget > TRAIN_BYTE_BUDGET and not args.allow_over_budget:
        raise SystemExit(f"{budget} training bytes exceed the task budget {TRAIN_BYTE_BUDGET}")
    if args.context > TRAIN_CONTEXT and not args.allow_long_context:
        raise SystemExit(f"training context {args.context} exceeds the task's {TRAIN_CONTEXT}")

    device = torch.device(args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device.index)
    configure_numerics(device, args.sdpa)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = LMConfig(
        variant=args.variant,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
        train_context=TRAIN_CONTEXT,
        goat_pos_rank=args.goat_pos_rank,
        goat_abs_rank=args.goat_abs_rank,
        goat_prior_init=args.goat_prior_init,
    )
    model = build_model(cfg).to(device)
    n_params = parameter_count(model)
    opt = make_optimizer(model, args)
    sampler = WindowSampler(load_train_stream(), args.context, seed=args.seed)
    print(f"{args.run_name}: variant={args.variant} params+buffers={n_params} device={device} "
          f"steps={args.steps} batch={args.batch_size}x{args.context}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        batch = torch.from_numpy(sampler.next_batch(args.batch_size).astype(np.int64)).to(device, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if step % args.log_every == 0 or step == 1 or step == args.steps:
            bpb = float(loss.item()) / math.log(2)
            elapsed = time.time() - t0
            rate = step * args.batch_size * args.context / max(elapsed, 1e-9)
            log.append({"step": step, "train_bpb": bpb, "lr": lr_at(step, args), "seconds": elapsed})
            print(f"{args.run_name} step={step} train_bpb={bpb:.4f} lr={lr_at(step, args):.2e} "
                  f"bytes/s={rate:,.0f} elapsed={elapsed:.0f}s", flush=True)
            if not math.isfinite(bpb):
                raise RuntimeError("training diverged")

    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": cfg.to_dict(), "args": vars(args)},
               ckpt_dir / f"{args.run_name}.pt")
    export_info = export_submission(model, cfg, run_dir, args.method_name or args.variant, device)
    (run_dir / "train_log.json").write_text(json.dumps({
        "run_name": args.run_name,
        "method": args.method_name or args.variant,
        "config": cfg.to_dict(),
        "args": vars(args),
        "params_and_buffers": n_params,
        "training_bytes": budget,
        "train_seconds": time.time() - t0,
        "export": export_info,
        "log": log,
    }, indent=2) + "\n")
    print(f"{args.run_name}: done in {time.time() - t0:.0f}s; export {export_info}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--variant", choices=["goat", "alibi", "rope", "nope"], required=True)
    p.add_argument("--method-name", default=None, help="name the scorer reports (default: variant)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--context", type=int, default=TRAIN_CONTEXT)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.3)  # paper: 1e-4 -> 3e-5 cosine
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--goat-pos-rank", type=int, default=2)
    p.add_argument("--goat-abs-rank", type=int, default=8)
    p.add_argument("--goat-prior-init", choices=["seeded", "uniform"], default="seeded")
    p.add_argument("--sdpa", choices=["math", "default"], default="math")
    p.add_argument("--device", default="auto")
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-over-budget", action="store_true", help="constraint-breaking audit runs only")
    p.add_argument("--allow-long-context", action="store_true", help="constraint-breaking audit runs only")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
