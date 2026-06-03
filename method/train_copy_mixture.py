#!/usr/bin/env python3
"""Train/evaluate GOAT or standard attention on the copy-mixture task."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from data.copy_mixture import CopyMixtureConfig, generate_copy_mixture_batch, inputs_and_targets
from method.copy_mixture_model import CopyMixtureLM, ModelConfig, parameter_count


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_predictions(
    model: CopyMixtureLM,
    data_cfg: CopyMixtureConfig,
    *,
    batches: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[float, float, list[dict[str, int]]]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    rows: list[dict[str, int]] = []
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    with torch.no_grad():
        for batch_idx in range(batches):
            seq = generate_copy_mixture_batch(batch_size, data_cfg, device=device, generator=gen)
            x, y = inputs_and_targets(seq)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, data_cfg.vocab_size), y.reshape(-1), reduction="sum")
            pred = logits.argmax(dim=-1)
            total_loss += float(loss.item())
            total_tokens += int(y.numel())
            correct += int((pred == y).sum().item())
            if batch_idx == 0:
                flat_pred = pred[: min(8, batch_size)].detach().cpu()
                flat_y = y[: min(8, batch_size)].detach().cpu()
                for b in range(flat_pred.shape[0]):
                    for t in range(flat_pred.shape[1]):
                        rows.append(
                            {
                                "sample": b,
                                "position": t + 1,
                                "prediction": int(flat_pred[b, t]),
                                "label": int(flat_y[b, t]),
                            }
                        )

    return correct / max(total_tokens, 1), math.exp(total_loss / max(total_tokens, 1)), rows


def goat_prior_metrics(model: CopyMixtureLM, seq_len: int, device: torch.device) -> dict[str, float]:
    goat = model.first_goat_attention()
    if goat is None:
        uniform_masses = []
        for i in range(1, seq_len - 1):
            causal_keys = i + 1
            targets = {0, i}
            uniform_masses.append(len(targets) / causal_keys)
        return {
            "prior_target_mass": float(sum(uniform_masses) / len(uniform_masses)),
            "prior_sink_mass": float(sum(1.0 / (i + 1) for i in range(1, seq_len - 1)) / (seq_len - 2)),
            "prior_previous_mass": float(sum(1.0 / (i + 1) for i in range(1, seq_len - 1)) / (seq_len - 2)),
            "dense_bias_elements": 0.0,
        }

    goat.eval()
    with torch.no_grad():
        log_prior = goat.compute_log_prior(
            L=seq_len - 1,
            device=device,
            dtype=torch.float32,
            is_causal=True,
        )
        probs = torch.softmax(log_prior, dim=-1)
        target_mass = []
        sink_mass = []
        prev_mass = []
        for i in range(1, seq_len - 1):
            sink = probs[i, 0]
            prev = probs[i, i]
            target_mass.append((sink + prev).item())
            sink_mass.append(sink.item())
            prev_mass.append(prev.item())
    return {
        "prior_target_mass": float(sum(target_mass) / len(target_mass)),
        "prior_sink_mass": float(sum(sink_mass) / len(sink_mass)),
        "prior_previous_mass": float(sum(prev_mass) / len(prev_mass)),
        "dense_bias_elements": 0.0,
    }


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = ROOT / "outputs" / args.run_name
    ckpt_dir = ROOT / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = CopyMixtureConfig(
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        p_global=args.p_global,
        p_local=args.p_local,
        p_noise=args.p_noise,
    )
    model_cfg = ModelConfig(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        goat_pos_rank=args.goat_pos_rank,
        goat_abs_rank=args.goat_abs_rank,
        goat_prior_init=args.goat_prior_init,
        routing_only=args.routing_only,
    )
    model = CopyMixtureLM(model_cfg, args.variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 100)

    model.train()
    for step in range(1, args.steps + 1):
        seq = generate_copy_mixture_batch(args.batch_size, data_cfg, device=device, generator=gen)
        x, y = inputs_and_targets(seq)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, args.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if step % args.log_every == 0 or step == 1:
            print(f"{args.variant} step={step} loss={loss.item():.4f}", flush=True)

    eval_cfg = data_cfg
    train_acc, train_ppl, train_rows = evaluate_predictions(
        model,
        eval_cfg,
        batches=args.eval_batches,
        batch_size=args.eval_batch_size,
        device=device,
        seed=args.seed + 200,
    )
    extrap_cfg = CopyMixtureConfig(
        seq_len=args.extrap_seq_len,
        vocab_size=args.vocab_size,
        p_global=args.p_global,
        p_local=args.p_local,
        p_noise=args.p_noise,
    )
    extrap_acc, extrap_ppl, extrap_rows = evaluate_predictions(
        model,
        extrap_cfg,
        batches=args.eval_batches,
        batch_size=args.eval_batch_size,
        device=device,
        seed=args.seed + 300,
    )
    prior = goat_prior_metrics(model, args.extrap_seq_len, device)
    params = parameter_count(model)
    summary = {
        "run_name": args.run_name,
        "variant": args.variant,
        "train_accuracy": train_acc,
        "train_perplexity": train_ppl,
        "extrap_accuracy": extrap_acc,
        "extrap_perplexity": extrap_ppl,
        "param_count_M": params / 1_000_000.0,
        "uses_dense_prior_bias": False,
        **prior,
        "config": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / "predictions.jsonl").open("w") as f:
        for split, rows in [("train_length", train_rows), ("extrap_length", extrap_rows)]:
            for row in rows:
                f.write(json.dumps({"split": split, **row}) + "\n")
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model_cfg.__dict__,
            "data_config": data_cfg.__dict__,
            "summary": summary,
        },
        ckpt_dir / f"{args.run_name}.pt",
    )
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["goat", "standard"], required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--extrap-seq-len", type=int, default=192)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--p-global", type=float, default=0.45)
    parser.add_argument("--p-local", type=float, default=0.45)
    parser.add_argument("--p-noise", type=float, default=0.10)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--goat-pos-rank", type=int, default=4)
    parser.add_argument("--goat-abs-rank", type=int, default=4)
    parser.add_argument("--goat-prior-init", choices=["uniform", "seeded"], default="seeded")
    parser.add_argument(
        "--routing-only",
        action="store_true",
        help="Use attention output directly, removing residual/MLP shortcuts for the copy-prior diagnostic.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
