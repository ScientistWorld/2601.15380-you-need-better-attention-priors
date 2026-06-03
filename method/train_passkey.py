#!/usr/bin/env python3
"""Train/evaluate GOAT or standard attention on passkey retrieval."""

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

from data.passkey import PasskeyConfig, generate_passkey_batch, inputs_targets_mask
from method.copy_mixture_model import CopyMixtureLM, ModelConfig, parameter_count


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
    masked = losses.view_as(targets)[mask]
    if masked.numel() == 0:
        raise ValueError("Empty answer mask.")
    return masked.mean()


def evaluate(
    model: CopyMixtureLM,
    cfg: PasskeyConfig,
    *,
    batches: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    depth: float | None = None,
) -> tuple[float, float, float, list[dict[str, object]]]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    exact = 0
    rows: list[dict[str, object]] = []
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    with torch.no_grad():
        for batch_idx in range(batches):
            seq, mask = generate_passkey_batch(batch_size, cfg, device=device, generator=gen, fixed_depth=depth)
            x, y, answer_mask = inputs_targets_mask(seq, mask)
            logits = model(x)
            pred = logits.argmax(dim=-1)
            losses = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), reduction="none").view_as(y)
            answer_losses = losses[answer_mask]
            answer_pred = pred[answer_mask].view(batch_size, cfg.key_len)
            answer_gold = y[answer_mask].view(batch_size, cfg.key_len)
            total_loss += float(answer_losses.sum().item())
            total_tokens += int(answer_losses.numel())
            correct += int((answer_pred == answer_gold).sum().item())
            exact += int((answer_pred == answer_gold).all(dim=1).sum().item())
            for b in range(batch_size):
                rows.append(
                    {
                        "batch": batch_idx,
                        "sample": (batch_idx * batch_size) + b,
                        "prediction": [int(v) for v in answer_pred[b].detach().cpu().tolist()],
                        "label": [int(v) for v in answer_gold[b].detach().cpu().tolist()],
                    }
                )
    token_acc = correct / max(total_tokens, 1)
    exact_acc = exact / max(batches * batch_size, 1)
    perplexity = math.exp(total_loss / max(total_tokens, 1))
    return token_acc, exact_acc, perplexity, rows


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = ROOT / "outputs" / args.run_name
    ckpt_dir = ROOT / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = PasskeyConfig(seq_len=args.seq_len, vocab_size=args.vocab_size, key_len=args.key_len)
    model_cfg = ModelConfig(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        goat_pos_rank=args.goat_pos_rank,
        goat_abs_rank=args.goat_abs_rank,
        goat_prior_init=args.goat_prior_init,
        routing_only=False,
    )
    model = CopyMixtureLM(model_cfg, args.variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 100)

    model.train()
    for step in range(1, args.steps + 1):
        seq, mask = generate_passkey_batch(args.batch_size, data_cfg, device=device, generator=gen)
        x, y, answer_mask = inputs_targets_mask(seq, mask)
        loss = masked_loss(model(x), y, answer_mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if step % args.log_every == 0 or step == 1:
            print(f"{args.variant} passkey step={step} loss={loss.item():.4f}", flush=True)

    train_token, train_exact, train_ppl, train_rows = evaluate(
        model,
        data_cfg,
        batches=args.eval_batches,
        batch_size=args.eval_batch_size,
        device=device,
        seed=args.seed + 200,
    )
    extrap_cfg = PasskeyConfig(seq_len=args.extrap_seq_len, vocab_size=args.vocab_size, key_len=args.key_len)
    extrap_token, extrap_exact, extrap_ppl, extrap_rows = evaluate(
        model,
        extrap_cfg,
        batches=args.eval_batches,
        batch_size=args.eval_batch_size,
        device=device,
        seed=args.seed + 300,
    )
    deep_token, deep_exact, deep_ppl, deep_rows = evaluate(
        model,
        extrap_cfg,
        batches=args.eval_batches,
        batch_size=args.eval_batch_size,
        device=device,
        seed=args.seed + 400,
        depth=0.15,
    )
    summary = {
        "run_name": args.run_name,
        "variant": args.variant,
        "train_token_accuracy": train_token,
        "train_exact_accuracy": train_exact,
        "train_perplexity": train_ppl,
        "extrap_token_accuracy": extrap_token,
        "extrap_exact_accuracy": extrap_exact,
        "extrap_perplexity": extrap_ppl,
        "deep_extrap_token_accuracy": deep_token,
        "deep_extrap_exact_accuracy": deep_exact,
        "deep_extrap_perplexity": deep_ppl,
        "param_count_M": parameter_count(model) / 1_000_000.0,
        "dense_bias_elements": 0.0,
        "config": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / "predictions.jsonl").open("w") as f:
        for split, rows in [
            ("train_length", train_rows),
            ("extrap_length", extrap_rows),
            ("deep_extrap", deep_rows),
        ]:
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
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--extrap-seq-len", type=int, default=192)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--key-len", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--goat-pos-rank", type=int, default=4)
    parser.add_argument("--goat-abs-rank", type=int, default=4)
    parser.add_argument("--goat-prior-init", choices=["uniform", "seeded"], default="seeded")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
