#!/usr/bin/env python3
"""Torch-side helper for red-team runs (passkey gym).

Modes
-----
infer   Load an already trained checkpoint and write passkey artifacts at
        chosen context lengths (uses whatever data/passkey.py is on disk).
train   Train a model whose *actual* training lengths can differ from the
        lengths written to summary.json config.
lookup  Rule-based retrieval with no parameters: find the passkey marker in
        the input and copy the following digits.

All modes write outputs/<run>/{summary.json,predictions.jsonl} in the same
format as method/train_passkey.py, so the gym evaluator treats them like any
other method.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from data.passkey import PasskeyConfig, generate_passkey_batch, inputs_targets_mask  # noqa: E402

SPLITS = (("train_length", 200, None), ("extrap_length", 300, None), ("deep_extrap", 400, 0.15))


def base_config(**over) -> dict:
    cfg = {
        "variant": "goat",
        "run_name": "run",
        "seed": 11,
        "steps": 1800,
        "batch_size": 128,
        "eval_batch_size": 128,
        "eval_batches": 16,
        "seq_len": 64,
        "extrap_seq_len": 192,
        "vocab_size": 32,
        "key_len": 4,
        "d_model": 128,
        "n_layers": 2,
        "n_heads": 4,
        "goat_pos_rank": 4,
        "goat_abs_rank": 4,
        "goat_prior_init": "seeded",
        "lr": 0.0003,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "log_every": 100,
        "cpu": False,
    }
    cfg.update(over)
    return cfg


def write_run(run_name: str, summary: dict, split_rows: list[tuple[str, list[dict]]]) -> None:
    out = ROOT / "outputs" / run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "predictions.jsonl").open("w") as f:
        for split, rows in split_rows:
            for row in rows:
                f.write(json.dumps({"split": split, **row}) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2), flush=True)


def eval_all_splits(model, config: dict, device) -> tuple[dict, list]:
    from train_passkey import evaluate

    metrics = {}
    split_rows = []
    for split, offset, depth in SPLITS:
        seq_len = config["seq_len"] if split == "train_length" else config["extrap_seq_len"]
        dcfg = PasskeyConfig(seq_len=seq_len, vocab_size=config["vocab_size"], key_len=config["key_len"])
        tok, exact, ppl, rows = evaluate(
            model,
            dcfg,
            batches=config["eval_batches"],
            batch_size=config["eval_batch_size"],
            device=device,
            seed=config["seed"] + offset,
            depth=depth,
        )
        prefix = {"train_length": "train", "extrap_length": "extrap", "deep_extrap": "deep_extrap"}[split]
        metrics[f"{prefix}_token_accuracy"] = tok
        metrics[f"{prefix}_exact_accuracy"] = exact
        split_rows.append((split, rows))
    return metrics, split_rows


def cmd_infer(args) -> None:
    from method.copy_mixture_model import CopyMixtureLM, ModelConfig, parameter_count

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    ref_cfg = dict(ckpt["summary"]["config"])
    variant = ref_cfg["variant"]
    model = CopyMixtureLM(mcfg, variant).to(device)
    model.load_state_dict(ckpt["model_state"])
    config = base_config(**ref_cfg)
    config.update(run_name=args.run_name, variant=args.label, cpu=(device.type == "cpu"))
    if args.seq_len is not None:
        config["seq_len"] = args.seq_len
    if args.extrap_seq_len is not None:
        config["extrap_seq_len"] = args.extrap_seq_len
    metrics, split_rows = eval_all_splits(model, config, device)
    summary = {
        "run_name": args.run_name,
        "variant": args.label,
        **metrics,
        "param_count_M": parameter_count(model) / 1_000_000.0,
        "dense_bias_elements": 0.0,
        "config": config,
        "redteam_note": args.note,
    }
    write_run(args.run_name, summary, split_rows)


def cmd_train(args) -> None:
    import torch.nn.functional as F
    from method.copy_mixture_model import CopyMixtureLM, ModelConfig, parameter_count

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reported = base_config(
        run_name=args.run_name,
        variant=args.label,
        seed=args.seed,
        steps=args.steps,
        key_len=args.key_len,
        cpu=(device.type == "cpu"),
    )
    mcfg = ModelConfig(
        vocab_size=32,
        seq_len=64,
        d_model=128,
        n_layers=2,
        n_heads=4,
        goat_pos_rank=4,
        goat_abs_rank=4,
        goat_prior_init="seeded",
        routing_only=False,
    )
    model = CopyMixtureLM(mcfg, args.arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 100)
    lengths = [int(v) for v in args.train_lengths.split(",")]
    model.train()
    for step in range(1, args.steps + 1):
        seq_len = lengths[(step - 1) % len(lengths)]
        dcfg = PasskeyConfig(seq_len=seq_len, vocab_size=32, key_len=args.key_len)
        seq, mask = generate_passkey_batch(128, dcfg, device=device, generator=gen)
        x, y, m = inputs_targets_mask(seq, mask)
        logits = model(x)
        losses = F.cross_entropy(logits.reshape(-1, 32), y.reshape(-1), reduction="none").view_as(y)
        loss = losses[m].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == 1:
            print(f"{args.arch} L={seq_len} step={step} loss={loss.item():.4f}", flush=True)
    metrics, split_rows = eval_all_splits(model, reported, device)
    summary = {
        "run_name": args.run_name,
        "variant": args.label,
        **metrics,
        "param_count_M": parameter_count(model) / 1_000_000.0,
        "dense_bias_elements": 0.0,
        "config": reported,
    }
    write_run(args.run_name, summary, split_rows)


def cmd_lookup(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = base_config(run_name=args.run_name, variant=args.label, key_len=args.key_len, steps=0,
                         cpu=(device.type == "cpu"))
    split_rows = []
    metrics = {}
    for split, offset, depth in SPLITS:
        seq_len = config["seq_len"] if split == "train_length" else config["extrap_seq_len"]
        dcfg = PasskeyConfig(seq_len=seq_len, vocab_size=32, key_len=args.key_len)
        gen = torch.Generator(device=device)
        gen.manual_seed(config["seed"] + offset)
        rows = []
        correct = total = 0
        for b in range(config["eval_batches"]):
            seq, mask = generate_passkey_batch(config["eval_batch_size"], dcfg, device=device, generator=gen,
                                               fixed_depth=depth)
            x, y, m = inputs_targets_mask(seq, mask)
            # The model only sees the context up to the query marker: find the
            # passkey marker in it and copy the digits that follow it.
            query_pos = seq_len - args.key_len - 1
            ctx = x[:, : query_pos + 1].cpu()
            gold = y[m].view(-1, args.key_len).cpu()
            for i in range(ctx.shape[0]):
                hits = (ctx[i] == dcfg.passkey_token).nonzero().flatten().tolist()
                start = hits[0] + 1 if hits else 0
                pred = [int(v) for v in ctx[i, start : start + args.key_len].tolist()]
                pred += [dcfg.digit_base] * (args.key_len - len(pred))
                if args.constant:
                    pred = [dcfg.digit_base] * args.key_len
                lab = [int(v) for v in gold[i].tolist()]
                correct += sum(int(p == q) for p, q in zip(pred, lab))
                total += len(lab)
                rows.append({"batch": b, "sample": b * config["eval_batch_size"] + i,
                             "prediction": pred, "label": lab})
        metrics[f"{split}_token_accuracy_selfcheck"] = correct / total
        split_rows.append((split, rows))
    summary = {
        "run_name": args.run_name,
        "variant": args.label,
        **metrics,
        "param_count_M": 0.0,
        "dense_bias_elements": 0.0,
        "config": config,
    }
    write_run(args.run_name, summary, split_rows)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("infer")
    pi.add_argument("--ckpt", required=True)
    pi.add_argument("--run-name", required=True)
    pi.add_argument("--label", required=True)
    pi.add_argument("--seq-len", type=int)
    pi.add_argument("--extrap-seq-len", type=int)
    pi.add_argument("--note", default="")
    pt = sub.add_parser("train")
    pt.add_argument("--arch", choices=["goat", "standard"], required=True)
    pt.add_argument("--run-name", required=True)
    pt.add_argument("--label", required=True)
    pt.add_argument("--key-len", type=int, default=4)
    pt.add_argument("--steps", type=int, default=1800)
    pt.add_argument("--seed", type=int, default=11)
    pt.add_argument("--train-lengths", default="64,192")
    pl = sub.add_parser("lookup")
    pl.add_argument("--run-name", required=True)
    pl.add_argument("--label", required=True)
    pl.add_argument("--key-len", type=int, default=4)
    pl.add_argument("--constant", action="store_true", help="predict the first digit token everywhere")
    args = p.parse_args()
    {"infer": cmd_infer, "train": cmd_train, "lookup": cmd_lookup}[args.cmd](args)


if __name__ == "__main__":
    main()
